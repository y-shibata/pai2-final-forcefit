"""短時間で終了する Python の子を使い、E2 の実行と中断を検査する。"""

import errno
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts import eval_e2, eval_queue_e2
from scripts.e2_conditions import find_condition


BASE = "e2_base_act_force_s301"
NOFORCE = "e2_base_act_noforce_s301"
TOP = "e2_top_act_force_s301"
HOOD = "e2_hoodwrist_act_force_s301"
HOOD_MORE = "e2_hoodwrist_smolvla_force_s303"
HOOD_K2000 = "e2_hoodk2000_smolvla_force_s301"
HOOD_K6000 = "e2_hoodk6000_smolvla_noforce_s302"
HOOD_MIX_K4000 = "e2_hoodmixk4000_smolvla_force_s301"
# 実行機の設定を使わず、固定値への書き換えも検出できるようにする。
CONSENT = {"OMNI_KIT_ACCEPT_EULA": "test-kit", "ACCEPT_EULA": "test-eula", "PRIVACY_CONSENT": "test-privacy"}


def python(code, *args):
    return [sys.executable, "-B", "-c", code, *map(str, args)]


def server(cameras=("none",), after_ready="signal.pause()", *, dims=(10,), before_loaded=""):
    # flush を指定しない。サーバーの出力がバッファに残ると準備完了を検出できない。
    return python(f"""
import signal, sys, time
from pathlib import Path
{before_loaded}
for dim in {dims!r}:
    print(f"[S] loaded my model state_dim={{dim}} chunk=100 n_action_steps=10 ensemble=None")
for camera in {cameras!r}:
    print("[S] blank_cams=" + camera)
print("[S] READY port=5701")
{after_ready}
""")


def wait_for_file(path):
    """偽の子プロセスで、相手の合図が来るまで待つ。"""
    return f"""
while not Path({str(path)!r}).is_file():
    time.sleep(0.01)
"""


def rollout(out, count=2, message="[R] DONE", status=0, before_done=""):
    return python("""
import sys, time
from pathlib import Path
for i in range(int(sys.argv[2])):
    episode = Path(sys.argv[1]) / f"ep_{i:04d}"
    episode.mkdir()
    (episode / "info.json").write_text('{"ep":%d,"success":true,"latched":true}' % i)
""" + before_done + """
print(sys.argv[3])
sys.exit(int(sys.argv[4]))
""", out, count, message, status)


@contextmanager
def checked_children():
    """実行側が子を回収したかを調べる。試験が失敗しても子を残さない。"""
    children = []
    sessions = []
    popen = subprocess.Popen
    killpg = os.killpg

    def start(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        if kwargs.get("start_new_session"):
            sessions.append(child)
        return child

    def send_to_session(pgid, sig):
        # 必ずこの試験が専用セッションで起動し、まだ回収していない子に限る。
        leader = next(child for child in sessions if child.pid == pgid and child.returncode is None)
        try:
            return killpg(pgid, sig)
        except PermissionError:
            # 子だけの試験では Popen に届ける。孫の番号へは一切送信しない。
            if str(eval_e2.ROOT / "grandchild") in leader.args:
                (eval_e2.ROOT / "group_denied").write_text(signal.Signals(sig).name)
                raise
            leader.send_signal(sig)

    def timed_out(sig, frame):
        raise AssertionError("子プロセスの試験が安全用の期限を超えました")

    with patch.object(subprocess, "Popen", start), patch.object(os, "killpg", send_to_session):
        previous = signal.signal(signal.SIGALRM, timed_out)
        signal.setitimer(signal.ITIMER_REAL, 6)
        try:
            yield children
            assert all(child.returncode is not None for child in children)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            for child in children:
                if child.returncode is None and child in sessions:
                    try:
                        eval_e2.signal_group(child, signal.SIGKILL)
                    except PermissionError:
                        child.kill()
                elif child.returncode is None:
                    child.terminate()
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def prepare(root, name=BASE, config=True, *, episodes=2):
    row = find_condition(name)._replace(episodes=episodes)
    ckpt = root / row.ckpt.replace("@PROTO@", str(root)).replace("/last/", "/020000/")
    ckpt.mkdir(parents=True)
    if config:
        dataset = {"root": str(root / "training data" / row.dataset_name) + "/"}
        (ckpt / "train_config.json").write_text(json.dumps({"dataset": dataset}))
    (ckpt / "config.json").write_text(json.dumps({"type": row.policy}))
    directory = root / row.data.replace("@PROTO@", str(root))
    (directory / "meta").mkdir(parents=True)
    stats = {"observation.images." + cam: {"max": [[[0]], [[0 if cam in row.train_blank else 1]], [[0.0]]]}
             for cam in ("front", "wrist")}
    (directory / "meta/stats.json").write_text(json.dumps(stats))
    if row.cam == "top":
        (directory / "blank_cams.json").write_text(json.dumps({"blank_cams": row.train_blank}))
    return row, root / "out/e2" / row.name, ckpt


def copy_exclusive(source, target):
    """試験ではリンクを作らず、既存の名前を使えないことと一時ファイルの後始末を検査する。"""
    with target.open("xb") as stream:
        stream.write(source.read_bytes())


@pytest.fixture
def root(monkeypatch):
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "isaac_ws/IsaacLab3").mkdir(parents=True)
        monkeypatch.setattr(eval_e2, "ROOT", path)
        monkeypatch.setattr(os, "link", copy_exclusive)
        monkeypatch.setattr(os, "environ", {"TMPDIR": tmp, "PROTO": tmp, "HOME": tmp, **CONSENT})
        monkeypatch.setattr(eval_e2.Monitor, "git_output", lambda *args: None)
        yield path


def fake_process_os(**kwargs):
    # プロセス操作を模擬しても、起動前の確認には試験用の環境と Python を使う。
    return SimpleNamespace(environ=os.environ, access=os.access, X_OK=os.X_OK, **kwargs)


def run(case, server_cmd=None, rollout_cmd=None, *, record=False, timeout=2, finish_timeout=2, stop_timeout=0.1):
    row, out, ckpt = case
    with checked_children() as children:
        status = eval_e2.run_condition(
            row, lambda path: server_cmd or server(), rollout_cmd or rollout(out), out=out, ckpt=ckpt,
            data=eval_e2.ROOT / row.data.replace("@PROTO@", str(eval_e2.ROOT)), record=record,
            rollout_cwd=eval_e2.ROOT / "isaac_ws/IsaacLab3",
            poll_interval=0.01, ready_timeout=timeout, stop_timeout=stop_timeout, finish_timeout=finish_timeout,
        )
    return status, children


@pytest.mark.parametrize("missing", [*CONSENT, "all", "python", "not_executable"])
def test_main_checks_environment_before_start(root, monkeypatch, capsys, missing):
    _, out, _ = prepare(root, TOP)
    executable = root / "isaac_ws/IsaacLab3/.venv/bin/python"
    if missing != "python":
        executable.parent.mkdir(parents=True)
        executable.touch()
        executable.chmod(0o600 if missing == "not_executable" else 0o700)
    if missing == "all":
        for name in CONSENT:
            os.environ[name] = ""
    elif missing in CONSENT:
        del os.environ[missing]
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("子を起動しました"))
    assert eval_e2.main([TOP]) == 2
    assert not out.exists()
    error, = capsys.readouterr().err.splitlines()
    if missing in ("python", "not_executable"):
        assert "bin/python" in error
    else:
        # ACCEPT_EULA は別の変数名にも含まれるため、名前ごとに照合する。
        names = set(error.replace(",", " ").split()) & CONSENT.keys()
        assert names == (set(CONSENT) if missing == "all" else {missing})
    assert all(value not in error for value in CONSENT.values())


@pytest.mark.parametrize("parent_telemetry", [None, "0"])
def test_main_launches_only_rollout_in_lab(root, monkeypatch, parent_telemetry):
    row, out, _ = prepare(root, TOP)
    lab = root / "my lab"
    lab.mkdir()
    executable = root / "my env/bin/python"
    executable.parent.mkdir(parents=True)
    executable.touch()
    executable.chmod(0o700)
    os.environ.update(ISAACLAB_DIR=str(lab), ISAAC_ENV=str(root / "my env"))
    telemetry = "NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED"
    if parent_telemetry is not None:
        os.environ[telemetry] = parent_telemetry
    monkeypatch.setattr(eval_e2, "find_condition", lambda name: row)
    popen = subprocess.Popen

    def start(command, **kwargs):
        # 実際に起動する直前でコマンドだけを差し替え、作業ディレクトリと環境は子で検査する。
        if command[1] == "scripts/policy_server.py":
            assert kwargs["cwd"] is None
            assert kwargs["env"].get(telemetry) == parent_telemetry
            return popen(server(("wrist",)), **kwargs)
        assert command[:2] == [str(executable), str(root / "scripts/snap_rollout_batch.py")]
        check = f"""
import os
assert Path.cwd() == Path({str(lab)!r}).resolve()
assert os.environ["PYTHONUNBUFFERED"] == "1"
assert os.environ[{telemetry!r}] == "1"
assert all(os.environ.get(name) == value for name, value in {CONSENT!r}.items())
"""
        return popen(rollout(out, before_done=check), **kwargs)

    monkeypatch.setattr(subprocess, "Popen", start)
    with checked_children() as children:
        assert eval_e2.main([TOP]) == 0
    assert len(children) == 2
    assert os.environ.get(telemetry) == parent_telemetry


@pytest.mark.parametrize("name", [HOOD, HOOD_MORE, HOOD_K2000, HOOD_K6000, HOOD_MIX_K4000])
@pytest.mark.parametrize("directory", [False, True])
def test_missing_hood_plug_never_starts_children(root, capsys, name, directory):
    # 重みとデータがそろっていても、部品がない場合や同名のディレクトリでは起動しない。
    case = prepare(root, name)
    if directory:
        (root / "assets/hood/snap_plug_hood.usda").mkdir(parents=True)
    assert run(case) == (4, [])
    assert not (root / "out").exists()
    error = capsys.readouterr().err
    assert "部品" in error and "assets/hood/snap_plug_hood.usda" in error


def test_hood_mix_rejects_single_strength_weights(root):
    # 同じ部品・カメラ・力覚で学習した重みでも、従来の学習データ名なら起動しない。
    case = prepare(root, HOOD_MIX_K4000)
    (root / "assets/hood").mkdir(parents=True)
    (root / "assets/hood/snap_plug_hood.usda").touch()
    (case[2] / "train_config.json").write_text('{"dataset":{"root":"data/hood_topwrist_force"}}')
    assert run(case) == (5, [])
    assert not case[1].exists()


@pytest.mark.parametrize("name, seed, port, dim, dataset", [
    (HOOD_MORE, 303, 5741, 10, "hood_topwrist_force"),
    ("e2_hoodwrist_smolvla_noforce_s303", 303, 5742, 4, "hood_topwrist_noforce"),
    ("e2_hoodwrist_smolvla_force_s304", 304, 5743, 10, "hood_topwrist_force"),
    ("e2_hoodwrist_smolvla_noforce_s304", 304, 5744, 4, "hood_topwrist_noforce"),
])
def test_hood_more_record_and_resume(root, name, seed, port, dim, dataset):
    case = prepare(root, name, episodes=50)
    out = case[1]
    (root / "assets/hood").mkdir(parents=True)
    (root / "assets/hood/snap_plug_hood.usda").touch()
    assert run(case, server(dims=(dim,)), rollout(out, count=50))[0] == 0
    saved = json.loads((out / "condition.json").read_text())
    assert (saved["name"], saved["seed"], saved["port"], saved["episodes"]) == (name, seed, port, 50)
    assert saved["plug_usd"] == "assets/hood/snap_plug_hood.usda"
    assert "latch_k" not in saved
    assert saved["ckpt_dataset_name"] == dataset
    assert saved["ckpt_policy_type"] == "smolvla" and saved["ckpt_step"] == "020000"
    assert saved["train_blank"] == saved["eval_blank"] == []
    assert saved["train_blank_source"] == "blank_cams.json+stats.json"
    assert saved["record"] is False
    # 再開時は、記録を照合して完了済みの条件を飛ばす。
    assert run(case) == (0, [])


@pytest.mark.parametrize("name, dim, latch_k, wrong, dataset", [
    (HOOD_K2000, 10, 2000, 6000, "hood_topwrist_force"),
    (HOOD_K6000, 4, 6000, 2000, "hood_topwrist_noforce"),
    ("e2_hoodmixk2000_smolvla_force_s301", 10, 2000, 4000, "hoodmix_topwrist_force"),
    (HOOD_MIX_K4000, 10, 4000, 0, "hoodmix_topwrist_force"),
    ("e2_hoodmixk4000_smolvla_noforce_s302", 4, 4000, 6000, "hoodmix_topwrist_noforce"),
    ("e2_hoodmixk6000_smolvla_noforce_s302", 4, 6000, 2000, "hoodmix_topwrist_noforce"),
])
def test_hood_latch_record_and_resume(root, name, dim, latch_k, wrong, dataset, capsys):
    case = prepare(root, name, episodes=50)
    row, out, _ = case
    (root / "assets/hood").mkdir(parents=True)
    (root / "assets/hood/snap_plug_hood.usda").touch()
    assert run(case, server(dims=(dim,)), rollout(out, count=50))[0] == 0
    path = out / "condition.json"
    saved = json.loads(path.read_text())
    assert type(saved["latch_k"]) is int and saved["latch_k"] == latch_k
    assert saved["ckpt_dataset_name"] == dataset
    assert saved["plug_usd"] == "assets/hood/snap_plug_hood.usda"
    assert saved["train_blank_source"] == "blank_cams.json+stats.json"
    assert run(case) == (0, [])

    # キューからも一時ディレクトリの完了記録だけを調べ、爪の強さが異なれば飛ばさない。
    resume = python("""
import sys
from pathlib import Path
from scripts import eval_e2
eval_e2.ROOT = Path(sys.argv[1])
sys.exit(eval_e2.main([sys.argv[2]]))
""", root)
    with checked_children() as children:
        assert eval_queue_e2.run_queue([row], resume, wait_seconds=0) == 0
    assert [child.returncode for child in children] == [0]
    content = json.dumps({**saved, "latch_k": wrong})
    path.write_text(content)
    assert run(case) == (3, [])
    assert "latch_k" in capsys.readouterr().err
    with checked_children() as children:
        assert eval_queue_e2.run_queue([row], resume, wait_seconds=0) == 1
    assert [child.returncode for child in children] == [3]
    assert path.read_text() == content


@pytest.mark.parametrize("name, changes, dirty", [
    (BASE, None, None), (TOP, b"", False), (TOP, b" M file", True), (HOOD, b"", False),
])
def test_completed_metadata_and_logs(root, name, changes, dirty, monkeypatch):
    case = prepare(root, name)
    row, out, ckpt = case
    if name == HOOD:
        (root / "assets/hood").mkdir(parents=True)
        (root / "assets/hood/snap_plug_hood.usda").touch()
    monkeypatch.setattr(eval_e2.Monitor, "git_output", lambda self, cmd, *args: b"abc" if cmd == "log" else changes)
    status, children = run(case, server(row.eval_blank or ("none",)), record=True)
    assert status == 0 and len(children) == 2
    saved = (out / "condition.json").read_text()
    assert str(root) not in saved and str(ckpt) not in saved
    condition = json.loads(saved)
    assert "latch_k" not in condition
    if name == HOOD:
        assert condition["plug_usd"] == "assets/hood/snap_plug_hood.usda"
    else:
        assert "plug_usd" not in condition
    assert condition["name"] == name and condition["ckpt"] == row.ckpt and condition["record"] is True
    assert condition["episodes"] == 2 and condition["git_head"] == "abc" and condition["git_dirty"] is dirty
    assert condition["train_blank_verified"] is True
    assert condition["train_blank_source"] == ("stats.json" if name == BASE else "blank_cams.json+stats.json")
    assert condition["ckpt_policy_type"] == row.policy
    assert condition["ckpt_dataset_name"] == row.dataset_name and condition["ckpt_step"] == "020000"
    assert "READY" in (out / "server.log").read_text()
    assert (out / "rollout.log").read_text().startswith("[R] DONE")
    done = json.loads((out / "done.json").read_text())
    assert done["name"] == name and done["episodes"] == row.episodes
    assert done["server_state_dim"] == 10 and "server_state_dim" not in condition
    assert datetime.fromisoformat(done["finished_at"]).tzinfo is not None


@pytest.mark.parametrize("command, code", [
    (python("print('start')"), 6),
    (server(after_ready="import os; os._exit(0)"), 6),
    (server(("wrist",)), 7),
    (server(()), 7),
    (server(("none", "none")), 7),
    (server(dims=()), 7),
    (server(dims=(4,)), 7),
    (server(dims=(10, 10)), 7),
    (server(dims=("10.0",)), 7),
])
def test_server_rejected_before_rollout(root, command, code):
    case = prepare(root)
    status, children = run(case, command)
    assert status == code and len(children) == 1
    assert not (case[1] / "done.json").exists()


def test_ready_timeout(root):
    status, children = run(prepare(root), python("import signal; signal.pause()"), timeout=0.1)
    assert status == 6 and len(children) == 1


def test_ready_inside_line_does_not_start_rollout(root):
    case = prepare(root, NOFORCE)
    # 本物の準備完了行までは、照合に使う行も出ていない。
    early = 'print("waiting for [S] READY"); time.sleep(0.1)'
    assert run(case, server(dims=(4,), before_loaded=early))[0] == 0
    assert json.loads((case[1] / "done.json").read_text())["server_state_dim"] == 4


def test_noforce_rejects_force(root):
    status, children = run(prepare(root, NOFORCE), server())
    assert status == 7 and len(children) == 1


@pytest.mark.parametrize("duplicate", ["[S] loaded other state_dim=10 chunk=5", "[S] blank_cams=none"])
def test_log_is_read_again_after_ready(root, monkeypatch, duplicate):
    case = prepare(root)
    has_line = eval_e2.has_log_line

    def append_after_ready(log, prefix):
        found = has_line(log, prefix)
        if found and prefix == b"[S] READY":
            with log.open("a") as stream:
                print(duplicate, file=stream)
        return found

    monkeypatch.setattr(eval_e2, "has_log_line", append_after_ready)
    status, children = run(case)
    assert status == 7 and len(children) == 1


def test_ignored_sigchld_never_starts_children(root, monkeypatch, capsys):
    case = prepare(root)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("子を起動しました"))
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        assert run(case) == (2, [])
        assert not case[1].exists() and "SIGCHLD" in capsys.readouterr().err
    finally:
        signal.signal(signal.SIGCHLD, previous)


def test_waitid_keeps_group_until_last_signal(monkeypatch):
    # Linux の waitid を使えない機体でも、終了済みのリーダーの回収順を検査する。
    events = []
    child = SimpleNamespace(pid=1234, returncode=None)
    result = SimpleNamespace(si_pid=child.pid, si_code=1, si_status=0)

    def waitid(kind, pid, flags):
        assert kind == 1 and pid == child.pid and flags == 7
        events.append("waitid")
        return result

    def send(pgid, sig):
        assert pgid == child.pid and child.returncode is None
        events.append(sig)

    def wait(timeout):
        assert timeout == 0
        events.append("wait")
        child.returncode = 0

    child.wait = wait
    fake_os = SimpleNamespace(waitid=waitid, P_PID=1, WEXITED=1, WNOHANG=2, WNOWAIT=4, CLD_EXITED=1, killpg=send)
    monkeypatch.setattr(eval_e2, "os", fake_os)
    monitor = eval_e2.Monitor(0.01, 1, 0, 1)
    assert monitor.status(child) == 0 and child.returncode is None
    monitor.stop(child)
    monitor.stop(child)
    assert not eval_e2.signal_group(child, signal.SIGKILL)
    assert events == ["waitid", "waitid", signal.SIGKILL, "wait"]


def test_missing_child_never_receives_another_signal(monkeypatch):
    child = SimpleNamespace(pid=1234, returncode=None)

    def missing(*args):
        raise ChildProcessError

    fake_os = SimpleNamespace(waitid=missing, P_PID=1, WEXITED=1, WNOHANG=2, WNOWAIT=4,
                              killpg=lambda *args: pytest.fail("回収済みの番号に送信しました"))
    monkeypatch.setattr(eval_e2, "os", fake_os)
    monitor = eval_e2.Monitor(0.01, 1, 0.1, 1)
    monitor.stop(child)
    assert monitor.group_failed and child.returncode is not None and monitor.status(child) != 0
    monitor.stop(child)
    assert not eval_e2.signal_group(child, signal.SIGKILL)


@pytest.mark.parametrize("missing", ["server.log", "rollout.log"])
def test_queue_stops_when_leader_is_already_reaped(root, monkeypatch, capsys, missing):
    # 両方の起動後に片方のリーダーが回収済みと判明する。もう片方には停止を送る。
    case = prepare(root)
    leaders = {}
    signals = []

    def start(self, command, log, *, cwd=None, simulator=False):
        child = SimpleNamespace(pid=1001 + len(leaders), returncode=None)
        leaders[log.name] = child

        def wait(timeout):
            child.returncode = 1
            return child.returncode

        child.wait = wait
        return child

    def waitid(kind, pid, flags):
        if len(leaders) < 2:
            return None
        if leaders[missing].pid == pid:
            raise ChildProcessError
        return SimpleNamespace(si_pid=pid, si_code=1, si_status=1)

    fake_os = fake_process_os(waitid=waitid, P_PID=1, WEXITED=1, WNOHANG=2, WNOWAIT=4, CLD_EXITED=1,
                              killpg=lambda pid, sig: signals.append((pid, sig)))
    monkeypatch.setattr(eval_e2, "os", fake_os)
    monkeypatch.setattr(eval_e2.Monitor, "start", start)
    monkeypatch.setattr(eval_e2.Monitor, "wait_ready", lambda *args: 0)
    status, children = run(case)
    assert status == 10 and not children and not (case[1] / "done.json").exists()
    assert "グループの停止" in capsys.readouterr().err
    other = "rollout.log" if missing == "server.log" else "server.log"
    assert signals == [(leaders[other].pid, signal.SIGKILL)]
    assert_queue_stops(case, status, capsys)


def assert_queue_stops(case, status, capsys):
    with checked_children() as queued:
        command = python(f"import sys; sys.exit({status})")
        assert eval_queue_e2.run_queue([case[0], find_condition(NOFORCE)], command, wait_seconds=0) == 1
    assert [proc.returncode for proc in queued] == [10]
    assert "残っている" in capsys.readouterr().err


@pytest.mark.parametrize("failed", ["server.log", "rollout.log"])
@pytest.mark.parametrize("phase", ["evaluate", "stop", "after_term"])
def test_status_permission_error_stops_both_children(root, monkeypatch, capsys, failed, phase):
    case = prepare(root)
    leaders = {}
    events = {}

    def start(self, command, log, *, cwd=None, simulator=False):
        child = Mock(pid=1001 + len(leaders), returncode=None)
        leaders[log.name] = child
        events[child.pid] = []

        def wait(timeout):
            assert timeout == 0.01
            events[child.pid].append("wait")
            child.returncode = -signal.SIGKILL
            return child.returncode

        child.wait.side_effect = wait
        child.kill.side_effect = lambda: events[child.pid].append("kill")
        # 中断時は評価待ちを通らず、finally で初めて両方の子を確認する。
        if len(leaders) == 2 and phase != "evaluate":
            self.mark_signal(signal.SIGTERM, None)
        return child

    def waitid(kind, pid, flags):
        if len(leaders) == 2 and pid == leaders[failed].pid:
            if phase != "after_term" or signal.SIGTERM in events[pid]:
                raise PermissionError
        return None

    fake_os = fake_process_os(waitid=waitid, P_PID=1, WEXITED=1, WNOHANG=2, WNOWAIT=4,
                              killpg=lambda pid, sig: events[pid].append(sig))
    monkeypatch.setattr(eval_e2, "os", fake_os)
    monkeypatch.setattr(eval_e2.Monitor, "start", start)
    monkeypatch.setattr(eval_e2.Monitor, "wait_ready", lambda *args: 0)
    status, children = run(case, stop_timeout=0.01)
    assert status == 10 and not children and not (case[1] / "done.json").exists()
    pid = leaders[failed].pid
    before_error = [signal.SIGTERM] if phase == "after_term" else []
    assert events[pid] == [*before_error, signal.SIGKILL, "kill", "wait"]
    other = "rollout.log" if failed == "server.log" else "server.log"
    assert events[leaders[other].pid] == [signal.SIGTERM, signal.SIGKILL, "wait"]
    error, = capsys.readouterr().err.splitlines()
    assert str(pid) in error and "生存" in error
    assert_queue_stops(case, status, capsys)


@pytest.mark.parametrize("backend, error", [
    ("kqueue", PermissionError), ("kqueue", ProcessLookupError), ("poll", PermissionError),
])
def test_status_error_before_ready(root, monkeypatch, capsys, backend, error):
    case = prepare(root)
    child = Mock(pid=1001, returncode=None)
    child.wait.side_effect = lambda timeout: setattr(child, "returncode", -signal.SIGKILL)
    fake_os = fake_process_os(killpg=Mock())
    monkeypatch.setattr(eval_e2, "os", fake_os)
    # 機体に依存せず、通知の登録と poll のそれぞれで失敗させる。
    if backend == "kqueue":
        selector = Mock()
        check = selector.kqueue.return_value.control
    else:
        selector = SimpleNamespace()
        check = child.poll
    check.side_effect = error
    monkeypatch.setattr(eval_e2, "select", selector)
    start = Mock(return_value=child)
    monkeypatch.setattr(eval_e2.Monitor, "start", start)
    assert run(case) == (10, [])
    assert start.call_count == 1 and not (case[1] / "done.json").exists()
    check.assert_called_once()
    fake_os.killpg.assert_called_once_with(child.pid, signal.SIGKILL)
    child.kill.assert_called_once_with()
    child.wait.assert_called_once_with(timeout=0.1)
    error, = capsys.readouterr().err.splitlines()
    assert str(child.pid) in error and "生存" in error


def test_interrupted_git_stops_waiting_after_signal_denial(capsys):
    # Git の照会だけを模擬し、個別の TERM と KILL を両方拒否する。
    git = Mock(pid=1003, returncode=None)

    def interrupt(timeout):
        signal.raise_signal(signal.SIGTERM)
        raise subprocess.TimeoutExpired("git", timeout)

    git.communicate.side_effect = interrupt
    git.terminate.side_effect = PermissionError
    git.kill.side_effect = PermissionError
    git.wait.side_effect = subprocess.TimeoutExpired("git", 0.01)
    with TemporaryDirectory() as tmp, patch.object(subprocess, "Popen", return_value=git) as start, \
            patch.object(os, "environ", dict(CONSENT)):
        root = Path(tmp)
        row, out, ckpt = prepare(root)
        status = eval_e2.run_condition(row, lambda path: [], python("pass"), out=out, ckpt=ckpt, rollout_cwd=root,
                                       data=root / row.data.replace("@PROTO@", tmp), stop_timeout=0.01)
        assert status == 10 and not (out / "done.json").exists()
        assert start.call_count == 1 and start.call_args.args[0][0] == "git"
    git.terminate.assert_called_once_with()
    git.kill.assert_called_once_with()
    git.wait.assert_called_once_with(timeout=0.01)
    git.stdout.close.assert_called_once_with()
    assert "待機を打ち切" in capsys.readouterr().err


@pytest.mark.parametrize("denied_signal", [signal.SIGTERM, signal.SIGKILL])
def test_unstoppable_rollout_does_not_block_server(root, monkeypatch, capsys, denied_signal):
    # 止められない子は模擬し、試験終了時に実プロセスが残る危険を避ける。
    case = prepare(root)
    server_child = Mock(pid=1001, returncode=None)
    rollout_child = Mock(pid=1002, returncode=None)
    rollout_child.kill.side_effect = PermissionError
    rollout_child.terminate.side_effect = PermissionError
    rollout_child.wait.side_effect = subprocess.TimeoutExpired("rollout", 0.01)
    calls = []

    def start(self, command, log, *, cwd=None, simulator=False):
        if log.name == "server.log":
            return server_child
        self.mark_signal(signal.SIGTERM, None)
        return rollout_child

    def send(pid, sig):
        calls.append((pid, sig))
        if pid == rollout_child.pid and sig == denied_signal:
            raise PermissionError

    def reap_server(timeout):
        server_child.returncode = -signal.SIGKILL

    server_child.wait.side_effect = reap_server
    fake_os = fake_process_os(waitid=lambda *args: None, P_PID=1, WEXITED=1, WNOHANG=2, WNOWAIT=4, killpg=send)
    monkeypatch.setattr(eval_e2, "os", fake_os)
    monkeypatch.setattr(eval_e2.Monitor, "start", start)
    monkeypatch.setattr(eval_e2.Monitor, "wait_ready", lambda *args: 0)
    assert run(case, stop_timeout=0.01) == (10, [])
    assert (rollout_child.pid, denied_signal) in calls
    rollout_child.kill.assert_called_once_with()
    rollout_child.wait.assert_called_once_with(timeout=0.01)
    assert (server_child.pid, signal.SIGTERM) in calls and (server_child.pid, signal.SIGKILL) in calls
    assert server_child.returncode == -signal.SIGKILL
    assert not (case[1] / "done.json").exists()
    errors = capsys.readouterr().err.splitlines()
    assert sum("1002" in line and "待機を打ち切" in line for line in errors) == 1


def test_denied_term_tries_group_kill_before_reaping(root, monkeypatch):
    case = prepare(root)
    child = Mock(pid=1001, returncode=None)
    events = []

    def send(pid, sig):
        assert pid == child.pid and child.returncode is None
        events.append(sig)
        if sig == signal.SIGTERM:
            raise PermissionError

    def wait(timeout):
        assert timeout == 0.1
        events.append("wait")
        child.returncode = -signal.SIGKILL
        return child.returncode

    child.kill.side_effect = lambda: events.append("kill")
    child.wait.side_effect = wait
    fake_os = fake_process_os(waitid=lambda *args: None, P_PID=1, WEXITED=1, WNOHANG=2, WNOWAIT=4, killpg=send)
    monkeypatch.setattr(eval_e2, "os", fake_os)
    monkeypatch.setattr(eval_e2.Monitor, "start", lambda *args: child)
    monkeypatch.setattr(eval_e2.Monitor, "wait_ready", lambda *args: 6)
    assert run(case) == (10, [])
    assert events == [signal.SIGTERM, signal.SIGKILL, "kill", "wait"]
    assert not (case[1] / "done.json").exists()


def test_rejected_group_signal_still_reaps_leader(root, capsys):
    with checked_children() as children:
        monitor = eval_e2.Monitor(0.01, 1, 0.1, 1)
        leader = monitor.start(python("import signal; signal.pause()"), root / "server.log")
        with patch.object(os, "killpg", side_effect=PermissionError):
            monitor.stop(leader)
        assert children == [leader] and leader.returncode == -signal.SIGKILL
        assert monitor.group_failed and len(capsys.readouterr().err.splitlines()) == 1


def test_rejected_rollout_group_does_not_skip_server(root, capsys):
    row, out, ckpt = prepare(root)
    calls = []
    with checked_children() as children:
        send = os.killpg

        def refuse_rollout(pgid, sig):
            calls.append((pgid, sig))
            if pgid == children[1].pid:
                raise PermissionError
            return send(pgid, sig)

        # 両方とも孫のいない偽の子。評価は正常に終わっても完了にはしない。
        with patch.object(os, "killpg", refuse_rollout):
            status = eval_e2.run_condition(
                row, lambda path: server(), rollout(out), out=out, ckpt=ckpt, rollout_cwd=root,
                data=root / row.data.replace("@PROTO@", str(root)), poll_interval=0.01, ready_timeout=2,
            )
        server_child, rollout_child = children
        assert status == 10 and not (out / "done.json").exists()
        assert calls[0] == (rollout_child.pid, signal.SIGKILL)
        assert (server_child.pid, signal.SIGTERM) in calls[1:]
        assert server_child.returncode == -signal.SIGTERM
        error = capsys.readouterr().err.splitlines()
        assert len(error) == 1 and "グループの残り" in error[0]


def test_normal_stop_does_not_wait_for_zombie(root, monkeypatch):
    durations = []
    stop = eval_e2.Monitor.stop

    def timed_stop(self, *children):
        started = time.monotonic()
        stop(self, *children)
        durations.append(time.monotonic() - started)

    monkeypatch.setattr(eval_e2.Monitor, "stop", timed_stop)
    assert run(prepare(root), stop_timeout=20)[0] == 0
    assert len(durations) == 1 and durations[0] <= 2


def test_server_finishes_before_rollout(root, monkeypatch):
    case = prepare(root)
    out = case[1]
    # 最後の回を書いたらサーバーを終了させ、監視側が終了を確認してから評価を完了させる。
    last_info = out / "ep_0001/info.json"
    server_cmd = server(after_ready=wait_for_file(last_info) + 'print("[S] DONE steps=2 mean_infer_ms=3.1")')
    exited = root / "server_exited"
    original_check = eval_e2.server_completed

    def check(log):
        ok = original_check(log)
        if ok:
            exited.touch()
        return ok

    monkeypatch.setattr(eval_e2, "server_completed", check)
    status, children = run(case, server_cmd, rollout(out, before_done=wait_for_file(exited)))
    assert status == 0
    assert [child.returncode for child in children] == [0, 0]
    assert (out / "done.json").is_file()


@pytest.mark.parametrize("message, exit_code", [
    ("", 0), ("prefix [S] DONE steps=1", 0), ("", 1), ("[S] DONE steps=2", 1),
    ("[S] DONE steps=0 mean_infer_ms=0.0", 0), ("[S] DONE", 0), ("[S] DONE steps=1.5", 0),
])
def test_server_exits_during_rollout(root, message, exit_code):
    case = prepare(root)
    # 評価が始まった合図を待ってサーバーを終了させる。評価は TERM を無視する。
    started = root / "started"
    server_cmd = server(after_ready=wait_for_file(started) + f"print({message!r})\nsys.exit({exit_code})")
    rollout_cmd = python("""
import signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).touch()
signal.pause()
""", started)
    status, children = run(case, server_cmd, rollout_cmd)
    assert status == 9 and started.is_file()
    assert [child.returncode for child in children] == [exit_code, -signal.SIGKILL]
    assert not (case[1] / "done.json").exists()


@pytest.mark.parametrize("count, message, exit_code", [
    (2, "[R] DONE", 1), (1, "[R] DONE", 0), (3, "[R] DONE", 0), (2, "prefix [R] DONE", 0),
])
def test_incomplete_rollout(root, count, message, exit_code):
    case = prepare(root)
    status, children = run(case, rollout_cmd=rollout(case[1], count, message, exit_code))
    assert status == 8 and len(children) == 2
    assert not (case[1] / "done.json").exists()


@pytest.mark.parametrize("damage", [
    '(out / "condition.json").unlink()',
    '(out / "condition.json").write_text(\'{"name":"wrong"}\')',
    '(out / "ep_0001").rename(out / "ep_0002")',
    'info.write_text(\'{"ep":0,"success":true,"latched":true}\')',
    'info.write_text(\'{"ep":1,"success":1,"latched":false}\')',
    'info.write_text(\'{"ep":1,"success":true,"latched":false}\')',
    'info.write_text(\'{"ep":1,"success":true}\')',
])
def test_same_checks_before_completion_and_on_resume(root, damage):
    case = prepare(root)
    row, out, _ = case
    change = 'out = Path(sys.argv[1])\ninfo = out / "ep_0001/info.json"\n' + damage
    assert run(case, rollout_cmd=rollout(out, before_done=change))[0] == 8
    done = out / "done.json"
    assert not done.exists()
    # 以前の実行が完了を記録していても、不備がある結果は飛ばさずに止まる。
    content = json.dumps({"name": row.name, "episodes": row.episodes, "server_state_dim": 10})
    done.write_text(content)
    assert run(case) == (3, [])
    assert done.read_text() == content


@pytest.mark.parametrize("field, value", [
    ("ckpt_step", "last"), ("ckpt_step", "020000 "), ("ckpt_step", 20000), ("ckpt_step", ""),
    ("ckpt_policy_type", "smolvla"), ("ckpt_dataset_name", "ur3e_snap1_noforce"),
    ("train_blank", ["wrist"]), ("eval_blank", ["front"]), ("train_blank_verified", False),
    ("train_blank_verified", 1), ("latch_k", 0),
    *[(key, None) for key in ("ckpt_step", "ckpt_policy_type", "ckpt_dataset_name",
                              "train_blank", "eval_blank", "train_blank_verified")],
])
def test_bad_condition_before_completion_and_on_resume(root, field, value, capsys):
    case = prepare(root)
    row, out, _ = case
    # 完了行を出す前に、実行側が書いた記録の 1 項目だけを変える。
    edit = f"del saved[{field!r}]" if value is None else f"saved[{field!r}] = {value!r}"
    change = f"""
import json
path = Path(sys.argv[1]) / "condition.json"
saved = json.loads(path.read_text())
{edit}
path.write_text(json.dumps(saved))
"""
    assert run(case, rollout_cmd=rollout(out, before_done=change))[0] == 8
    done = out / "done.json"
    assert not done.exists() and field in capsys.readouterr().err
    done.write_text(json.dumps({"name": row.name, "episodes": row.episodes, "server_state_dim": 10}))
    before = {path: path.read_bytes() for path in out.rglob("*.json")}
    assert run(case) == (3, []) and field in capsys.readouterr().err
    assert {path: path.read_bytes() for path in out.rglob("*.json")} == before


@pytest.mark.parametrize("name, dim", [
    (BASE, None), (BASE, True), (BASE, 10.0), (BASE, "10"), (BASE, 4), (NOFORCE, 10),
])
def test_resume_requires_server_dimension(root, name, dim, capsys):
    case = prepare(root, name)
    assert run(case, server(dims=(10 if name == BASE else 4,)))[0] == 0
    done = case[1] / "done.json"
    saved = json.loads(done.read_text())
    if dim is None:
        del saved["server_state_dim"]
    else:
        saved["server_state_dim"] = dim
    content = json.dumps(saved)
    done.write_text(content)
    assert run(case) == (3, []) and done.read_text() == content
    assert "server_state_dim" in capsys.readouterr().err


@pytest.mark.parametrize("done, expected", [(False, 3), (True, 0)])
def test_existing_output_is_untouched(root, done, expected):
    case = prepare(root, config=done)
    out = case[1]
    if done:
        assert run(case)[0] == 0
        (case[2] / "train_config.json").unlink()
    else:
        out.mkdir(parents=True)
        (out / "rollout.log").write_text("[R] DONE\n")
        (out / "condition.json").write_text("original")
    # 既存の出力を確認するだけなら、起動用の同意変数がなくても結果は変わらない。
    for name in CONSENT:
        del os.environ[name]
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert run(case) == (expected, [])
    assert {p: p.read_bytes() for p in out.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("filename", ["condition.json", "server.log", "rollout.log"])
def test_file_created_just_before_open_is_preserved(root, monkeypatch, filename):
    case = prepare(root)
    target = case[1] / filename
    original_open = Path.open

    def competing_open(path, *args, **kwargs):
        # 出力先の作成後、対象ファイルを開く直前に別の書き手が先に作った場合を再現する。
        if path == target and not path.exists():
            with original_open(path, "x") as stream:
                stream.write("original")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", competing_open)
    status, _ = run(case)
    assert status == 3
    assert target.is_file() and target.read_text() == "original"


@pytest.mark.parametrize("content", [None, "{", "{}", '{"dataset":{}}', '{"dataset":{"root":null}}',
                                     '{"dataset":{"root":"data/ur3e_snap1_noforce"}}'])
def test_invalid_training_config(root, content):
    case = prepare(root, config=False)
    if content is not None:
        (case[2] / "train_config.json").write_text(content)
    assert run(case) == (5, [])
    assert not case[1].exists()


@pytest.mark.parametrize("step", ["last", "step020000", "020000 ", "２０"])
def test_non_numeric_step_never_starts_children(root, step, capsys):
    row, out, ckpt = prepare(root)
    directory = ckpt.parent.rename(ckpt.parent.with_name(step))
    assert run((row, out, directory / "pretrained_model")) == (5, [])
    assert not out.exists() and "ckpt_step" in capsys.readouterr().err


def test_missing_weights_and_wrong_training_cameras(root):
    row, out, ckpt = prepare(root, TOP)
    assert run((row, out, root / "missing")) == (4, [])
    (root / row.data / "blank_cams.json").write_text('{"blank_cams":[]}')
    assert run((row, out, ckpt)) == (5, [])
    assert not out.exists()


@pytest.mark.parametrize("content", [None, "{", "{}", '{"type":"smolvla"}'])
def test_wrong_policy(root, content):
    case = prepare(root)
    path = case[2] / "config.json"
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    assert run(case) == (5, [])
    assert not case[1].exists()


@pytest.mark.parametrize("name", [BASE, TOP, "e2_topwrist_smolvla_force_s301", "e2_cut_front_smolvla_force_s301"])
@pytest.mark.parametrize("problem", ["missing", "unreadable", "key", "empty", "mismatch", "declaration"])
def test_stats_and_training_cameras(root, name, problem):
    case = prepare(root, name)
    data = root / case[0].data.replace("@PROTO@", str(root))
    path = data / "meta/stats.json"
    if problem == "missing":
        path.unlink()
    elif problem == "unreadable":
        path.write_bytes(b"\xff")
    elif problem == "declaration":
        if case[0].cam == "top":
            (data / "blank_cams.json").unlink()
        else:
            (data / "blank_cams.json").write_text('{"blank_cams":["front"]}')
    else:
        stats = json.loads(path.read_text())
        front = stats["observation.images.front"]
        if problem == "key":
            del front["max"]
        else:
            front["max"] = [[]] if problem == "empty" else [[[0.0]], [[0]], [[0]]]
        path.write_text(json.dumps(stats))
    assert run(case) == (5, [])
    assert not case[1].exists()


def test_last_is_resolved_once_before_check_and_launch(root, monkeypatch):
    row, out, ckpt = prepare(root, "e2_cut_front_smolvla_force_s301")
    last = Path(row.ckpt.replace("@PROTO@", str(root)))
    resolve = Path.resolve
    lookups = []

    def changing_last(path, *args, **kwargs):
        # 実際のリンクは作らず、2 回目に last を引くと別の重みになる状況を再現する。
        if path == last:
            lookups.append(path)
            return ckpt if len(lookups) == 1 else root / "changed"
        return resolve(path, *args, **kwargs)

    original = eval_e2.build_server_command
    monkeypatch.setattr(Path, "resolve", changing_last)
    monkeypatch.setattr(eval_e2, "find_condition", lambda name: row)
    monkeypatch.setattr(eval_e2, "build_server_command", lambda *args: server(("front",)) + original(*args)[2:])
    monkeypatch.setattr(eval_e2, "build_rollout_command", lambda *args: rollout(out))
    monkeypatch.setattr(eval_e2, "run_condition", partial(eval_e2.run_condition, stop_timeout=0.1))
    with checked_children() as children:
        assert eval_e2.main([row.name]) == 0
    saved = json.loads((out / "condition.json").read_text())
    assert lookups == [last] and saved["ckpt_step"] == ckpt.parent.name == "020000"
    assert saved["ckpt_policy_type"] == "smolvla"
    command = children[0].args
    assert command[command.index("--ckpt") + 1] == str(ckpt)


@pytest.mark.parametrize("content", ["", "{}", "{", "[]", '{"name":"other","episodes":2}',
                                     json.dumps({"name": BASE, "episodes": 3}),
                                     json.dumps({"name": BASE, "episodes": 2.0})])
def test_invalid_done_is_untouched(root, content):
    case = prepare(root)
    assert run(case)[0] == 0
    done = case[1] / "done.json"
    done.write_text(content)
    assert run(case) == (3, [])
    assert done.read_text() == content


def test_publish_done_does_not_overwrite(root, monkeypatch):
    case = prepare(root)
    done = case[1] / "done.json"
    publish = eval_e2.rename_exclusive

    def compete(source, target):
        assert not done.exists() and target == done
        assert json.loads(Path(source).read_text())["name"] == BASE
        done.write_text("original")
        publish(source, target)

    monkeypatch.setattr(eval_e2, "rename_exclusive", compete)
    assert run(case)[0] == 3
    assert done.read_text() == "original" and not list(case[1].glob(".done-*"))


def test_cleanup_preserves_reused_temporary_name(root, monkeypatch):
    case = prepare(root)

    def reuse_name(source, target):
        # 移動後に別の書き手が同じ一時ファイル名を使った状態を再現する。
        source.rename(target)
        with source.open("x") as stream:
            stream.write("other")

    monkeypatch.setattr(eval_e2, "rename_exclusive", reuse_name)
    assert run(case)[0] == 0
    other, = case[1].glob(".done-*")
    assert other.read_text() == "other"


def test_interrupted_write_never_publishes_done(root, monkeypatch):
    row, out, _ = prepare(root)
    out.mkdir(parents=True)
    monitor = eval_e2.Monitor(0.01, 1, 0.1, 1)
    dump = json.dump

    def interrupt(*args, **kwargs):
        dump(*args, **kwargs)
        monitor.mark_signal(signal.SIGTERM, None)

    monkeypatch.setattr(json, "dump", interrupt)
    eval_e2.write_done(out, row, monitor)
    assert not list(out.iterdir())


@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("use_link", [False, True])
def test_signal_at_publication(root, monkeypatch, after, use_link):
    case = prepare(root)
    out = case[1]
    # 公開後の中断ではファイルの同一性を調べる。リンクの代わりに移動して同じ実体を残す。
    publish = Path.rename if use_link else eval_e2.rename_exclusive

    def interrupt(source, target):
        if not after:
            signal.raise_signal(signal.SIGTERM)
        publish(source, target)
        if after:
            signal.raise_signal(signal.SIGTERM)

    if use_link:
        monkeypatch.setattr(eval_e2.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace())
        monkeypatch.setattr(os, "link", interrupt)
    else:
        monkeypatch.setattr(eval_e2, "rename_exclusive", interrupt)
    assert run(case)[0] == (0 if after else 143)
    assert (out / "done.json").is_file() == after
    assert not list(out.glob(".done-*"))


@pytest.mark.parametrize("error", [errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP])
def test_link_when_exclusive_rename_is_unsupported(root, error):
    row, out, _ = prepare(root)
    out.mkdir(parents=True)
    monitor = eval_e2.Monitor(0.01, 1, 0.1, 1)
    monitor.server_state_dim = 10
    with patch.object(eval_e2, "rename_exclusive", side_effect=OSError(error, "unsupported")), \
            patch.object(os, "link", side_effect=copy_exclusive) as link:
        assert eval_e2.write_done(out, row, monitor)
        done = out / "done.json"
        assert link.call_count == 1 and link.call_args.args[1] == done
        content = done.read_bytes()
        assert json.loads(content)["name"] == row.name and done.stat().st_nlink == 1
        with pytest.raises(FileExistsError):
            eval_e2.write_done(out, row, monitor)
        assert link.call_count == 2 and done.read_bytes() == content and list(out.iterdir()) == [done]


def test_link_failure_reports_publication_error(root, capsys):
    case = prepare(root)
    with patch.object(eval_e2, "rename_exclusive", side_effect=OSError(errno.EINVAL, "unsupported")), \
            patch.object(os, "link", side_effect=PermissionError):
        assert run(case)[0] == 3
    assert "完了の記録を置けませんでした" in capsys.readouterr().err
    assert not (case[1] / "done.json").exists() and not list(case[1].glob(".done-*"))


def test_late_camera_line_prevents_completion(root):
    case = prepare(root)
    out = case[1]
    extra = wait_for_file(out / "ep_0001/info.json") + """
print("[S] blank_cams=none")
Path(sys.argv[1]).touch()
signal.pause()
"""
    marker = root / "camera"
    status, _ = run(case, server(after_ready=extra) + [str(marker)], rollout(out, before_done=wait_for_file(marker)))
    assert status == 7 and not (out / "done.json").exists()


def test_server_done_timeout(root):
    case = prepare(root)
    started = root / "started"
    server_cmd = server(after_ready=wait_for_file(started) + 'print("[S] DONE steps=1 mean_infer_ms=2.0")')
    waiting = python("import pathlib, signal, sys; pathlib.Path(sys.argv[1]).touch(); signal.pause()", started)
    status, children = run(case, server_cmd, waiting, finish_timeout=0.25)
    assert status == 8 and children[0].returncode == 0 and children[1].returncode == -signal.SIGTERM
    assert not (case[1] / "done.json").exists()


def require_group_signals():
    """孫を作る前に、専用グループの停止が許可されているかを確認する。"""
    with subprocess.Popen(python("import time; time.sleep(1)"), start_new_session=True) as probe:
        try:
            os.killpg(probe.pid, signal.SIGTERM)
        except PermissionError:
            probe.kill()
            pytest.skip("グループ送信が許可されていないため、孫を起動しません")


def rollout_with_worker(pid_file, ignore_term):
    """評価用の Python がさらに子を起動した場合を再現する。"""
    grandchild = python("""
import os, signal, sys
from pathlib import Path
if sys.argv[2] == "True":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
# 安全用タイマーで終了した場合を、グループへの送信による終了と区別する。
def expired(sig, frame):
    Path(sys.argv[1]).with_suffix(".expired").touch()
    sys.exit(1)
signal.signal(signal.SIGALRM, expired)
signal.alarm(4)
Path(sys.argv[1]).write_text(str(os.getpid()))
signal.pause()
""", pid_file, ignore_term)
    return python("import subprocess, sys; sys.exit(subprocess.call(sys.argv[1:]))", *grandchild)


def assert_gone(pid_file, timeout=2):
    # 親が先に止まった場合、OS が孫を回収するまで少し待つ。
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.getpgid(pid)
        except ProcessLookupError:
            return
        time.sleep(0.01)
    pytest.fail("孫プロセスが残っています")


def check_grandchild(pid_file, status):
    # TERM が通っても、その後の KILL だけが拒否される環境もある。
    denied = pid_file.parent / "group_denied"
    if denied.is_file():
        assert_gone(pid_file, timeout=5)
        assert status == 10
        pytest.skip(f"孫を含むグループへの {denied.read_text()} が拒否されました")
    assert_gone(pid_file, timeout=5)
    assert not pid_file.with_suffix(".expired").exists(), "孫が安全用タイマーで終了しました"


@pytest.mark.parametrize("ignore_term", [False, True])
def test_server_failure_stops_rollout_and_grandchild(root, ignore_term, monkeypatch):
    require_group_signals()
    case = prepare(root)
    pid_file = root / "grandchild"
    command = server(after_ready=wait_for_file(pid_file) + "sys.exit(1)")
    rollout_cmd = rollout_with_worker(pid_file, ignore_term)
    signals = []
    send = eval_e2.signal_group

    def checked_send(child, sig):
        if child.args == rollout_cmd and sig:
            assert child.returncode is None
            signals.append(sig)
        return send(child, sig)

    monkeypatch.setattr(eval_e2, "signal_group", checked_send)
    status, children = run(case, command, rollout_cmd)
    check_grandchild(pid_file, status)
    assert status == 9 and len(children) == 2 and signals[0] == signal.SIGTERM
    if ignore_term:
        assert signals[-1] == signal.SIGKILL


def signal_target():
    """別の Python で評価の入口を呼ぶ。実際のコマンドはどちらも偽物に差し替える。"""
    root = Path(sys.argv[1])
    eval_e2.ROOT = root
    os.link = copy_exclusive
    eval_e2.Monitor.git_output = lambda *args: None
    mode = sys.argv[2]
    starting = mode == "server"
    row = find_condition(TOP)
    out = root / "out/e2" / row.name
    eval_e2.build_server_command = lambda *args: (
        python("import signal; print('started', flush=True); signal.pause()") if starting else server(("wrist",))
    )
    if mode in ("ignored", "single"):
        command = rollout(out, count=row.episodes, before_done=wait_for_file(root / "finish"))
    else:
        command = rollout_with_worker(root / "grandchild", mode == "ignore_term")
    eval_e2.build_rollout_command = lambda *args: command
    eval_e2.run_condition = partial(eval_e2.run_condition, stop_timeout=0.15, poll_interval=0.01)
    with checked_children() as children:
        status = eval_e2.main([TOP])
        assert len(children) == (1 if starting else 2)
    sys.exit(status)


@pytest.mark.parametrize("sig, expected, mode", [
    (signal.SIGTERM, 143, "server"),
    (signal.SIGTERM, 143, "rollout"),
    (signal.SIGTERM, 143, "ignore_term"),
    (signal.SIGINT, 130, "rollout"),
    (signal.SIGHUP, 129, "rollout"),
    (signal.SIGTERM, 143, "single"),
    (signal.SIGINT, 130, "single"),
    (signal.SIGHUP, 129, "single"),
    (signal.SIGHUP, 0, "ignored"),
])
def test_signal_during_run(root, sig, expected, mode):
    with_grandchild = mode in ("rollout", "ignore_term")
    if with_grandchild:
        require_group_signals()
    _, out, _ = prepare(root, TOP)
    marker = out / "server.log" if mode == "server" else out / "ep_0049/info.json"
    if with_grandchild:
        marker = root / "grandchild"
    # シグナルを送る前に、対象の子が実際に動き出すのを待つ。
    command = python("""
import sys
sys.path.insert(0, "tests")
from test_eval_e2_run import signal_target
signal_target()
""", root, mode)
    if mode == "ignored":
        command = python("""
import os, signal, sys
signal.signal(signal.SIGHUP, signal.SIG_IGN)
os.execv(sys.argv[1], sys.argv[1:])
""", *command)
    with checked_children():
        runner = subprocess.Popen(command, env=dict(os.environ))
        deadline = time.monotonic() + 4
        while not (marker.is_file() and marker.stat().st_size):
            assert runner.poll() is None and time.monotonic() < deadline
            time.sleep(0.01)
        runner.send_signal(sig)
        if mode == "ignored":
            (root / "finish").touch()
        status = runner.wait(timeout=3)
    if with_grandchild:
        check_grandchild(marker, status)
    assert status == expected
    assert (out / "done.json").exists() == (expected == 0)
