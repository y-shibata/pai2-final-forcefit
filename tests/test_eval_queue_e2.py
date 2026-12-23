"""実際の評価を起動せず、条件の順序・録画指定と中断時の処理を検査する。"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from scripts import eval_queue_e2
from scripts.e2_conditions import conditions
from test_eval_e2_run import CONSENT, assert_gone, checked_children, python


def test_group_selection(monkeypatch):
    table = conditions()
    monkeypatch.setattr(eval_queue_e2, "run_queue", lambda rows, command: (rows, command))
    rows, command = eval_queue_e2.main([])
    assert rows == [row for group in table.values() for row in group]
    assert len(rows) == 64
    assert [row.name for row in rows[:40:8]] == [
        "e2_top_act_force_s301", "e2_topwrist_act_force_s301", "e2_base_act_force_s301",
        "e2_cut_front_smolvla_force_s301", "e2_hoodwrist_act_force_s301",
    ]
    assert eval_queue_e2.main(["hood"])[0] == rows[32:40]
    assert eval_queue_e2.main(["hood_more"])[0] == rows[40:44]
    assert [row.name for row in rows[40:44]] == [
        "e2_hoodwrist_smolvla_force_s303", "e2_hoodwrist_smolvla_noforce_s303",
        "e2_hoodwrist_smolvla_force_s304", "e2_hoodwrist_smolvla_noforce_s304",
    ]
    assert eval_queue_e2.main(["hood_latch"])[0] == rows[44:52]
    assert [row.name for row in rows[44:52]] == [
        "e2_hoodk2000_smolvla_force_s301", "e2_hoodk6000_smolvla_force_s301",
        "e2_hoodk2000_smolvla_noforce_s301", "e2_hoodk6000_smolvla_noforce_s301",
        "e2_hoodk2000_smolvla_force_s302", "e2_hoodk6000_smolvla_force_s302",
        "e2_hoodk2000_smolvla_noforce_s302", "e2_hoodk6000_smolvla_noforce_s302",
    ]
    assert eval_queue_e2.main(["hood_mix"])[0] == rows[52:]
    assert [row.port for row in rows[52:]] == list(range(5753, 5765))
    assert command == [sys.executable, "-B", "scripts/eval_e2.py"]
    assert eval_queue_e2.main(["cut", "top", "cut"])[0] == table["cut"] + table["top"]
    assert eval_queue_e2.main(["top", "other"]) == 2


@pytest.mark.parametrize("env, record", [({}, "0"), ({"RECORD_SEEDS": "303 304"}, "1")])
def test_hood_more_record_seeds(monkeypatch, env, record):
    # 既定で録画する種は 301 だけなので、追加の 4 条件は明示したときだけ録画する。
    monkeypatch.setattr(os, "environ", env)
    command = python(f'import os; assert os.environ["RECORD"] == {record!r}')
    with checked_children() as children:
        assert eval_queue_e2.run_queue(conditions()["hood_more"], command, wait_seconds=0) == 0
    assert len(children) == 4


@pytest.mark.parametrize("consent", [CONSENT, {}])
def test_queue_passes_launch_environment_unchanged(monkeypatch, consent):
    # キューが、指定された同意の値を変えたり未設定の変数を補ったりしないことを確かめる。
    env = {"ISAACLAB_DIR": "my lab", "ISAAC_ENV": "my env", **consent}
    monkeypatch.setattr(os, "environ", env.copy())
    command = python(f"""
import os
assert all(os.environ.get(name) == value for name, value in {env!r}.items())
assert all(name not in os.environ for name in {tuple(CONSENT.keys() - consent.keys())!r})
""")
    with checked_children():
        assert eval_queue_e2.run_queue(conditions()["top"][:1], command, wait_seconds=0) == 0


def test_queue_keeps_ignored_hup(monkeypatch):
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        def rows():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            signal.raise_signal(signal.SIGHUP)
            yield conditions()["base"][0]

        monkeypatch.setattr(os, "environ", {})
        with checked_children() as children:
            assert eval_queue_e2.run_queue(rows(), python("pass"), wait_seconds=0) == 0
        assert len(children) == 1 and children[0].returncode == 0
    finally:
        signal.signal(signal.SIGHUP, previous)


def test_queue_rejects_ignored_sigchld(monkeypatch, capsys):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("子を起動しました"))
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        assert eval_queue_e2.main(["base"]) == 2
        assert "SIGCHLD" in capsys.readouterr().err
    finally:
        signal.signal(signal.SIGCHLD, previous)


def test_queue_does_not_signal_reaped_child(monkeypatch):
    wait = subprocess.Popen.wait

    def interrupt_after_wait(child, timeout=None):
        # wait が終了値を保存した直後に中断された場合も、回収済みの番号には送らない。
        status = wait(child, timeout=timeout)
        if timeout == 0.05:
            signal.raise_signal(signal.SIGTERM)
        return status

    monkeypatch.setattr(os, "environ", {})
    with patch.object(subprocess.Popen, "wait", interrupt_after_wait), \
            patch.object(subprocess.Popen, "send_signal") as send, checked_children() as children:
        assert eval_queue_e2.run_queue(conditions()["base"][:2], python("pass"), wait_seconds=0) == 143
    assert [child.returncode for child in children] == [0]
    send.assert_not_called()


@pytest.mark.parametrize("seeds, expected", [
    (None, ["1", "1", "0", "0"]), ("", ["0"] * 4), ("301\t302", ["1"] * 4), ("1301 302", ["0", "0", "1", "1"]),
])
def test_order_record_and_counts(monkeypatch, capsys, seeds, expected):
    rows = conditions()["base"][:4]
    with TemporaryDirectory() as tmp:
        log = Path(tmp) / "calls"
        env = {"TMPDIR": tmp}
        if seeds is not None:
            env["RECORD_SEEDS"] = seeds
        monkeypatch.setattr(os, "environ", env)
        command = python("""
import os, sys
with open(sys.argv[1], "a") as stream:
    print(sys.argv[2], os.environ["RECORD"], file=stream)
sys.exit(8 if sys.argv[2].endswith("noforce_s301") else 0)
""", log)
        with checked_children() as children:
            assert eval_queue_e2.run_queue(rows, command, wait_seconds=0) == 1
        assert len(children) == 4
        assert log.read_text().splitlines() == [f"{row.name} {record}" for row, record in zip(rows, expected)]
        assert capsys.readouterr().out.splitlines() == [
            *(f"{row.name} exit={status}" for row, status in zip(rows, (0, 8, 0, 0))),
            "QUEUE_DONE ok=3 ng=1",
        ]


@pytest.mark.parametrize("codes, count, expected", [
    ([6, 7, 0], 2, 1), ([7, 7, 0], 2, 1), ([7, 8, 6, 6, 0], 4, 1),
    ([129, 0], 1, 129), ([130, 0], 1, 130), ([143, 0], 1, 143),
    ([0, 0], 2, 0), ([10, 0], 1, 1), ([0, 10, 0], 2, 1),
])
def test_stop_conditions(codes, count, expected, capsys, monkeypatch):
    rows = conditions()["top"][:len(codes)]
    exits = {row.name: code for row, code in zip(rows, codes)}
    command = python(f"import sys; sys.exit({exits!r}[sys.argv[1]])")
    monkeypatch.setattr(os, "environ", {})
    with checked_children() as children:
        assert eval_queue_e2.run_queue(rows, command, wait_seconds=0) == expected
    assert [child.returncode for child in children] == codes[:count]
    result = capsys.readouterr()
    assert ("QUEUE_DONE ok=2 ng=0" in result.out) == (expected == 0)
    assert ("2 条件" in result.err) == (expected == 1 and 10 not in codes)
    assert ("残っている" in result.err) == (10 in codes)


@pytest.mark.parametrize("between", [False, True])
def test_term_stops_queue_and_reaps_child(between):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        pid_file, received, log = root / "pid", root / "signal", root / "log"
        # 条件間の待ちを試すときだけ最初の条件を完了させる。それ以外は TERM を待つ。
        fake = python("""
import os, signal, sys
from pathlib import Path
def finish(sig, frame):
    Path(sys.argv[2]).write_text(str(sig))
    sys.exit(0)
signal.signal(signal.SIGTERM, finish)
Path(sys.argv[1]).write_text(str(os.getpid()))
if sys.argv[3] == "False":
    signal.pause()
""", pid_file, received, between)
        runner = python("""
import sys
from scripts.e2_conditions import conditions
from scripts.eval_queue_e2 import run_queue
sys.exit(run_queue(conditions()["top"][:2], sys.argv[1:], wait_seconds=30))
""", *fake)
        with checked_children(), log.open("w") as stream:
            queue = subprocess.Popen(runner, env={"TMPDIR": tmp}, stdout=stream)
            deadline = time.monotonic() + 3
            while not (pid_file.is_file() and pid_file.stat().st_size and (not between or "exit=0" in log.read_text())):
                assert time.monotonic() < deadline and queue.poll() is None
                time.sleep(0.01)
            queue.send_signal(signal.SIGTERM)
            assert queue.wait(timeout=2) == 143
        assert_gone(pid_file)
        assert log.read_text().count("exit=") == 1 and "QUEUE_DONE" not in log.read_text()
        if between:
            assert not received.exists()
        else:
            assert int(received.read_text()) == signal.SIGTERM
