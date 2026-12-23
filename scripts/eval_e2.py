"""E2 の 1 条件を実行し、評価結果がそろったときだけ完了を記録する。"""

import ctypes
import errno
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from .e2_conditions import check_dataset, expected_state_dim, find_condition, is_checkpoint_step, read_results
else:
    from e2_conditions import check_dataset, expected_state_dim, find_condition, is_checkpoint_step, read_results


ROOT = Path(__file__).resolve().parents[1]


def build_server_command(row, ckpt, lerobot_py):
    command = [str(lerobot_py), "scripts/policy_server.py", "--ckpt", str(ckpt), "--port", str(row.port)]
    if row.eval_blank:
        command.extend(["--blank_cams", *row.eval_blank])
    return [*command, *row.server_args.split()]


def build_rollout_command(row, out, proto, isaac_env, record):
    command = [
        str(isaac_env / "bin/python"), str(ROOT / "scripts/snap_rollout_batch.py"),
        "--usd", str(proto / "assets/ur3e_2f85.usda"), "--out", str(out), "--controller", "remote",
        "--port", str(row.port), "--episodes", str(row.episodes), "--num_envs", "25", "--seed", str(row.seed),
        "--force_noise", "0.5", "--sock_dz_mm", "6", "--max_offset_mm", "1", "--shots", "2",
        *row.rollout_cam_args.split(),
    ]
    if row.plug_usd:
        # シミュレーターの作業ディレクトリは Isaac Lab なので、絶対パスを渡す。
        command.extend(["--plug_usd", str(ROOT / row.plug_usd)])
    if row.latch_k:
        command.extend(["--latch_k", str(row.latch_k)])
    if record:
        command.append("--record")
    return command


def check_rollout_environment(python):
    """Python の実行可否と同意変数の有無を確認し、値は変更も表示もしない。"""
    errors = []
    if not os.access(python, os.X_OK) or not Path(python).is_file():
        errors.append("ISAAC_ENV/bin/python が見つからないか実行できません")
    consent = ("OMNI_KIT_ACCEPT_EULA", "ACCEPT_EULA", "PRIVACY_CONSENT")
    missing = [name for name in consent if not os.environ.get(name)]
    if missing:
        errors.append(f"環境変数 {', '.join(missing)} が未設定です")
    if errors:
        print("。".join(errors), file=sys.stderr)
        return False
    return True


def check_weights(row, ckpt, data):
    """学習元の名前だけを記録し、学習機の絶対パスは残さない。"""
    config = json.loads((ckpt / "train_config.json").read_text(encoding="utf-8"))
    dataset_name = Path(config["dataset"]["root"]).name
    if dataset_name != row.dataset_name:
        raise ValueError("重みの学習データ名が条件と一致しません")
    policy = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))["type"]
    if policy != row.policy:
        raise ValueError("重みの方策が条件と一致しません")
    source = check_dataset(row, data / "blank_cams.json")
    return dict(ckpt_dataset_name=dataset_name, ckpt_step=ckpt.parent.name, ckpt_policy_type=policy,
                train_blank_verified=True, train_blank_source=source)


def write_json(path, data):
    # 同時に別の実行がファイルを作った場合も、既存の内容は変更しない。
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def rename_exclusive(source, target):
    """同じディレクトリ内で、移動先が存在しない場合だけ名前を変える。"""
    # 通常の os.rename は既存ファイルを置き換えるため、OS の排他的な名前変更を使う。
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        rename_excl = 0x4
        result = libc.renamex_np(src, dst, rename_excl)
    elif sys.platform != "darwin" and hasattr(libc, "renameat2"):
        at_fdcwd, rename_noreplace = -100, 1
        result = libc.renameat2(at_fdcwd, src, at_fdcwd, dst, rename_noreplace)
    else:
        raise OSError(errno.ENOSYS, "排他的な名前変更を利用できません")
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


class PublishInterrupted(Exception):
    """完了記録の公開中にシグナルを受けた。"""


def publish_done(source, target, monitor):
    """シグナルで公開操作だけを中断できるようにする。"""
    try:
        monitor.publishing = True
        if monitor.signum:
            return False
        try:
            rename_exclusive(source, target)
        except OSError as exc:
            if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOTSUP):
                raise
            # 同じディレクトリ内で、既存の done.json を置き換えずに公開する。
            os.link(source, target)
        return True
    finally:
        monitor.publishing = False


def write_done(out, row, monitor):
    """一時ファイルを閉じるまで、他の実行や集計からは未完了に見えるようにする。"""
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=out, prefix=".done-", delete=False)
    source, target = Path(temp.name), out / "done.json"
    original = None
    published = False
    try:
        with temp:
            original = os.fstat(temp.fileno())
            json.dump(dict(name=row.name, episodes=row.episodes, server_state_dim=monitor.server_state_dim,
                           finished_at=datetime.now(timezone.utc).isoformat()), temp, indent=2)
            temp.write("\n")
        try:
            published = publish_done(source, target, monitor)
        except PublishInterrupted:
            # 名前変更やリンク作成の直後なら完了。別の実行が置いた記録とは区別する。
            try:
                published = os.path.samestat(original, target.lstat())
            except FileNotFoundError:
                published = False
        return published
    finally:
        # 名前変更後に別のファイルが同じ名前で作られても消さない。
        try:
            if original is None or os.path.samestat(original, source.lstat()):
                source.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            if not published:
                raise
            print("完了記録の一時ファイルを削除できませんでした", file=sys.stderr)


def cameras_match(lines, row):
    expected = ",".join(row.eval_blank) or "none"
    actual = [line for line in lines if line.startswith(b"[S] blank_cams=")]
    return actual == [f"[S] blank_cams={expected}".encode()]


def server_state_dim(lines, row):
    """重みのパスには空白も入るため、chunk の直前から状態の次元を読む。"""
    loaded = [line for line in lines if line.startswith(b"[S] loaded ")]
    if len(loaded) != 1:
        return None
    match = re.match(rb"^\[S\] loaded .+ state_dim=([0-9]+) chunk=", loaded[0])
    expected = expected_state_dim(row.name)
    if match and match[1] == str(expected).encode():
        return expected
    return None


def has_log_line(log, prefix):
    with log.open("rb") as stream:
        return any(line.startswith(prefix) for line in stream)


def server_completed(log):
    # policy_server.py は steps の後に mean_infer_ms を出す。小数や 0 は受け付けない。
    with log.open("rb") as stream:
        return any(re.match(rb"^\[S\] DONE steps=0*[1-9][0-9]*(?:\s|$)", line) for line in stream)


def kqueue_exited(pid):
    """macOS では、終了通知を使って回収前に子の終了を検出する。"""
    event = select.kevent(pid, filter=select.KQ_FILTER_PROC, flags=select.KQ_EV_ADD,
                          fflags=select.KQ_NOTE_EXIT)
    with closing(select.kqueue()) as queue:
        # 登録に失敗した場合も、終了通知とは区別して Monitor.status で扱う。
        return bool(queue.control([event], 1, 0))


def signal_group(child, sig):
    """専用セッションを起動した Popen がまだ番号を保持している間だけ送る。"""
    if child.returncode is not None:
        return False
    try:
        os.killpg(child.pid, sig)
        return True
    except ProcessLookupError:
        return False


class Monitor:
    """シグナルを受けたときも、起動した子を通常の処理の中で回収する。"""

    def __init__(self, poll_interval, ready_timeout, stop_timeout, finish_timeout):
        self.interval = poll_interval
        self.ready_timeout = ready_timeout
        self.stop_timeout = stop_timeout
        self.finish_timeout = finish_timeout
        self.signum = None
        self.publishing = False
        self.server_state_dim = None
        self.group_failed = False
        self.unreaped = []

    def mark_signal(self, signum, frame):
        if self.signum is None:
            self.signum = signum
            # 子の停止や一時ファイルの後始末は途中で抜けない。公開操作だけを中断する。
            if self.publishing:
                raise PublishInterrupted

    def status(self, child):
        """実行中なら None。終了しても、グループを止めるまで番号を確保する。"""
        if child in self.unreaped:
            return 1
        if child.returncode is not None:
            return child.returncode
        try:
            if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
                result = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                if result is None or not result.si_pid:
                    return None
                # Linux では終了値も回収せずに読める。シグナル終了は Popen と同じ負数で表す。
                return result.si_status if result.si_code == os.CLD_EXITED else -result.si_status
            if hasattr(select, "kqueue"):
                if kqueue_exited(child.pid):
                    # macOS の通知だけでは終了値が分からないので、残りを止めて回収する。
                    self.finish_group(child)
                    if child in self.unreaped:
                        return 1
                return child.returncode
            return child.poll()
        except ChildProcessError:
            # 番号が再利用されうるため、以後この番号にもグループにも送らない。
            child.returncode = 1
            self.group_failed = True
            print(f"リーダー {child.pid} は回収済みでグループの停止を確認できません", file=sys.stderr)
            return child.returncode
        except OSError:
            # 生存確認を繰り返さず、まだ番号を保持している子だけをここで止める。
            self.group_failed = True
            print(f"子プロセス {child.pid} の生存を確認できません", file=sys.stderr)
            self.finish_group(child, status_failed=True)
            return 1

    def kill_leader(self, child):
        """個別の停止が拒否されても、回収の試行とほかの子の停止を続ける。"""
        try:
            child.kill()
        except OSError:
            self.group_failed = True
            print(f"子プロセス {child.pid} を個別に止められませんでした", file=sys.stderr)

    def reap(self, child):
        """回収できなかった子は、終了値を未確定のままにして以後の停止処理から外す。"""
        try:
            child.wait(timeout=self.stop_timeout)
        except (subprocess.TimeoutExpired, OSError):
            self.group_failed = True
            self.unreaped.append(child)
            print(f"子プロセス {child.pid} を回収できないため、待機を打ち切ります", file=sys.stderr)

    def finish_group(self, child, *, term_denied=False, status_failed=False):
        # 個別の停止でもリーダーが回収されうるため、グループへの KILL を先に済ませる。
        if child.returncode is not None or child in self.unreaped:
            return
        try:
            signal_group(child, signal.SIGKILL)
        except OSError:
            self.group_failed = True
            print(f"リーダー {child.pid} のグループの残りを止められなかった可能性があります", file=sys.stderr)
            kill_leader = True
        else:
            if term_denied:
                print(f"リーダー {child.pid} のグループへの TERM が拒否されました", file=sys.stderr)
            kill_leader = term_denied or status_failed
        if kill_leader and child.returncode is None:
            self.kill_leader(child)
        self.reap(child)

    def stop(self, *children):
        pending = []
        for child in children:
            if child is None or child.returncode is not None:
                continue
            if self.status(child) is not None:
                self.finish_group(child)
                continue
            try:
                sent = signal_group(child, signal.SIGTERM)
            except OSError:
                # TERM だけが拒否された場合も、グループに残る子まで止める。
                self.group_failed = True
                self.finish_group(child, term_denied=True)
                continue
            if sent:
                pending.append(child)
            else:
                self.reap(child)

        # 未回収のリーダーだけでもグループは存在する。リーダーの終了を待ち、
        # 終了した組から順に、残ったプロセスに KILL を送る。
        deadline = time.monotonic() + self.stop_timeout
        while pending:
            for child in pending.copy():
                if self.status(child) is not None or time.monotonic() >= deadline:
                    self.finish_group(child)
                    pending.remove(child)
            if pending:
                time.sleep(max(0, min(self.interval, deadline - time.monotonic())))

    def git_output(self, *args):
        """Git の情報が取れなくても評価を続ける。中断時には照会も止める。"""
        if self.signum or self.group_failed:
            return None
        try:
            child = subprocess.Popen(["git", "--no-optional-locks", *args], cwd=ROOT,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                while not self.signum:
                    try:
                        output, _ = child.communicate(timeout=self.interval)
                        return output.strip() if child.returncode == 0 else None
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                # Git は専用セッションを作らないので、照会の子だけを止める。
                if child.returncode is None:
                    try:
                        child.terminate()
                        child.wait(timeout=self.stop_timeout)
                    except (subprocess.TimeoutExpired, OSError):
                        self.kill_leader(child)
                        self.reap(child)
                child.stdout.close()
        except OSError:
            return None

    def start(self, command, log, *, cwd=None, simulator=False):
        """ログを排他的に作成する。ログの作成失敗とコマンドの起動失敗を区別する。"""
        with log.open("xb") as stream:
            if self.signum:
                return None
            env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE=os.environ.get("HF_HUB_OFFLINE") or "1")
            # シミュレーターだけ利用データの送信を止める。同意の設定は親から引き継ぐ。
            if simulator:
                env["NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED"] = "1"
            try:
                return subprocess.Popen(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                        start_new_session=True)
            except OSError:
                return None

    def wait_ready(self, server, log, row):
        deadline = time.monotonic() + self.ready_timeout
        while not self.signum:
            if self.status(server) is not None:
                return 6
            if has_log_line(log, b"[S] READY"):
                # READY を出してすぐに終了するサーバーでは評価を開始しない。
                time.sleep(self.interval)
                if self.status(server) is not None:
                    return 6
                lines = log.read_bytes().splitlines()
                self.server_state_dim = server_state_dim(lines, row)
                return 0 if self.server_state_dim is not None and cameras_match(lines, row) else 7
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return 6
            time.sleep(min(self.interval, remaining))
        return 128 + self.signum

    def evaluate(self, row, out, server_cmd, rollout_cmd, rollout_cwd):
        server_log = out / "server.log"
        rollout_log = out / "rollout.log"
        server = rollout = None
        try:
            server = self.start(server_cmd, server_log)
            if server is None:
                return 6
            status = self.wait_ready(server, server_log, row)
            if status:
                return status
            if self.status(server) is not None:
                return 6
            # Isaac Lab のディレクトリで動かすのはシミュレーターだけ。
            rollout = self.start(rollout_cmd, rollout_log, cwd=rollout_cwd, simulator=True)
            if rollout is None:
                return 8

            # 評価は結果を書き終える前にサーバーに終了を頼む。正常終了を確認した後も
            # シグナルを確認しながら評価の終了を待つ。
            deadline = None
            while not self.signum:
                finished = self.status(rollout) is not None
                server_status = self.status(server) if deadline is None else None
                if server_status is not None:
                    deadline = time.monotonic() + self.finish_timeout
                    if server_status != 0 or not server_completed(server_log):
                        return 8 if finished else 9
                if finished:
                    break
                delay = self.interval
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return 8
                    delay = min(delay, remaining)
                time.sleep(delay)
            if self.signum:
                return 128 + self.signum
        finally:
            self.stop(rollout, server)

        if rollout.returncode != 0:
            return 8
        # 準備完了後に行が追加された場合も重複を検出する。
        lines = server_log.read_bytes().splitlines()
        if not cameras_match(lines, row) or server_state_dim(lines, row) != self.server_state_dim:
            return 7
        if not has_log_line(rollout_log, b"[R] DONE"):
            return 8
        try:
            read_results(out, row=row, require_done=False)
        except (OSError, ValueError) as exc:
            print(f"{row.name} {exc}", file=sys.stderr)
            return 8
        return 0


def run_condition(row, make_server_command, rollout_cmd, *, out, ckpt, data, rollout_cwd, record=False,
                  poll_interval=0.1, ready_timeout=120, stop_timeout=20, finish_timeout=120):
    """コマンド・出力先・重み・待ち時間を指定して 1 条件を実行する。"""
    if signal.getsignal(signal.SIGCHLD) is signal.SIG_IGN:
        print("SIGCHLD が無視されているため、子プロセスを回収できません", file=sys.stderr)
        return 2
    if (out / "done.json").is_file():
        try:
            read_results(out, row=row)
        except (OSError, ValueError) as exc:
            print(f"{row.name} {exc}。出力先を上書きしません", file=sys.stderr)
            return 3
        print(f"{row.name} 済み")
        return 0
    if out.exists() or out.is_symlink():
        print(f"{row.name} の出力先が既にあり、未完了のため上書きしません", file=sys.stderr)
        return 3
    # 完了済みの条件を飛ばした後、出力先や子プロセスを作る前に確認する。
    if row.plug_usd and not (ROOT / row.plug_usd).is_file():
        print(f"{row.name} の差し込み側の部品がありません（{row.plug_usd}）", file=sys.stderr)
        return 4
    if not check_rollout_environment(rollout_cmd[0]):
        return 2
    try:
        # last の指す先が途中で変わっても、照合・記録・推論は同じ重みを使う。
        ckpt = ckpt.resolve()
        if not ckpt.is_dir():
            print(f"{row.name} の重みがありません", file=sys.stderr)
            return 4
        if not is_checkpoint_step(ckpt.parent.name):
            print(f"{row.name} の学習ステップ（ckpt_step）を特定できません。"
                  "pretrained_model の親ディレクトリ名には半角数字だけを使ってください", file=sys.stderr)
            return 5
        weights = check_weights(row, ckpt, data)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        print(f"{row.name} の方策、学習設定またはカメラの指定を照合できません", file=sys.stderr)
        return 5

    server_cmd = make_server_command(ckpt)
    monitor = Monitor(poll_interval, ready_timeout, stop_timeout, finish_timeout)
    previous = {sig: signal.signal(sig, monitor.mark_signal)
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                if signal.getsignal(sig) is not signal.SIG_IGN}
    try:
        # 最後のディレクトリを作れた実行だけが先に進む。
        out.mkdir(parents=True)
        head = monitor.git_output("log", "-1", "--format=%H")
        changes = monitor.git_output("status", "--porcelain")
        if monitor.group_failed:
            return 10
        if monitor.signum:
            return 128 + monitor.signum
        condition = row._asdict()
        # シミュレーターの既定値を使う項目は省き、従来の記録形式を保つ。
        if not row.plug_usd:
            del condition["plug_usd"]
        if not row.latch_k:
            del condition["latch_k"]
        condition.update(weights, record=record, git_head=head.decode() if head else "",
                         git_dirty=bool(changes) if changes is not None else None)
        write_json(out / "condition.json", condition)
        status = monitor.evaluate(row, out, server_cmd, rollout_cmd, rollout_cwd)
        if status == 0 and not monitor.group_failed and not monitor.signum:
            try:
                if write_done(out, row, monitor):
                    return 0
            except OSError:
                print(f"{row.name} 完了の記録を置けませんでした", file=sys.stderr)
                return 3
    except OSError:
        status = 3
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

    if monitor.group_failed:
        return 10
    if monitor.signum:
        return 128 + monitor.signum
    if status:
        reason = {
            3: "出力先を作成または読み書きできません",
            6: "推論サーバーが準備できませんでした",
            7: "推論サーバーで黒くするカメラまたは状態の次元（state_dim）が条件と一致しません",
            8: "評価が完了しませんでした",
            9: "評価中に推論サーバーが異常終了しました",
        }
        print(f"{row.name} {reason[status]}", file=sys.stderr)
    return status


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("eval_e2.sh <name> の形で条件名を指定してください", file=sys.stderr)
        return 2
    try:
        row = find_condition(args[0])
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    workspace = Path.home() / "isaac_ws"
    # Isaac Lab のディレクトリへ移動しても同じ場所を指すようにする。
    # 仮想環境の Python がリンクの場合も、そのパスのまま起動する。
    proto = ROOT / (os.environ.get("PROTO") or workspace / "ur3e_force_vla")
    isaaclab_dir = ROOT / (os.environ.get("ISAACLAB_DIR") or workspace / "IsaacLab3")
    isaac_env = ROOT / (os.environ.get("ISAAC_ENV") or isaaclab_dir / ".venv")
    lerobot_py = ROOT / (os.environ.get("LEROBOT_PY") or proto / ".venv-lerobot/bin/python")
    record = os.environ.get("RECORD") == "1"
    # 展開したパスはコマンドだけに渡し、条件表の @PROTO@ は記録に残す。
    ckpt = ROOT / row.ckpt.replace("@PROTO@", str(proto))
    data = ROOT / row.data.replace("@PROTO@", str(proto))
    out = ROOT / "out/e2" / row.name
    rollout = build_rollout_command(row, out, proto, isaac_env, record)
    return run_condition(row, lambda path: build_server_command(row, path, lerobot_py), rollout,
                         out=out, ckpt=ckpt, data=data, rollout_cwd=isaaclab_dir, record=record)


if __name__ == "__main__":
    sys.exit(main())
