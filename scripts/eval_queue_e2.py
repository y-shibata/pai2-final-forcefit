"""指定したグループを順に評価する。省略時は全グループを実行する。"""

import os
import signal
import subprocess
import sys
import time

if __package__:
    from .e2_conditions import conditions
else:
    from e2_conditions import conditions


def run_queue(rows, command, *, wait_seconds=8):
    """各条件の名前をコマンドの末尾に付ける。待つのは条件と条件の間だけ。"""
    if signal.getsignal(signal.SIGCHLD) is signal.SIG_IGN:
        print("SIGCHLD が無視されているため、子プロセスを回収できません", file=sys.stderr)
        return 2
    record_seeds = os.environ.get("RECORD_SEEDS", "301").split()
    signum = None

    def mark_signal(sig, frame):
        # Popen の起動や wait を中断しても、子の操作は下のループだけで行う。
        nonlocal signum
        signum = signum or sig

    previous = {sig: signal.signal(sig, mark_signal)
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
                if signal.getsignal(sig) is not signal.SIG_IGN}
    ok = ng = server_errors = 0
    try:
        for index, row in enumerate(rows):
            if index:
                deadline = time.monotonic() + wait_seconds
                while not signum:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    time.sleep(min(0.05, remaining))
            if signum:
                return 128 + signum

            record = "1" if str(row.seed) in record_seeds else "0"
            with subprocess.Popen([*command, row.name], stdin=subprocess.DEVNULL,
                                  env=dict(os.environ, RECORD=record)) as child:
                while not signum:
                    try:
                        child.wait(timeout=0.05)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if signum and child.returncode is None:
                    child.send_signal(signum)
                    child.wait()
                status = child.returncode

            # シグナルで直接終了した場合もシェルと同じ終了値にそろえる。
            if status < 0:
                status = 128 - status
            print(f"{row.name} exit={status}", flush=True)
            if status == 10:
                print("子プロセスが残っている可能性があるため、キューを止めます", file=sys.stderr)
                return 1
            if signum:
                return 128 + signum
            if status in (129, 130, 143):
                return status
            server_errors = server_errors + 1 if status in (6, 7) else 0
            if server_errors >= 2:
                print("推論サーバーの準備またはカメラ・力覚の照合に 2 条件続けて失敗したため、キューを止めます",
                      file=sys.stderr)
                return 1
            if status == 0:
                ok += 1
            else:
                ng += 1
        print(f"QUEUE_DONE ok={ok} ng={ng}", flush=True)
        return 1 if ng else 0
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    table = conditions()
    groups = dict.fromkeys(args or table)
    for group in groups:
        if group not in table:
            print(f"不明なグループです {group!r}", file=sys.stderr)
            return 2
    rows = [row for group in groups for row in table[group]]
    return run_queue(rows, [sys.executable, "-B", "scripts/eval_e2.py"])


if __name__ == "__main__":
    sys.exit(main())
