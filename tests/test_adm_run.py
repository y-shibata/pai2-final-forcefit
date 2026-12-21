"""実際の GPU やシミュレーターを使わずに、お手本集めの起動と終了を確かめる。"""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BASE = Path("isaac_ws/ur3e_force_vla")
LOG = BASE / "logs/adm_sample.log"
PID = LOG.with_suffix(".pid")


def write_command(path, body):
    path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    path.chmod(0o700)


@pytest.fixture
def home():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / LOG.parent).mkdir(parents=True)
        (root / "my lab").mkdir()
        commands = root / "my env/bin"
        commands.mkdir(parents=True)
        # セッションを切り離さず、同じ PID のまま偽の Python に置き換える。
        for name in ("setsid", "nohup"):
            write_command(commands / name, 'exec "$@"')
        write_command(commands / "nvidia-smi", "echo 0")
        write_command(commands / "sleep", "exec /bin/sleep 0.01")
        # 他のプロセスは調べず、停止前の照合には起動時に記録した引数を返す。
        write_command(commands / "ps", """
[ "$1" = "-ww" ] || exit 0
{ read -r pid; read -r script; } < "$HOME/args"
[ "$5" = "$pid" ] && kill -0 "$pid" 2>/dev/null || exit 1
printf 'python %s --usd\\n' "$script"
""")
        yield root


def run_adm(home, body, **options):
    # 親の環境を使わず、子の中でテレメトリの設定と同意値の引き継ぎを確認する。
    env = dict(HOME=str(home), PATH=f"{home}/my env/bin:/usr/bin:/bin", TMPDIR=str(home),
               ISAAC_ENV="my env", ISAACLAB_DIR="my lab", NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED="0",
               OMNI_KIT_ACCEPT_EULA="test-kit", ACCEPT_EULA="test-eula", PRIVACY_CONSENT="test-privacy")
    env.update(options)
    write_command(home / "my env/bin/python", """
[ "$NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED" = 1 ] || exit 21
[ "$OMNI_KIT_ACCEPT_EULA" = test-kit ] && [ "$ACCEPT_EULA" = test-eula ] && [ "$PRIVACY_CONSENT" = test-privacy ] || exit 22
printf '%s\\n' "$$" "$@" > "$HOME/args"
""" + body)
    command = ["/bin/bash", os.path.relpath(SCRIPTS / "adm_run.sh", home), "sample", "--shots", "2"]
    result = subprocess.run(command, cwd=home, env=env, capture_output=True, text=True, timeout=10)
    if (home / PID).exists():
        pid, *args = (home / "args").read_text().splitlines()
        assert (home / PID).read_text().split() == [pid]
        assert args == [
            str(SCRIPTS / options.get("SCRIPT", "snap_adm.py")), "--usd", str(home / BASE / "assets/ur3e_2f85.usda"),
            "--out", str(home / BASE / "out/20261130_adm/sample"), "--shots", "2",
        ]
        with pytest.raises(ProcessLookupError):
            os.getpgid(int(pid))
    return result


@pytest.mark.parametrize("body, expected", [
    ("echo '[R] DONE'", 0),
    ("echo '[R] DONE'; exit 7", 1),
    ("echo 'Traceback new'; exit 7", 1),
    ("echo 'prefix [R] DONE'", 1),
])
def test_completion_requires_current_done_and_zero_exit(home, body, expected):
    log = home / LOG
    log.write_text("[R] DONE old\nTraceback old\n")
    result = run_adm(home, body)
    assert result.returncode == expected
    assert (home / PID).is_file()
    assert "old" not in log.read_text()
    if "Traceback" in body:
        assert "Traceback new" in result.stdout


@pytest.mark.parametrize("done, expected", [(True, 0), (False, 3)])
def test_stop_after_done_or_timeout(home, done, expected):
    # 子の起動を確認した時点で時計を 1 秒進め、時間切れを確実に再現する。
    write_command(home / "my env/bin/date", 'if [ -s "$HOME/args" ]; then echo 1; else echo 0; fi')
    body = "echo '[R] DONE'\n" if done else ""
    # 停止に失敗しても孫を残さず、自分で終了する。
    result = run_adm(home, body + "exec /bin/sleep 4", SCRIPT="snap_rollout_batch.py",
                     ADM_LIMIT_S="900" if done else "0")
    assert result.returncode == expected
    assert "stop own pid" in result.stdout
    assert ("停止して成功扱い" in result.stdout) == done


def test_log_failure_prevents_launch(home):
    (home / LOG).mkdir()
    assert run_adm(home, "echo '[R] DONE'").returncode == 1
    assert not (home / PID).exists() and not (home / "args").exists()
