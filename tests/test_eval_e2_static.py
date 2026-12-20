"""評価とキューのシェルは実行せず、構文とコマンドの組み立てを検査する。"""

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import eval_e2
from scripts.e2_conditions import find_condition


SCRIPTS = Path(__file__).parents[1] / "scripts"
EVAL = (SCRIPTS / "eval_e2.sh").read_text(encoding="utf-8")
QUEUE = (SCRIPTS / "eval_queue_e2.sh").read_text(encoding="utf-8")


@pytest.mark.parametrize("name, source", [("eval_e2.sh", EVAL), ("eval_queue_e2.sh", QUEUE)])
def test_shell_syntax_and_paths(name, source):
    subprocess.run(["/bin/bash", "-n", str(SCRIPTS / name)], check=True)
    assert source.splitlines() == [
        "#!/bin/bash", 'cd "$(dirname "$0")/.." || exit 2', f'exec python3 -B scripts/{Path(name).stem}.py "$@"',
    ]
    assert not re.search(r"\b(pkill|killall|mapfile|readarray)\b|declare\s+-A", source)
    assert "/Users/" not in source and "/home/" not in source


@pytest.mark.parametrize("name, options", [
    ("e2_top_act_force_s301", ["--blank_cams", "wrist", "--ensemble", "0.01"]),
    ("e2_base_smolvla_noforce_s302", ["--n_action_steps", "10"]),
    ("e2_cut_front_smolvla_force_s301", ["--blank_cams", "front", "--n_action_steps", "10"]),
])
def test_server_command(name, options):
    row = find_condition(name)
    assert eval_e2.build_server_command(row, Path("my model"), "my python") == [
        "my python", "scripts/policy_server.py", "--ckpt", "my model", "--port", str(row.port), *options,
    ]


@pytest.mark.parametrize("layout, record", [("top", True), ("base", False)])
def test_rollout_command(layout, record):
    row = find_condition(f"e2_{layout}_act_force_s301")
    command = eval_e2.build_rollout_command(row, "my output", Path("my proto"), "my lab", "my env", record)
    assert command[:2] == ["/bin/bash", "-c"]
    subprocess.run(["/bin/bash", "-n", "-c", command[2]], check=True)
    assert command[2] == 'cd "$1" && source "$2/bin/activate" && PYTHONUNBUFFERED=1 exec ./isaaclab.sh -p "${@:3}"'
    assert command[3:] == [
        "eval_e2", "my lab", "my env", str(SCRIPTS / "snap_rollout_batch.py"),
        "--usd", "my proto/assets/ur3e_2f85.usda", "--out", "my output", "--controller", "remote",
        "--port", str(row.port), "--episodes", "50", "--num_envs", "25", "--seed", "301",
        "--force_noise", "0.5", "--sock_dz_mm", "6", "--max_offset_mm", "1", "--shots", "2",
        *row.rollout_cam_args.split(),
    ] + (["--record"] if record else [])


@pytest.mark.parametrize("custom", [False, True])
def test_main_paths_and_record(monkeypatch, custom):
    # 既定値も上書きも、実行機の設定やファイルを参照せずに確かめる。
    env = dict(PROTO="p", ISAACLAB_DIR="lab", ISAAC_ENV="env", LEROBOT_PY="python", RECORD="1") if custom else {}
    monkeypatch.setattr(eval_e2, "os", SimpleNamespace(environ=env))
    monkeypatch.setattr(Path, "home", lambda: Path("home"))
    monkeypatch.setattr(eval_e2, "run_condition", lambda row, build, rollout, **kw: (build(kw["ckpt"]), rollout, kw))
    name = "e2_base_act_force_s301"
    server, rollout, options = eval_e2.main([name])
    root = SCRIPTS.parent
    proto = root / ("p" if custom else "home/isaac_ws/ur3e_force_vla")
    assert server[0] == str(root / "python" if custom else proto / ".venv-lerobot/bin/python")
    assert options["ckpt"] == proto / "train_runpod/act_force_snap1/checkpoints/last/pretrained_model"
    assert options["data"] == proto / "data/ur3e_snap1_force"
    assert rollout[rollout.index("--usd") + 1] == str(proto / "assets/ur3e_2f85.usda")
    assert server[3] == str(options["ckpt"])
    assert options["out"] == SCRIPTS.parent / "out/e2" / name
    assert options["record"] == ("--record" in rollout) == custom
    paths = ["lab", "env"] if custom else ["home/isaac_ws/IsaacLab", "home/isaac_ws/env_isaaclab"]
    assert rollout[4:6] == [str(root / path) for path in paths]
    assert eval_e2.main([]) == eval_e2.main([name, name]) == eval_e2.main(["unknown"]) == 2
