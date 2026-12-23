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


def test_adm_run_syntax_and_launch():
    # 起動時と停止前に同じパスを使い、ログは親が先に空にする。
    script = SCRIPTS / "adm_run.sh"
    subprocess.run(["/bin/bash", "-n", str(script)], check=True)
    source = script.read_text(encoding="utf-8")
    assert "isaaclab.sh" not in source and "bin/activate" not in source
    assert '${ISAACLAB_DIR:-$HOME/isaac_ws/IsaacLab3}' in source
    assert '${ISAAC_ENV:-$ISAACLAB_DIR/.venv}' in source
    assert 'cd "$ISAACLAB_DIR"' in source
    launch = 'setsid nohup "$ISAAC_ENV/bin/python" "$script_path"'
    assert source.index(': > "$log" || exit 1') < source.index(launch)
    assert 'grep -Fq -- "$script_path "' in source
    for name in ("OMNI_KIT_ACCEPT_EULA", "ACCEPT_EULA", "PRIVACY_CONSENT"):
        assert "${" + name + ":-}" in source
        assert not re.search(rf"\b{name}\s*=", source)


@pytest.mark.parametrize("name, port, options", [
    ("e2_top_act_force_s301", "5701", ["--blank_cams", "wrist", "--ensemble", "0.01"]),
    ("e2_base_smolvla_noforce_s302", "5724", ["--n_action_steps", "10"]),
    ("e2_cut_front_smolvla_force_s301", "5725", ["--blank_cams", "front", "--n_action_steps", "10"]),
    ("e2_hoodwrist_smolvla_noforce_s302", "5740", ["--n_action_steps", "10"]),
    ("e2_hoodwrist_smolvla_force_s303", "5741", ["--n_action_steps", "10"]),
    ("e2_hoodwrist_smolvla_noforce_s303", "5742", ["--n_action_steps", "10"]),
    ("e2_hoodwrist_smolvla_force_s304", "5743", ["--n_action_steps", "10"]),
    ("e2_hoodwrist_smolvla_noforce_s304", "5744", ["--n_action_steps", "10"]),
    ("e2_hoodk2000_smolvla_force_s301", "5745", ["--n_action_steps", "10"]),
    ("e2_hoodk6000_smolvla_noforce_s302", "5752", ["--n_action_steps", "10"]),
    ("e2_hoodmixk2000_smolvla_force_s301", "5753", ["--n_action_steps", "10"]),
    ("e2_hoodmixk4000_smolvla_noforce_s301", "5757", ["--n_action_steps", "10"]),
    ("e2_hoodmixk6000_smolvla_noforce_s302", "5764", ["--n_action_steps", "10"]),
])
def test_server_command(name, port, options):
    row = find_condition(name)
    assert eval_e2.build_server_command(row, Path("my model"), "my python") == [
        "my python", "scripts/policy_server.py", "--ckpt", "my model", "--port", port, *options,
    ]


TOP_CAMERA = ["--front_eye", "0.30", "0.0", "0.92", "--front_look", "0.30", "0.0", "0.12", "--front_focal", "48"]
HOOD_PLUG = ["--plug_usd", str(SCRIPTS.parent / "assets/hood/snap_plug_hood.usda")]


@pytest.mark.parametrize("name, port, seed, camera, part_args", [
    ("e2_top_act_force_s301", "5701", "301", TOP_CAMERA, []),
    ("e2_topwrist_act_force_s301", "5709", "301", TOP_CAMERA, []),
    ("e2_base_act_force_s301", "5717", "301", [], []),
    ("e2_cut_wrist_smolvla_force_s301", "5726", "301", [], []),
    ("e2_hoodwrist_act_force_s301", "5733", "301", TOP_CAMERA, HOOD_PLUG),
    ("e2_hoodwrist_smolvla_force_s303", "5741", "303", TOP_CAMERA, HOOD_PLUG),
    ("e2_hoodwrist_smolvla_noforce_s303", "5742", "303", TOP_CAMERA, HOOD_PLUG),
    ("e2_hoodwrist_smolvla_force_s304", "5743", "304", TOP_CAMERA, HOOD_PLUG),
    ("e2_hoodwrist_smolvla_noforce_s304", "5744", "304", TOP_CAMERA, HOOD_PLUG),
    ("e2_hoodk2000_smolvla_force_s301", "5745", "301", TOP_CAMERA, [*HOOD_PLUG, "--latch_k", "2000"]),
    ("e2_hoodk6000_smolvla_noforce_s302", "5752", "302", TOP_CAMERA, [*HOOD_PLUG, "--latch_k", "6000"]),
    ("e2_hoodmixk2000_smolvla_force_s301", "5753", "301", TOP_CAMERA, [*HOOD_PLUG, "--latch_k", "2000"]),
    ("e2_hoodmixk4000_smolvla_noforce_s301", "5757", "301", TOP_CAMERA, [*HOOD_PLUG, "--latch_k", "4000"]),
    ("e2_hoodmixk6000_smolvla_noforce_s302", "5764", "302", TOP_CAMERA, [*HOOD_PLUG, "--latch_k", "6000"]),
])
@pytest.mark.parametrize("record", [False, True])
def test_rollout_command(name, port, seed, camera, part_args, record):
    row = find_condition(name)
    command = eval_e2.build_rollout_command(row, "my output", Path("my proto"), Path("my env"), record)
    assert command == [
        "my env/bin/python", str(SCRIPTS / "snap_rollout_batch.py"),
        "--usd", "my proto/assets/ur3e_2f85.usda", "--out", "my output", "--controller", "remote",
        "--port", port, "--episodes", "50", "--num_envs", "25", "--seed", seed,
        "--force_noise", "0.5", "--sock_dz_mm", "6", "--max_offset_mm", "1", "--shots", "2",
        *camera, *part_args,
    ] + (["--record"] if record else [])


@pytest.mark.parametrize("lab, venv", [(None, None), ("my lab", None), ("my lab", "my env"), (None, "my env")])
def test_main_paths_and_record(monkeypatch, lab, venv):
    # 既定値も上書きも、実行機の設定やファイルを参照せずに確かめる。
    custom = bool(lab or venv)
    env = dict(PROTO="p", LEROBOT_PY="python", RECORD="1") if custom else {}
    if lab:
        env["ISAACLAB_DIR"] = lab
    if venv:
        env["ISAAC_ENV"] = venv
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
    lab_dir = root / (lab or "home/isaac_ws/IsaacLab3")
    isaac_env = root / venv if venv else lab_dir / ".venv"
    assert options["rollout_cwd"] == lab_dir
    assert rollout[:2] == [str(isaac_env / "bin/python"), str(SCRIPTS / "snap_rollout_batch.py")]
    assert eval_e2.main([]) == eval_e2.main([name, name]) == eval_e2.main(["unknown"]) == 2
