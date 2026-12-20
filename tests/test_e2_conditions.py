"""学習済みの重みを使わず、E2 の条件表とデータの照合を検査する。"""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from scripts.e2_conditions import check_blank, find_condition


SCRIPT = Path(__file__).parents[1] / "scripts" / "e2_conditions.py"


def command(*args):
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *args], capture_output=True, text=True)


def list_rows(*groups):
    args = ["--groups", *groups] if groups else []
    result = command("list", *args)
    assert result.returncode == 0, result.stderr
    # base の行にも末尾の空列があるので、タブは取り除かない。
    return [line.split("\t") for line in result.stdout.splitlines()]


def test_groups_order_and_unique_ports():
    all_rows = list_rows()
    assert len(all_rows) == len({row[0] for row in all_rows}) == 32
    assert [int(row[2]) for row in all_rows] == list(range(5701, 5733))
    for index, group in enumerate(("top", "topwrist", "base", "cut")):
        selected = list_rows(group)
        assert len(selected) == 8
        assert selected == all_rows[8 * index:8 * (index + 1)]
    assert [row[0] for row in all_rows[24:]] == [
        f"e2_cut_{camera}_smolvla_{force}_s{seed}"
        for seed in (301, 302) for force in ("force", "noforce") for camera in ("front", "wrist")
    ]
    assert list_rows("cut", "top") == all_rows[24:] + all_rows[:8]
    assert command("list", "--groups", "other").returncode == 2


@pytest.mark.parametrize("layout, cam, train_blank, eval_blank", [
    ("top", "top", "wrist", "wrist"),
    ("topwrist", "top", "-", "-"),
    ("base", "base", "-", "-"),
    ("cut_front", "base", "-", "front"),
    ("cut_wrist", "base", "-", "wrist"),
])
def test_condition_columns(layout, cam, train_blank, eval_blank):
    rows = [row for row in list_rows() if row[0].startswith(f"e2_{layout}_")]
    policies = ["smolvla"] if layout.startswith("cut_") else ["act", "smolvla"]
    cases = [(policy, seed, force) for policy in policies for seed in (301, 302) for force in ("force", "noforce")]
    assert len(rows) == len(cases)
    for row, (policy, seed, force) in zip(rows, cases):
        model = f"{policy}_{force}"
        name = f"e2_{layout}_{model}_s{seed}"
        if cam == "top":
            ckpt = f"train_runpod/{model}_e2_{layout}/checkpoints/020000/pretrained_model"
            data = f"data/e2_{layout}_{force}"
            camera = "--front_eye 0.30 0.0 0.92 --front_look 0.30 0.0 0.12 --front_focal 48"
        else:
            ckpt = f"@PROTO@/train_runpod/{model}_snap1/checkpoints/last/pretrained_model"
            data = f"@PROTO@/data/ur3e_snap1_{force}"
            camera = ""
        server = "--ensemble 0.01" if policy == "act" else "--n_action_steps 10"
        assert row == [name, ckpt, row[2], "50", str(seed), cam, eval_blank, train_blank, data, server, camera]
        # condition.json に残す値も、実行用の行と同じ指定であることを確認する。
        saved = json.loads(json.dumps(find_condition(name)._asdict()))
        assert saved["ckpt"] == ckpt and saved["seed"] == seed and saved["policy"] == policy
        assert saved["dataset_name"] == (f"e2_{layout}_{force}" if cam == "top" else f"ur3e_snap1_{force}")
        assert saved["train_blank"] == ([] if train_blank == "-" else [train_blank])
        assert saved["eval_blank"] == ([] if eval_blank == "-" else [eval_blank])


@pytest.mark.parametrize("train, evaluation, eval_only", [
    ([], [], False),
    (["wrist"], ["wrist"], False),
    (["wrist", "front"], ["front", "wrist"], False),
    ([], ["front"], True),
    ("-", "wrist", True),
    ("wrist,front", "front,wrist", False),
])
def test_check_blank_accepts(train, evaluation, eval_only):
    check_blank(train, evaluation, eval_only)


@pytest.mark.parametrize("train, evaluation, eval_only", [
    (["front"], ["wrist"], False),
    (["wrist"], [], False),
    ([], ["front"], False),
    ([], [], True),
    (["wrist"], ["wrist"], True),
    (["wrist"], ["front"], True),
    ("-", "-", True),
    ([], ["side"], True),
    (["wrist"], ["wrist", "wrist"], False),
])
def test_check_blank_rejects(train, evaluation, eval_only):
    with pytest.raises(ValueError):
        check_blank(train, evaluation, eval_only)


@pytest.mark.parametrize("name, content, expected", [
    ("e2_top_act_force_s301", '{"blank_cams":["wrist"]}', 0),
    ("e2_topwrist_smolvla_noforce_s302", '{"blank_cams":[]}', 0),
    ("e2_top_act_force_s301", '{"blank_cams":[]}', 2),
    ("e2_topwrist_act_force_s301", '{"blank_cams":["front"]}', 2),
    ("e2_top_act_force_s301", '{"blank_cams":"wrist"}', 2),
    ("e2_topwrist_act_force_s301", '{}', 2),
    ("e2_top_act_force_s301", '{', 2),
    ("e2_top_act_force_s301", None, 2),
    ("e2_base_act_force_s301", '{"blank_cams":[]}', 0),
    ("e2_base_act_force_s301", None, 0),
    ("e2_cut_wrist_smolvla_force_s301", '{"blank_cams":["wrist"]}', 2),
    ("e2_cut_wrist_smolvla_force_s301", None, 0),
    ("unknown", '{"blank_cams":[]}', 2),
])
def test_check_command(name, content, expected):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "blank_cams.json"
        meta = path.parent / "meta"
        meta.mkdir()
        stats = {
            "observation.images.front": {"max": [[[0]], [[1]]]},
            "observation.images.wrist": {"max": [[[0 if name.startswith("e2_top_") else 1]]]},
        }
        (meta / "stats.json").write_text(json.dumps(stats))
        if content is not None:
            path.write_text(content, encoding="utf-8")
        result = command("check", name, "--dataset_blank_json", str(path))
    assert result.returncode == expected
    assert len(result.stderr.splitlines()) == (1 if expected else 0)


def test_check_command_requires_matching_stats():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "blank_cams.json"
        path.write_text('{"blank_cams":[]}')
        meta = path.parent / "meta"
        meta.mkdir()
        for stats in (None, {}, {"observation.images." + cam: {"max": [[0]]} for cam in ("front", "wrist")}):
            if stats is not None:
                (meta / "stats.json").write_text(json.dumps(stats))
            result = command("check", "e2_base_act_force_s301", "--dataset_blank_json", str(path))
            assert result.returncode == 2 and len(result.stderr.splitlines()) == 1
