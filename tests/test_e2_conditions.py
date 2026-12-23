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
    assert len(all_rows) == len({row[0] for row in all_rows}) == 64
    assert all(len(row) == 11 for row in all_rows)
    assert [int(row[2]) for row in all_rows] == list(range(5701, 5765))
    assert list_rows("top") == all_rows[:8]
    assert list_rows("topwrist") == all_rows[8:16]
    assert list_rows("base") == all_rows[16:24]
    assert list_rows("cut") == all_rows[24:32]
    assert list_rows("hood") == all_rows[32:40]
    assert list_rows("hood_more") == all_rows[40:44]
    assert list_rows("hood_latch") == all_rows[44:52]
    assert list_rows("hood_mix") == all_rows[52:]
    assert list_rows("cut", "top") == all_rows[24:32] + all_rows[:8]
    assert command("list", "--groups", "other").returncode == 2


# 既存の 40 条件を、種ごとの名前とポートまで固定する。
# 各配置の値はカメラ、評価時と学習時に黒くするカメラ、撮影位置の引数、部品の順。
FRONT = "--front_eye 0.30 0.0 0.92 --front_look 0.30 0.0 0.12 --front_focal 48"
TOP = ("top", ("wrist",), ("wrist",), FRONT, "")
TOPWRIST = ("top", (), (), FRONT, "")
BASE = ("base", (), (), "", "")
CUT_FRONT = ("base", ("front",), (), "", "")
CUT_WRIST = ("base", ("wrist",), (), "", "")
HOOD = ("top", (), (), FRONT, "assets/hood/snap_plug_hood.usda")
ACT = ("act", "--ensemble 0.01")
SMOLVLA = ("smolvla", "--n_action_steps 10")
BLANK_TSV = {(): "-", ("front",): "front", ("wrist",): "wrist"}


@pytest.mark.parametrize("layout, server, dataset, data, ckpt, s301, s302", [
    (TOP, ACT, "e2_top_force", "data/e2_top_force",
     "train_runpod/act_force_e2_top/checkpoints/020000/pretrained_model",
     ("e2_top_act_force_s301", 5701), ("e2_top_act_force_s302", 5703)),
    (TOP, ACT, "e2_top_noforce", "data/e2_top_noforce",
     "train_runpod/act_noforce_e2_top/checkpoints/020000/pretrained_model",
     ("e2_top_act_noforce_s301", 5702), ("e2_top_act_noforce_s302", 5704)),
    (TOP, SMOLVLA, "e2_top_force", "data/e2_top_force",
     "train_runpod/smolvla_force_e2_top/checkpoints/020000/pretrained_model",
     ("e2_top_smolvla_force_s301", 5705), ("e2_top_smolvla_force_s302", 5707)),
    (TOP, SMOLVLA, "e2_top_noforce", "data/e2_top_noforce",
     "train_runpod/smolvla_noforce_e2_top/checkpoints/020000/pretrained_model",
     ("e2_top_smolvla_noforce_s301", 5706), ("e2_top_smolvla_noforce_s302", 5708)),
    (TOPWRIST, ACT, "e2_topwrist_force", "data/e2_topwrist_force",
     "train_runpod/act_force_e2_topwrist/checkpoints/020000/pretrained_model",
     ("e2_topwrist_act_force_s301", 5709), ("e2_topwrist_act_force_s302", 5711)),
    (TOPWRIST, ACT, "e2_topwrist_noforce", "data/e2_topwrist_noforce",
     "train_runpod/act_noforce_e2_topwrist/checkpoints/020000/pretrained_model",
     ("e2_topwrist_act_noforce_s301", 5710), ("e2_topwrist_act_noforce_s302", 5712)),
    (TOPWRIST, SMOLVLA, "e2_topwrist_force", "data/e2_topwrist_force",
     "train_runpod/smolvla_force_e2_topwrist/checkpoints/020000/pretrained_model",
     ("e2_topwrist_smolvla_force_s301", 5713), ("e2_topwrist_smolvla_force_s302", 5715)),
    (TOPWRIST, SMOLVLA, "e2_topwrist_noforce", "data/e2_topwrist_noforce",
     "train_runpod/smolvla_noforce_e2_topwrist/checkpoints/020000/pretrained_model",
     ("e2_topwrist_smolvla_noforce_s301", 5714), ("e2_topwrist_smolvla_noforce_s302", 5716)),
    (BASE, ACT, "ur3e_snap1_force", "@PROTO@/data/ur3e_snap1_force",
     "@PROTO@/train_runpod/act_force_snap1/checkpoints/last/pretrained_model",
     ("e2_base_act_force_s301", 5717), ("e2_base_act_force_s302", 5719)),
    (BASE, ACT, "ur3e_snap1_noforce", "@PROTO@/data/ur3e_snap1_noforce",
     "@PROTO@/train_runpod/act_noforce_snap1/checkpoints/last/pretrained_model",
     ("e2_base_act_noforce_s301", 5718), ("e2_base_act_noforce_s302", 5720)),
    (BASE, SMOLVLA, "ur3e_snap1_force", "@PROTO@/data/ur3e_snap1_force",
     "@PROTO@/train_runpod/smolvla_force_snap1/checkpoints/last/pretrained_model",
     ("e2_base_smolvla_force_s301", 5721), ("e2_base_smolvla_force_s302", 5723)),
    (BASE, SMOLVLA, "ur3e_snap1_noforce", "@PROTO@/data/ur3e_snap1_noforce",
     "@PROTO@/train_runpod/smolvla_noforce_snap1/checkpoints/last/pretrained_model",
     ("e2_base_smolvla_noforce_s301", 5722), ("e2_base_smolvla_noforce_s302", 5724)),
    (CUT_FRONT, SMOLVLA, "ur3e_snap1_force", "@PROTO@/data/ur3e_snap1_force",
     "@PROTO@/train_runpod/smolvla_force_snap1/checkpoints/last/pretrained_model",
     ("e2_cut_front_smolvla_force_s301", 5725), ("e2_cut_front_smolvla_force_s302", 5729)),
    (CUT_WRIST, SMOLVLA, "ur3e_snap1_force", "@PROTO@/data/ur3e_snap1_force",
     "@PROTO@/train_runpod/smolvla_force_snap1/checkpoints/last/pretrained_model",
     ("e2_cut_wrist_smolvla_force_s301", 5726), ("e2_cut_wrist_smolvla_force_s302", 5730)),
    (CUT_FRONT, SMOLVLA, "ur3e_snap1_noforce", "@PROTO@/data/ur3e_snap1_noforce",
     "@PROTO@/train_runpod/smolvla_noforce_snap1/checkpoints/last/pretrained_model",
     ("e2_cut_front_smolvla_noforce_s301", 5727), ("e2_cut_front_smolvla_noforce_s302", 5731)),
    (CUT_WRIST, SMOLVLA, "ur3e_snap1_noforce", "@PROTO@/data/ur3e_snap1_noforce",
     "@PROTO@/train_runpod/smolvla_noforce_snap1/checkpoints/last/pretrained_model",
     ("e2_cut_wrist_smolvla_noforce_s301", 5728), ("e2_cut_wrist_smolvla_noforce_s302", 5732)),
    (HOOD, ACT, "hood_topwrist_force", "data/hood_topwrist_force",
     "train_runpod/act_force_hood_topwrist/checkpoints/020000/pretrained_model",
     ("e2_hoodwrist_act_force_s301", 5733), ("e2_hoodwrist_act_force_s302", 5735)),
    (HOOD, ACT, "hood_topwrist_noforce", "data/hood_topwrist_noforce",
     "train_runpod/act_noforce_hood_topwrist/checkpoints/020000/pretrained_model",
     ("e2_hoodwrist_act_noforce_s301", 5734), ("e2_hoodwrist_act_noforce_s302", 5736)),
    (HOOD, SMOLVLA, "hood_topwrist_force", "data/hood_topwrist_force",
     "train_runpod/smolvla_force_hood_topwrist/checkpoints/020000/pretrained_model",
     ("e2_hoodwrist_smolvla_force_s301", 5737), ("e2_hoodwrist_smolvla_force_s302", 5739)),
    (HOOD, SMOLVLA, "hood_topwrist_noforce", "data/hood_topwrist_noforce",
     "train_runpod/smolvla_noforce_hood_topwrist/checkpoints/020000/pretrained_model",
     ("e2_hoodwrist_smolvla_noforce_s301", 5738), ("e2_hoodwrist_smolvla_noforce_s302", 5740)),
])
def test_condition_columns(layout, server, dataset, data, ckpt, s301, s302):
    cam, evaluation, train, camera_args, plug = layout
    policy, server_args = server
    for seed, (name, port) in ((301, s301), (302, s302)):
        row = find_condition(name)
        assert type(row.latch_k) is int
        assert row._asdict() == dict(
            name=name, ckpt=ckpt, port=port, episodes=50, seed=seed, cam=cam,
            eval_blank=evaluation, train_blank=train, data=data, server_args=server_args,
            rollout_cam_args=camera_args, dataset_name=dataset, policy=policy, plug_usd=plug, latch_k=0,
        )
        assert row.tsv().split("\t") == [
            name, ckpt, str(port), "50", str(seed), cam, BLANK_TSV[evaluation], BLANK_TSV[train],
            data, server_args, camera_args,
        ]


HOOD_FORCE = (
    "train_runpod/smolvla_force_hood_topwrist/checkpoints/020000/pretrained_model",
    "hood_topwrist_force", "data/hood_topwrist_force",
)
HOOD_NOFORCE = (
    "train_runpod/smolvla_noforce_hood_topwrist/checkpoints/020000/pretrained_model",
    "hood_topwrist_noforce", "data/hood_topwrist_noforce",
)
HOOD_MIX_FORCE = (
    "train_runpod/smolvla_force_hoodmix_topwrist/checkpoints/020000/pretrained_model",
    "hoodmix_topwrist_force", "data/hoodmix_topwrist_force",
)
HOOD_MIX_NOFORCE = (
    "train_runpod/smolvla_noforce_hoodmix_topwrist/checkpoints/020000/pretrained_model",
    "hoodmix_topwrist_noforce", "data/hoodmix_topwrist_noforce",
)


@pytest.mark.parametrize("group, expected", [
    ("hood_more", [
        ("e2_hoodwrist_smolvla_force_s303", 5741, 303, 0, *HOOD_FORCE),
        ("e2_hoodwrist_smolvla_noforce_s303", 5742, 303, 0, *HOOD_NOFORCE),
        ("e2_hoodwrist_smolvla_force_s304", 5743, 304, 0, *HOOD_FORCE),
        ("e2_hoodwrist_smolvla_noforce_s304", 5744, 304, 0, *HOOD_NOFORCE),
    ]),
    ("hood_latch", [
        ("e2_hoodk2000_smolvla_force_s301", 5745, 301, 2000, *HOOD_FORCE),
        ("e2_hoodk6000_smolvla_force_s301", 5746, 301, 6000, *HOOD_FORCE),
        ("e2_hoodk2000_smolvla_noforce_s301", 5747, 301, 2000, *HOOD_NOFORCE),
        ("e2_hoodk6000_smolvla_noforce_s301", 5748, 301, 6000, *HOOD_NOFORCE),
        ("e2_hoodk2000_smolvla_force_s302", 5749, 302, 2000, *HOOD_FORCE),
        ("e2_hoodk6000_smolvla_force_s302", 5750, 302, 6000, *HOOD_FORCE),
        ("e2_hoodk2000_smolvla_noforce_s302", 5751, 302, 2000, *HOOD_NOFORCE),
        ("e2_hoodk6000_smolvla_noforce_s302", 5752, 302, 6000, *HOOD_NOFORCE),
    ]),
    ("hood_mix", [
        ("e2_hoodmixk2000_smolvla_force_s301", 5753, 301, 2000, *HOOD_MIX_FORCE),
        ("e2_hoodmixk4000_smolvla_force_s301", 5754, 301, 4000, *HOOD_MIX_FORCE),
        ("e2_hoodmixk6000_smolvla_force_s301", 5755, 301, 6000, *HOOD_MIX_FORCE),
        ("e2_hoodmixk2000_smolvla_noforce_s301", 5756, 301, 2000, *HOOD_MIX_NOFORCE),
        ("e2_hoodmixk4000_smolvla_noforce_s301", 5757, 301, 4000, *HOOD_MIX_NOFORCE),
        ("e2_hoodmixk6000_smolvla_noforce_s301", 5758, 301, 6000, *HOOD_MIX_NOFORCE),
        ("e2_hoodmixk2000_smolvla_force_s302", 5759, 302, 2000, *HOOD_MIX_FORCE),
        ("e2_hoodmixk4000_smolvla_force_s302", 5760, 302, 4000, *HOOD_MIX_FORCE),
        ("e2_hoodmixk6000_smolvla_force_s302", 5761, 302, 6000, *HOOD_MIX_FORCE),
        ("e2_hoodmixk2000_smolvla_noforce_s302", 5762, 302, 2000, *HOOD_MIX_NOFORCE),
        ("e2_hoodmixk4000_smolvla_noforce_s302", 5763, 302, 4000, *HOOD_MIX_NOFORCE),
        ("e2_hoodmixk6000_smolvla_noforce_s302", 5764, 302, 6000, *HOOD_MIX_NOFORCE),
    ]),
])
def test_hood_smolvla_conditions_and_list(group, expected):
    # 実行順と、一覧には出ない学習データ名・方策・部品も含めて確認する。
    rows = list_rows(group)
    assert len(rows) == len(expected)
    for fields, (name, port, seed, latch_k, ckpt, dataset, data) in zip(rows, expected):
        assert fields == [
            name, ckpt, str(port), "50", str(seed), "top", "-", "-", data, "--n_action_steps 10", FRONT,
        ]
        row = find_condition(name)
        assert type(row.latch_k) is int
        assert row._asdict() == dict(
            name=name, ckpt=ckpt, port=port, episodes=50, seed=seed, cam="top",
            eval_blank=(), train_blank=(), data=data, server_args="--n_action_steps 10",
            rollout_cam_args=FRONT, dataset_name=dataset, policy="smolvla", plug_usd="assets/hood/snap_plug_hood.usda",
            latch_k=latch_k,
        )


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
    ("e2_hoodwrist_smolvla_force_s303", '{"blank_cams":[]}', 0),
    ("e2_hoodwrist_smolvla_force_s303", '{"blank_cams":["wrist"]}', 2),
    ("e2_hoodwrist_smolvla_noforce_s304", None, 2),
    ("e2_hoodk2000_smolvla_force_s301", '{"blank_cams":[]}', 0),
    ("e2_hoodk2000_smolvla_force_s301", '{"blank_cams":["wrist"]}', 2),
    ("e2_hoodk6000_smolvla_noforce_s302", None, 2),
    ("e2_hoodmixk2000_smolvla_force_s301", '{"blank_cams":[]}', 0),
    ("e2_hoodmixk4000_smolvla_force_s301", None, 2),
    ("e2_hoodmixk6000_smolvla_noforce_s302", '{"blank_cams":["wrist"]}', 2),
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
