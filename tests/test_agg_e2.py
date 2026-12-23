"""一時ディレクトリに評価結果を作り、成功率と対応のある比較を確かめる。"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from scripts import agg_e2
from scripts.e2_conditions import find_condition, read_results


# 評価時に爪の強さを明示する配置だけ、模擬記録にも整数で値を残す。
LATCH_K = {
    "hoodk2000": 2000, "hoodk6000": 6000,
    "hoodmixk2000": 2000, "hoodmixk4000": 4000, "hoodmixk6000": 6000,
}


def write_run(root, group, policy, force, seed, count, successes, latched_only=(), *,
              done=True, numbers=None, directory_name=None, saved_seed=None):
    name = f"e2_{group}_{policy}_{force}_s{seed}"
    row = find_condition(name)
    run = root / (directory_name or name)
    run.mkdir()
    condition = {"name": name, "seed": seed if saved_seed is None else saved_seed, "episodes": count,
                 "ckpt_step": "020000", "ckpt_policy_type": policy, "ckpt_dataset_name": row.dataset_name,
                 "train_blank": row.train_blank, "eval_blank": row.eval_blank, "train_blank_verified": True}
    if group == "hoodwrist" or group in LATCH_K:
        condition["plug_usd"] = "assets/hood/snap_plug_hood.usda"
    if group in LATCH_K:
        condition["latch_k"] = LATCH_K[group]
    (run / "condition.json").write_text(json.dumps(condition))
    if done:
        record = {"name": name, "episodes": count, "server_state_dim": 10 if force == "force" else 4}
        (run / "done.json").write_text(json.dumps(record))
    for number in range(count) if numbers is None else numbers:
        directory = run / f"ep_{number:04d}"
        directory.mkdir()
        info = {"ep": number, "success": number in successes, "latched": number in successes or number in latched_only}
        (directory / "info.json").write_text(json.dumps(info))
    return run.name


@pytest.mark.parametrize("group, replacement", [
    ("hoodwrist", {}),
    ("hoodwrist", {"plug_usd": ""}),
    ("hoodwrist", {"plug_usd": "assets/snap_plug.usda"}),
    ("hoodwrist", {"plug_usd": "/repo/assets/hood/snap_plug_hood.usda"}),
    ("topwrist", {"plug_usd": "assets/hood/snap_plug_hood.usda"}),
    ("topwrist", {"plug_usd": ""}),
    ("topwrist", {"plug_usd": None}),
])
def test_read_results_checks_plug_usd(group, replacement):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = root / write_run(root, group, "act", "force", 301, 1, [0])
        # 正しい記録を読めることを確認してから、部品の項目だけを変える。
        condition, episodes = read_results(run)
        assert episodes == {0: (True, True)}
        condition.pop("plug_usd", None)
        condition.update(replacement)
        (run / "condition.json").write_text(json.dumps(condition))
        with pytest.raises(ValueError, match="plug_usd"):
            read_results(run)


@pytest.mark.parametrize("group, replacement", [
    ("hoodk2000", {}),
    ("hoodk2000", {"latch_k": 6000}),
    ("hoodk2000", {"latch_k": 2000.0}),
    ("hoodk2000", {"latch_k": "2000"}),
    ("hoodk6000", {"latch_k": True}),
    ("hoodk6000", {"latch_k": None}),
    ("hoodk6000", {"latch_k": 0}),
    ("hoodmixk2000", {"latch_k": 4000}),
    ("hoodmixk4000", {}),
    ("hoodmixk4000", {"latch_k": 0}),
    ("hoodmixk4000", {"latch_k": 4000.0}),
    ("hoodmixk6000", {"latch_k": "6000"}),
    ("hoodwrist", {"latch_k": 0}),
    ("hoodwrist", {"latch_k": 4000}),
    ("topwrist", {"latch_k": None}),
    ("base", {"latch_k": False}),
])
def test_read_results_checks_latch_k(group, replacement):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = root / write_run(root, group, "smolvla", "force", 301, 1, [0])
        condition, episodes = read_results(run)
        assert episodes == {0: (True, True)}
        # 爪の強さだけを書き換え、完了前と完了後に同じ照合が掛かることを確かめる。
        condition.pop("latch_k", None)
        condition.update(replacement)
        (run / "condition.json").write_text(json.dumps(condition))
        for require_done in (False, True):
            with pytest.raises(ValueError, match="latch_k"):
                read_results(run, require_done=require_done)


@pytest.mark.parametrize("group, seed", [
    ("hoodwrist", 303), ("hoodwrist", 304), ("hoodk2000", 301), ("hoodk6000", 302),
    ("hoodmixk2000", 301), ("hoodmixk4000", 302), ("hoodmixk6000", 301),
])
@pytest.mark.parametrize("field, value", [
    ("plug_usd", None),
    ("plug_usd", "assets/snap_plug.usda"),
    ("ckpt_dataset_name", "e2_topwrist_force"),
])
def test_hood_smolvla_read_results(group, seed, field, value):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = root / write_run(root, group, "smolvla", "force", seed, 1, [0])
        condition, episodes = read_results(run)
        assert episodes == {0: (True, True)}
        # カメラが同じでも、胴なしの部品や学習データの記録は受け付けない。
        if value is None:
            del condition[field]
        else:
            condition[field] = value
        (run / "condition.json").write_text(json.dumps(condition))
        with pytest.raises(ValueError, match=field):
            read_results(run)


def test_hood_smolvla_summary_and_pairs_by_latch_strength():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 異なる種で同じ回番号を使い、種をまたいで対にしたり上書きしたりしないことを確かめる。
        write_run(root, "hoodwrist", "smolvla", "force", 301, 50, [0, 1])
        write_run(root, "hoodwrist", "smolvla", "noforce", 301, 50, [0])
        write_run(root, "hoodwrist", "smolvla", "force", 302, 50, [])
        write_run(root, "hoodwrist", "smolvla", "noforce", 302, 50, [1])
        results = agg_e2.load_results(root)
        assert list(agg_e2.summary_rows(results)) == [
            ("hoodwrist", "smolvla", "force", 100, 2, 0.02, 2, "301+302"),
            ("hoodwrist", "smolvla", "noforce", 100, 2, 0.02, 2, "301+302"),
        ]
        assert list(agg_e2.pair_rows(results)) == [("hoodwrist", "smolvla", 100, 1, 1, 1.0)]

        write_run(root, "hoodwrist", "smolvla", "force", 303, 50, [0, 1, 2])
        write_run(root, "hoodwrist", "smolvla", "noforce", 303, 50, [0])
        write_run(root, "hoodwrist", "smolvla", "force", 304, 50, [0, 2, 3])
        write_run(root, "hoodwrist", "smolvla", "noforce", 304, 50, [2])
        # 重みと種が同じでも、爪の強さごとに成功率と対を別々に数える。
        write_run(root, "hoodk2000", "smolvla", "force", 301, 50, [0, 1])
        write_run(root, "hoodk2000", "smolvla", "noforce", 301, 50, [0])
        write_run(root, "hoodk2000", "smolvla", "force", 302, 50, [0])
        write_run(root, "hoodk2000", "smolvla", "noforce", 302, 50, [])
        write_run(root, "hoodk6000", "smolvla", "force", 301, 50, [])
        write_run(root, "hoodk6000", "smolvla", "noforce", 301, 50, [1, 2])
        write_run(root, "hoodk6000", "smolvla", "force", 302, 50, [0])
        write_run(root, "hoodk6000", "smolvla", "noforce", 302, 50, [0, 1])
        # 部品と評価時の強さが同じでも、学習データが違う 3 配置は従来の結果と分ける。
        write_run(root, "hoodmixk2000", "smolvla", "force", 301, 50, [0, 1, 2])
        write_run(root, "hoodmixk2000", "smolvla", "noforce", 301, 50, [0])
        write_run(root, "hoodmixk2000", "smolvla", "force", 302, 50, [0, 1])
        write_run(root, "hoodmixk2000", "smolvla", "noforce", 302, 50, [])
        write_run(root, "hoodmixk4000", "smolvla", "force", 301, 50, [2])
        write_run(root, "hoodmixk4000", "smolvla", "noforce", 301, 50, [2, 3])
        write_run(root, "hoodmixk4000", "smolvla", "force", 302, 50, [3])
        write_run(root, "hoodmixk4000", "smolvla", "noforce", 302, 50, [])
        write_run(root, "hoodmixk6000", "smolvla", "force", 301, 50, [])
        write_run(root, "hoodmixk6000", "smolvla", "noforce", 301, 50, [0])
        write_run(root, "hoodmixk6000", "smolvla", "force", 302, 50, [])
        write_run(root, "hoodmixk6000", "smolvla", "noforce", 302, 50, [1])
        results = agg_e2.load_results(root)
        assert list(agg_e2.summary_rows(results)) == [
            ("hoodk2000", "smolvla", "force", 100, 3, 0.03, 3, "301+302"),
            ("hoodk2000", "smolvla", "noforce", 100, 1, 0.01, 1, "301+302"),
            ("hoodk6000", "smolvla", "force", 100, 1, 0.01, 1, "301+302"),
            ("hoodk6000", "smolvla", "noforce", 100, 4, 0.04, 4, "301+302"),
            ("hoodmixk2000", "smolvla", "force", 100, 5, 0.05, 5, "301+302"),
            ("hoodmixk2000", "smolvla", "noforce", 100, 1, 0.01, 1, "301+302"),
            ("hoodmixk4000", "smolvla", "force", 100, 2, 0.02, 2, "301+302"),
            ("hoodmixk4000", "smolvla", "noforce", 100, 2, 0.02, 2, "301+302"),
            ("hoodmixk6000", "smolvla", "force", 100, 0, 0.0, 0, "301+302"),
            ("hoodmixk6000", "smolvla", "noforce", 100, 2, 0.02, 2, "301+302"),
            ("hoodwrist", "smolvla", "force", 200, 8, 0.04, 8, "301+302+303+304"),
            ("hoodwrist", "smolvla", "noforce", 200, 4, 0.02, 4, "301+302+303+304"),
        ]
        assert list(agg_e2.pair_rows(results)) == [
            ("hoodk2000", "smolvla", 100, 2, 0, 0.5),
            ("hoodk6000", "smolvla", 100, 0, 3, 0.25),
            ("hoodmixk2000", "smolvla", 100, 4, 0, 0.125),
            ("hoodmixk4000", "smolvla", 100, 1, 1, 1.0),
            ("hoodmixk6000", "smolvla", 100, 0, 2, 0.5),
            ("hoodwrist", "smolvla", 200, 5, 1, 0.21875),
        ]


def test_hood_summary_and_pairs_are_separate_from_topwrist(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out, pairs = root / "summary.csv", root / "pairs.csv"
        # カメラ、方策、種、回番号が同じでも、部品の違う結果を混ぜない。
        write_run(root, "hoodwrist", "act", "force", 301, 2, [0, 1])
        write_run(root, "hoodwrist", "act", "noforce", 301, 2, [])
        write_run(root, "hoodwrist", "act", "force", 302, 2, [1])
        write_run(root, "hoodwrist", "act", "noforce", 302, 2, [1])
        write_run(root, "topwrist", "act", "force", 301, 2, [])
        write_run(root, "topwrist", "act", "noforce", 301, 2, [0, 1])
        assert agg_e2.main([tmp, "--out", str(out), "--pair_out", str(pairs)]) == 0
        assert capsys.readouterr().err == ""
        assert out.read_text().splitlines()[1:] == [
            "hoodwrist,act,force,4,3,0.75,3,301+302",
            "hoodwrist,act,noforce,4,1,0.25,1,301+302",
            "topwrist,act,force,2,0,0.0,0,301",
            "topwrist,act,noforce,2,2,1.0,2,301",
        ]
        assert pairs.read_text().splitlines()[1:] == [
            "hoodwrist,act,4,2,0,0.5",
            "topwrist,act,2,0,2,0.5",
        ]


def test_summary_and_paired_episodes(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out, pairs = root / "summary.csv", root / "pairs.csv"
        # 各出力先は全回そろっている。両方にある回は種 301 で 6 回、種 302 で 2 回。
        write_run(root, "top", "act", "force", 301, 8, [0, 1, 2, 3, 5], [4, 6])
        write_run(root, "top", "act", "noforce", 301, 6, [4, 5], [0])
        write_run(root, "top", "act", "force", 302, 2, [0, 1])
        write_run(root, "top", "act", "noforce", 302, 4, [1, 2])
        assert agg_e2.main([str(root), "--out", str(out), "--pair_out", str(pairs)]) == 0
        result = capsys.readouterr()
        assert result.err == ""
        assert pairs.read_text() == result.out
        assert out.read_text().splitlines() == [
            "group,policy,force,episodes,success,success_rate,latched,seeds",
            "top,act,force,10,7,0.7,9,301+302",
            "top,act,noforce,10,4,0.4,5,301+302",
        ]
        # 不一致 6 回のうち少ない側は 1 回。両側確率は 2 × (1 + 6) / 64。
        assert result.out.splitlines() == [
            "group,policy,pairs,force_only,noforce_only,p_exact",
            "top,act,8,5,1,0.21875",
        ]


def test_skip_unfinished_and_separate_cameras(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "summary.csv"
        write_run(root, "cut_front", "smolvla", "force", 301, 1, [0])
        write_run(root, "cut_wrist", "smolvla", "noforce", 301, 1, [])
        failed = write_run(root, "cut_front", "smolvla", "noforce", 301, 1, [], done=False)
        (root / failed / "rollout.log").write_text("[R] DONE\n")
        missing = write_run(root, "cut_wrist", "smolvla", "force", 301, 1, [0], done=False)
        interrupted = root / "e2_base_act_force_s302"
        interrupted.mkdir()
        assert agg_e2.main([str(root), "--out", str(out)]) == 0
        result = capsys.readouterr()
        assert failed in result.err and missing in result.err and interrupted.name in result.err
        rows = list(csv.DictReader(out.read_text().splitlines()))
        assert [(r["group"], r["force"], r["seeds"]) for r in rows] == [
            ("cut_front", "force", "301"), ("cut_wrist", "noforce", "301"),
        ]
        assert result.out.splitlines()[1:] == ["cut_front,smolvla,0,0,0,", "cut_wrist,smolvla,0,0,0,"]


def test_no_pairs_and_identical_outcomes(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 同じ番号でも種の異なる回は対にしない。対があり全て一致した場合は p = 1。
        write_run(root, "base", "act", "force", 301, 1, [0])
        write_run(root, "base", "act", "noforce", 302, 1, [])
        write_run(root, "base", "smolvla", "force", 301, 2, [0])
        write_run(root, "base", "smolvla", "noforce", 301, 2, [0])
        assert agg_e2.main([tmp, "--out", str(root / "summary.csv")]) == 0
        assert capsys.readouterr().out.splitlines()[1:] == ["base,act,0,0,0,", "base,smolvla,2,0,0,1.0"]


def test_skip_name_mismatch_and_incorrect_numbers(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out = root / "summary.csv"
        write_run(root, "base", "act", "force", 301, 2, [0])
        copy = write_run(root, "base", "act", "force", 301, 2, [0], directory_name="e2_base_act_force_s302")
        missing = write_run(root, "top", "act", "force", 301, 2, [], numbers=[0])
        gap = write_run(root, "top", "act", "force", 302, 2, [], numbers=[0, 2])
        extra = write_run(root, "top", "act", "noforce", 302, 2, [], numbers=[0, 1, 2])
        assert agg_e2.main([tmp, "--out", str(out)]) == 0
        errors = capsys.readouterr().err.splitlines()
        assert any(copy in line and "name" in line for line in errors)
        for name in (missing, gap, extra):
            assert any(name in line and "番号" in line for line in errors)
        assert out.read_text().splitlines()[1:] == ["base,act,force,2,1,0.5,1,301"]


@pytest.mark.parametrize("name", ["e2_short", "e2_base_act_unknown_s301", "copy"])
def test_bad_directory_name_excludes_only_that_run(capsys, name):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_run(root, "base", "act", "force", 301, 1, [0])
        write_run(root, "base", "act", "force", 302, 1, [], directory_name=name)
        for filename in ("condition.json", "done.json"):
            path = root / name / filename
            path.write_text(json.dumps({**json.loads(path.read_text()), "name": name}))
        # 記録がまだない出力先でも、名前の検査で Python の例外文を出さない。
        (root / "e2_incomplete").mkdir()
        out = root / "summary.csv"
        assert agg_e2.main([tmp, "--out", str(out)]) == 0
        errors = capsys.readouterr().err.splitlines()
        for invalid in (name, "e2_incomplete"):
            assert any(invalid in line and "条件名の形式が不正" in line for line in errors)
        assert out.read_text().splitlines()[1:] == ["base,act,force,1,1,1.0,1,301"]


@pytest.mark.parametrize("content", [
    "", "{", "[]", "{}", '{"name":"other","episodes":2}',
    '{"name":"e2_base_act_force_s302","episodes":1}',
    '{"name":"e2_base_act_force_s302","episodes":2.0}',
])
def test_invalid_done_excludes_only_that_run(capsys, content):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_run(root, "base", "act", "force", 301, 2, [0])
        failed = write_run(root, "base", "act", "force", 302, 2, [1])
        (root / failed / "done.json").write_text(content)
        results = agg_e2.load_results(root)
        assert set(results["base", "act", "force"]) == {(301, 0), (301, 1)}
        error = capsys.readouterr().err
        assert failed in error and "done.json" in error


@pytest.mark.parametrize("ep", [0, True, "1", 1.0, None])
def test_mismatched_episode_excludes_whole_run(capsys, ep):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        failed = write_run(root, "base", "act", "force", 301, 2, [0])
        path = root / failed / "ep_0001/info.json"
        path.write_text(json.dumps({"ep": ep, "success": False, "latched": False}))
        assert not agg_e2.load_results(root)
        error = capsys.readouterr().err
        assert failed in error and "ep_0001/info.json" in error and "ep" in error


def test_duplicate_seed_stops_before_writing(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        out, pairs = root / "summary.csv", root / "pairs.csv"
        # ファイル名は違っても記録された種が同じなら、二重に数えない。
        first = write_run(root, "top", "act", "force", 301, 1, [], saved_seed=302)
        second = write_run(root, "top", "act", "force", 302, 1, [0])
        assert agg_e2.main([tmp, "--out", str(out), "--pair_out", str(pairs)]) == 3
        result = capsys.readouterr()
        assert first in result.err and second in result.err and "重複" in result.err
        assert not out.exists() and not pairs.exists() and not result.out


def test_hood_mix_and_hood_latch_use_separate_checkpoints(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        # 爪の強さ・種・力覚が同じでも、別の重みなら学習段階と学習元が両方違ってよい。
        write_run(root, "hoodk2000", "smolvla", "force", 301, 1, [])
        mixed = write_run(root, "hoodmixk2000", "smolvla", "force", 301, 1, [0])
        path = root / mixed / "condition.json"
        condition = json.loads(path.read_text())
        condition.update(ckpt_step="030000", ckpt_dataset_name="hoodmix_topwrist_force")
        path.write_text(json.dumps(condition))
        assert list(agg_e2.summary_rows(agg_e2.load_results(root))) == [
            ("hoodk2000", "smolvla", "force", 1, 0, 0.0, 0, "301"),
            ("hoodmixk2000", "smolvla", "force", 1, 1, 1.0, 1, "301"),
        ]
        assert not capsys.readouterr().err

        # 混ぜた条件に従来の学習元を記録した場合は、その条件だけを除く。
        condition["ckpt_dataset_name"] = "hood_topwrist_force"
        path.write_text(json.dumps(condition))
        assert list(agg_e2.load_results(root)) == [("hoodk2000", "smolvla", "force")]
        error = capsys.readouterr().err
        assert mixed in error and "ckpt_dataset_name" in error


@pytest.mark.parametrize("group, other, seed", [
    ("base", "base", 302), ("base", "cut_front", 302), ("base", "cut_wrist", 302),
    ("cut_front", "cut_wrist", 302), ("hoodwrist", "hoodwrist", 303), ("hoodwrist", "hoodwrist", 304),
    ("hoodk2000", "hoodwrist", 303), ("hoodk6000", "hoodwrist", 302), ("hoodk2000", "hoodk6000", 301),
    ("hoodmixk2000", "hoodmixk4000", 301), ("hoodmixk2000", "hoodmixk6000", 302),
    ("hoodmixk4000", "hoodmixk6000", 301),
])
def test_checkpoint_conflict_stops_before_writing(capsys, group, other, seed):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        first = write_run(root, group, "smolvla", "force", 301, 1, [])
        second = write_run(root, other, "smolvla", "force", seed, 1, [0])
        path = root / second / "condition.json"
        condition = json.loads(path.read_text())
        condition["ckpt_step"] = "030000"
        path.write_text(json.dumps(condition))
        out, pairs = root / "summary.csv", root / "pairs.csv"
        out.write_text("original")
        assert agg_e2.main([tmp, "--out", str(out), "--pair_out", str(pairs)]) == 3
        result = capsys.readouterr()
        assert first in result.err and second in result.err and "ckpt_step" in result.err
        assert out.read_text() == "original" and not pairs.exists() and not result.out


@pytest.mark.parametrize("field", ["ckpt_step", "ckpt_dataset_name", "ckpt_policy_type"])
def test_check_checkpoint_compares_all_fields(field):
    # 条件表との照合を通った後も、重みの比較には 3 項目すべてを使う。
    first = {"name": "first", "ckpt_step": "020000", "ckpt_dataset_name": "data", "ckpt_policy_type": "act"}
    with pytest.raises(agg_e2.ConflictingResults, match=field):
        agg_e2.check_checkpoint(first, {**first, "name": "second", field: "different"})


@pytest.mark.parametrize("field, value", [
    ("success", 1), ("latched", "false"), ("seed", True), ("seed", "302"), ("episodes", 1.0),
    ("server_state_dim", True), ("server_state_dim", 4), ("server_state_dim", 10.0),
    ("ckpt_step", 20000), ("ckpt_step", "last"), ("ckpt_policy_type", []), ("ckpt_dataset_name", None),
    ("ckpt_policy_type", "smolvla"), ("ckpt_dataset_name", "e2_top_noforce"),
    ("train_blank", []), ("eval_blank", ["front"]), ("train_blank_verified", False), ("train_blank_verified", 1),
])
@pytest.mark.parametrize("missing", [True, False])
def test_invalid_field_excludes_only_one_run(capsys, field, value, missing):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_run(root, "top", "act", "force", 301, 1, [0])
        failed = write_run(root, "top", "act", "force", 302, 1, [])
        files = {"success": "ep_0000/info.json", "latched": "ep_0000/info.json", "server_state_dim": "done.json"}
        path = root / failed / files.get(field, "condition.json")
        fields = json.loads(path.read_text())
        if missing:
            del fields[field]
        else:
            fields[field] = value
        path.write_text(json.dumps(fields))
        out = root / "summary.csv"
        assert agg_e2.main([tmp, "--out", str(out)]) == 0
        error = capsys.readouterr().err
        assert failed in error and field in error
        assert out.read_text().splitlines()[1:] == ["top,act,force,1,1,1.0,1,301"]


def test_success_requires_latched_for_every_episode(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_run(root, "base", "act", "noforce", 301, 1, [], [0])
        failed = write_run(root, "base", "act", "noforce", 302, 2, [0, 1])
        (root / failed / "ep_0001/info.json").write_text('{"ep":1,"success":true,"latched":false}')
        results = agg_e2.load_results(root)
        assert results["base", "act", "noforce"] == {(301, 0): (False, True)}
        error = capsys.readouterr().err
        assert failed in error and "ep_0001" in error and "latched" in error


@pytest.mark.parametrize("existing", [True, False])
def test_same_output_file_is_untouched(existing, capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = write_run(root, "base", "act", "force", 301, 1, [0])
        out = root / "summary.csv"
        alias = root / run / ".." / out.name
        if existing:
            out.write_text("original")
        assert agg_e2.main([tmp, "--out", str(out), "--pair_out", str(alias)]) == 2
        result = capsys.readouterr()
        assert not result.out and "--pair_out" in result.err
        if existing:
            assert out.read_text() == "original"
        else:
            assert not out.exists()


@pytest.mark.parametrize("force_only, noforce_only, expected", [
    (0, 0, 1.0), (2, 2, 1.0), (0, 4, 0.125), (5, 1, 0.21875), (1, 5, 0.21875),
])
def test_exact_probability(force_only, noforce_only, expected):
    assert agg_e2.mcnemar_exact(force_only, noforce_only) == expected


def test_no_conditions(capsys):
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "summary.csv"
        assert agg_e2.main([tmp, "--out", str(out)]) == 2
        assert not out.exists()
    assert capsys.readouterr().err
