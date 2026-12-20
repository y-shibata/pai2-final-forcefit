"""評価と同じファイル構成で、高さの区間とカメラごとの統計を確かめる。"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from scripts import agg_vis


CAMERA = {
    "front_eye": [0.47, -0.17, 0.24], "front_look": [0.30, 0, 0.15], "front_focal": 24,
    "wrist_pos": [0.07, 0, 0.03], "wrist_rot": [0.9763, 0, -0.2164, 0], "wrist_focal": 12,
    "vis_tol_mm": 3, "img_wh": [320, 240],
}


def write_meta(root, numbers, **settings):
    """評価スクリプトと同じキーで、この出力先に記録した回を指定する。"""
    meta = {**CAMERA, "episodes_info": [{"ep": i} for i in numbers], **settings}
    (root / "meta.json").write_text(json.dumps(meta))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_height_bins_at_edges(dtype):
    # 2 mm 下げた状態で、-1、0、1 mm の境界と、その前後の保存可能な値を比べる。
    top = 0.10 + 0.020
    edges = np.array([0.117, 0.118, 0.119], dtype=dtype)
    below = np.nextafter(edges, dtype(-np.inf))
    above = np.nextafter(edges, dtype(np.inf))
    np.testing.assert_array_equal(agg_vis.height_bins(below, top, 2), [-2, -1, 0])
    np.testing.assert_array_equal(agg_vis.height_bins(edges, top, 2), [-1, 0, 1])
    np.testing.assert_array_equal(agg_vis.height_bins(above, top, 2), [-1, 0, 1])


def test_aggregate_multiple_runs_and_skip_old_files(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        a, b = root / "a", root / "b"
        first, second, old = a / "ep_0000", b / "ep_0000", b / "ep_0001"
        for episode in (first, second, old):
            episode.mkdir(parents=True)
        # 評価全体の sock_dz_mm は抽選範囲の上限。実際に下げた量は各回の info.json にある。
        write_meta(a, [0], hole_top_z=0.121, sock_dz_mm=5)
        write_meta(b, [0, 1], hole_top_z=0.120)
        (first / "info.json").write_text(json.dumps({"sock_dz_mm": 2}))
        np.savez(first / "data.npz", peg_z=np.array([0.1188, 0.119, 0.1199, 0.120], dtype=np.float32),
                 vis_front=[0.4, 0.0, 0.25, 0.2], vis_wrist=[0.8, 1.0, 0.5, 0.6])
        (second / "info.json").write_text(json.dumps({"sock_dz_mm": 0}))
        np.savez(second / "data.npz", peg_z=[0.1205], vis_front=[1.0], vis_wrist=[0.5])
        np.savez(old / "data.npz", peg_z=[0.12])

        out = root / "vis.csv"
        agg_vis.main([str(a), str(b), "--out", str(out)])
        assert "可視率の記録がないため飛ばした data.npz は 1 件" in capsys.readouterr().err
        with out.open(newline="") as stream:
            rows = list(csv.DictReader(stream))

    assert len(rows) == 6
    stats = {(int(r["height_mm"]), r["camera"]): tuple(float(r[k]) for k in ("mean", "median", "min", "frames"))
             for r in rows}
    assert stats[-1, "front"] == pytest.approx((0.4, 0.4, 0.4, 1))
    assert stats[-1, "wrist"] == pytest.approx((0.8, 0.8, 0.8, 1))
    assert stats[0, "front"] == pytest.approx((1.25/3, 0.25, 0, 3))
    assert stats[0, "wrist"] == pytest.approx((2/3, 0.5, 0.5, 3))
    assert stats[1, "front"] == pytest.approx((0.2, 0.2, 0.2, 1))
    assert stats[1, "wrist"] == pytest.approx((0.6, 0.6, 0.6, 1))


def test_only_listed_episodes_are_read(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_meta(root, [7])
        # 番号が小さくても一覧になければ対象外。古い回には可視率の記録も残っている。
        for i in (0, 7, 8):
            episode = root / f"ep_{i:04d}"
            episode.mkdir()
            (episode / "info.json").write_text("{}")
            np.savez(episode / "data.npz", peg_z=[0.12], vis_front=[i / 10])
        assert agg_vis.aggregate([root], allow_partial=True) == {(0, "front"): [0.7]}
        assert "episodes_info の対象外として飛ばした data.npz は 2 件" in capsys.readouterr().err


def test_partial_requires_explicit_option():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for i in (0, 1):
            episode = root / f"ep_{i:04d}"
            episode.mkdir()
            (episode / "info.json").write_text("{}")
            np.savez(episode / "data.npz", peg_z=[0.12], vis_front=[float(i)])
        out = root / "vis.csv"
        argv = [str(root), "--out", str(out)]
        with pytest.raises(ValueError, match="--allow-partial"):
            agg_vis.main(argv)
        assert not out.exists()
        agg_vis.main(argv + ["--allow-partial"])
        with out.open(newline="") as stream:
            row, = csv.DictReader(stream)
        assert row["frames"] == "2" and float(row["mean"]) == 0.5


@pytest.mark.parametrize("key", list(CAMERA))
def test_camera_settings_must_match(key):
    with TemporaryDirectory() as tmp:
        first, second = Path(tmp) / "a", Path(tmp) / "b"
        first.mkdir()
        second.mkdir()
        write_meta(first, [])
        old = CAMERA[key]
        changed = [old[0] + 1, *old[1:]] if isinstance(old, list) else old + 1
        write_meta(second, [], **{key: changed})
        with pytest.raises(ValueError, match=key):
            agg_vis.aggregate([first, second])


def test_nonfinite_heights_excluded_once_per_frame(capsys):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        write_meta(root, [0])
        episode = root / "ep_0000"
        episode.mkdir()
        (episode / "info.json").write_text("{}")
        # 最後の値は m では有限だが、mm に直すと無限大になる。
        np.savez(episode / "data.npz", peg_z=[np.nan, 0.12, -np.inf, np.inf, 0.121, np.finfo(float).max],
                 vis_front=[1, 0.1, 1, 1, 0.2, 1], vis_wrist=[1, 0.3, 1, 1, 0.4, 1])
        with np.errstate(invalid="raise", over="raise"):
            assert agg_vis.aggregate([root]) == {
                (0, "front"): [0.1], (1, "front"): [0.2],
                (0, "wrist"): [0.3], (1, "wrist"): [0.4],
            }
        assert "高さが有限でないため除いたフレームは 4 件" in capsys.readouterr().err
