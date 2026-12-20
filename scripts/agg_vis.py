"""評価結果をまとめ、受け側の上面から測った先端の高さ別に可視率を集計する。

CSV の height_mm は 1 mm 区間の下端 k。区間は k 以上 k + 1 未満で、
例えば -0.2 mm は -1、0 mm は 0 に入る。端は保存時の peg_z と同じ精度で
比較する。集計対象のうち高さが有限のフレームを合わせ、データがある区間とカメラだけを書く。
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


CAMERA_KEYS = ("front_eye", "front_look", "front_focal", "wrist_pos", "wrist_rot",
               "wrist_focal", "vis_tol_mm", "img_wh")


def _height_mm(peg_z, hole_top, sock_dz_mm):
    """save_plot と同じ式で高さを求める。非有限値は集計時に除外する。"""
    with np.errstate(invalid="ignore", over="ignore"):
        return (peg_z.astype(float) - hole_top + sock_dz_mm / 1000) * 1000


def height_bins(peg_z, hole_top, sock_dz_mm):
    """各フレームが入る高さの区間の下端を返す。"""
    height_mm = _height_mm(peg_z, hole_top, sock_dz_mm)
    # 例えば 0.120 m は float32 で保存するとわずかに小さくなる。
    # 最寄りの境界も同じ精度にそろえ、その境界より下なら一つ前の区間に入れる。
    nearest = np.rint(height_mm)
    # 0.10 + 0.020 と 0.120 のような加算の丸め誤差を除いてから保存精度に戻す。
    edge_z = np.round(hole_top - sock_dz_mm / 1000 + nearest / 1000, 15).astype(peg_z.dtype)
    return nearest.astype(int) - (peg_z < edge_z)


def aggregate(roots, allow_partial=False):
    """各回の記録を読み、高さとカメラごとに可視率を集める。"""
    groups = defaultdict(list)
    reference = None
    excluded = skipped = invalid_frames = 0
    for root in roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
        meta = root / "meta.json"
        if meta.exists():
            settings = json.loads(meta.read_text())
            if "episodes_info" not in settings:
                raise ValueError(f"{meta} に回の一覧 episodes_info がありません")
            # 同じ出力先に以前の評価結果が残っていても、今回記録した回だけを読む。
            episodes = {f"ep_{info['ep']:04d}" for info in settings["episodes_info"]}
            if reference is None:
                reference = settings
            else:
                different = [key for key in CAMERA_KEYS if settings.get(key) != reference.get(key)]
                if different:
                    raise ValueError(f"{meta} の {', '.join(different)} が最初の meta.json と異なります")
        elif allow_partial:
            # 全回終了前は一覧がないので、すべての回と既定の上面高さを使う。
            settings, episodes = {}, None
        else:
            raise ValueError(f"{meta} がありません。途中の結果を集計する場合は --allow-partial を指定してください")
        hole_top = settings.get("hole_top_z", 0.120)
        for path in sorted(root.glob("*/data.npz")):
            if episodes is not None and path.parent.name not in episodes:
                excluded += 1
                continue
            with np.load(path, allow_pickle=False) as data:
                cameras = [name for name in ("front", "wrist") if "vis_" + name in data]
                if not cameras:
                    skipped += 1
                    continue
                info = json.loads(path.with_name("info.json").read_text())
                peg_z = data["peg_z"]
                dz_mm = info.get("sock_dz_mm", 0.0)
                # 整数の区間に変換する前に除き、カメラが複数あってもフレームは一度だけ数える。
                valid = np.isfinite(_height_mm(peg_z, hole_top, dz_mm))
                invalid_frames += np.count_nonzero(~valid)
                bins = height_bins(peg_z[valid], hole_top, dz_mm)
                for name in cameras:
                    values = data["vis_" + name]
                    if values.shape != peg_z.shape:
                        raise ValueError(f"{path} の peg_z と vis_{name} のフレーム数が一致しません")
                    for lower, value in zip(bins, values[valid]):
                        groups[lower, name].append(float(value))
    print(f"episodes_info の対象外として飛ばした data.npz は {excluded} 件です", file=sys.stderr)
    print(f"可視率の記録がないため飛ばした data.npz は {skipped} 件です", file=sys.stderr)
    print(f"高さが有限でないため除いたフレームは {invalid_frames} 件です", file=sys.stderr)
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="評価結果のディレクトリ")
    parser.add_argument("--out", required=True, type=Path, help="集計結果の CSV ファイル")
    parser.add_argument("--allow-partial", action="store_true", help="meta.json がない出力先も全回を集計する")
    args = parser.parse_args(argv)
    groups = aggregate(args.roots, allow_partial=args.allow_partial)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["height_mm", "camera", "mean", "median", "min", "frames"])
        for (lower, name), values in sorted(groups.items()):
            writer.writerow([lower, name, np.mean(values), np.median(values), min(values), len(values)])


if __name__ == "__main__":
    main()
