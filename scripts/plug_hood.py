"""差し込み側の胴の寸法を検査し、軸を基準に箱の位置を決める。"""

import math
from pathlib import PureWindowsPath


def hood_box(hood_w, hood_z0, hood_t, plug_name, shaft_r, shaft_l, bore_d):
    """箱の大きさと中心をそれぞれ (x, y, z) の順で返す。単位は m。胴なしなら None を返す。"""
    # どの OS でも / と \ の両方を区切りとみなし、ドライブ名も除く。
    if (not isinstance(plug_name, str) or not plug_name.endswith(".usda")
            or "\0" in plug_name or PureWindowsPath(plug_name).name != plug_name):
        raise ValueError("plug_name にはパスを含めず、.usda で終わるファイル名を指定してください。")

    for name, value in (("hood_w", hood_w), ("hood_z0", hood_z0), ("hood_t", hood_t),
                        ("shaft_r", shaft_r), ("shaft_l", shaft_l), ("bore_d", bore_d)):
        if not math.isfinite(value):
            raise ValueError(f"{name} には有限の数値を指定してください。")

    if hood_w == 0:
        return None
    # 胴なしの部品を上書きしないように、胴を付けるときだけ既定の名前を拒否する。
    if plug_name == "snap_plug.usda":
        raise ValueError("胴を付けるときは snap_plug.usda を使えません。"
                         "--plug_name snap_plug_hood.usda のように別の名前を指定してください。")
    if hood_w < 0:
        raise ValueError("hood_w に負の値は指定できません。胴を付けない場合は 0 を指定してください。")
    if hood_w <= 2 * shaft_r:
        raise ValueError(f"hood_w は軸の直径（{2 * shaft_r:g} m）より大きくしてください。")
    if hood_t <= 0:
        raise ValueError("胴の厚さ hood_t は 0 m より大きくしてください。")
    # 先端が穴の底に届いても、受け側の上面と胴の間に 2 mm 以上の隙間を残す。
    if hood_z0 < bore_d + 0.002:
        raise ValueError(f"hood_z0 は穴の深さに 2 mm を足した高さ（{bore_d + 0.002:g} m）以上にしてください。")
    if hood_z0 + hood_t > shaft_l:
        raise ValueError(f"胴の上面の高さ（hood_z0 + hood_t）が軸の長さ（{shaft_l:g} m）を超えています。")

    return (hood_w, hood_w, hood_t), (0.0, 0.0, hood_z0 + hood_t / 2)
