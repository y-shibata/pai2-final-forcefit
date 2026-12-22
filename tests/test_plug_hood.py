"""差し込み側の胴を検査する。Isaac Lab が必要な生成スクリプトは構文だけを読む。"""

import ast
import math
from pathlib import Path

import pytest

from scripts.plug_hood import hood_box


def make_box(**changes):
    """一辺 40 mm の胴を基準に、試験したい引数だけを変える。"""
    params = dict(hood_w=0.04, hood_z0=0.015, hood_t=0.006, plug_name="snap_plug_hood.usda",
                  shaft_r=0.004, shaft_l=0.050, bore_d=0.0113)
    params.update(changes)
    return hood_box(**params)


@pytest.mark.parametrize("plug_name", ["snap_plug.usda", "custom.usda"])
def test_without_hood(plug_name):
    assert hood_box(0.0, 0.015, 0.006, plug_name, 0.004, 0.050, 0.0113) is None
    # 胴を付けないときは、下面の高さと厚さに形状の制約はない。
    assert make_box(hood_w=0, hood_z0=0, hood_t=0, plug_name=plug_name) is None


def test_hood_rejects_default_plug_name():
    with pytest.raises(ValueError, match=r"胴.*--plug_name.*snap_plug_hood\.usda"):
        make_box(plug_name="snap_plug.usda")


def test_hood_accepts_custom_plug_name():
    # 例に挙げた名前以外でも、胴の寸法と位置は変わらない。
    assert make_box(plug_name="custom.usda") == make_box(plug_name="snap_plug_hood.usda")


@pytest.mark.parametrize("bottom, thickness, center_z", [
    (0.015, 0.006, 0.018),
    (0.0133, 0.004, 0.0153),  # 受け側との隙間がちょうど 2 mm
    (0.040, 0.010, 0.045),    # 胴の上面が軸の上端に一致
])
def test_hood_box(bottom, thickness, center_z):
    size, center = make_box(hood_z0=bottom, hood_t=thickness)
    assert size == (0.04, 0.04, thickness)
    assert center == pytest.approx((0.0, 0.0, center_z))


@pytest.mark.parametrize("field", ["hood_w", "hood_z0", "hood_t", "shaft_r", "shaft_l", "bore_d"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_dimensions(field, value):
    with pytest.raises(ValueError, match=field + ".*有限"):
        make_box(**{field: value})


def test_nonfinite_without_hood():
    with pytest.raises(ValueError, match="有限"):
        make_box(hood_w=0, hood_t=math.nan)


@pytest.mark.parametrize("changes, reason", [
    ({"hood_w": -0.01}, "負"),
    ({"hood_w": 0.007}, "直径"),
    ({"hood_w": 0.008}, "直径"),
    ({"hood_t": 0.0}, "厚さ"),
    ({"hood_t": -0.001}, "厚さ"),
    ({"hood_z0": 0.01329}, "穴の深さ"),
    ({"hood_z0": 0.04401}, "軸の長さ"),
    # 検査の基準には呼び出し元から渡した軸と穴の寸法を使う。
    ({"shaft_r": 0.020}, "直径"),
    ({"shaft_l": 0.020}, "軸の長さ"),
    ({"bore_d": 0.014}, "穴の深さ"),
])
def test_invalid_dimensions(changes, reason):
    with pytest.raises(ValueError, match=reason):
        make_box(**changes)


@pytest.mark.parametrize("width", [0, 0.04])
@pytest.mark.parametrize("name", [
    "", ".", "..", "plug.usd", "plug.usda.bak", "/plug.usda", "../plug.usda", "dir/plug.usda",
    r"dir\plug.usda", "C:plug.usda", "plug\0.usda",
])
def test_invalid_plug_name(width, name):
    with pytest.raises(ValueError, match="plug_name"):
        make_box(hood_w=width, plug_name=name)


def test_build_arguments_and_validation_before_launch():
    path = Path(__file__).parents[1] / "scripts" / "build_snap_parts.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    options = {ast.literal_eval(call.args[0]): {kw.arg: kw.value for kw in call.keywords}
               for call in calls if ast.unparse(call.func) == "p.add_argument"}
    for flag, default in (("--hood_w", 0.0), ("--hood_z0", 0.015), ("--hood_t", 0.006),
                          ("--plug_name", "snap_plug.usda")):
        assert ast.literal_eval(options[flag]["default"]) == default
        if flag != "--plug_name":
            assert ast.unparse(options[flag]["type"]) == "float"

    parse = next(call for call in calls if ast.unparse(call.func) == "p.parse_args")
    check = next(call for call in calls if ast.unparse(call.func) == "hood_box")
    launch = next(call for call in calls if ast.unparse(call) == "AppLauncher(args)")
    assert parse.lineno < check.lineno < launch.lineno
    assert [ast.unparse(arg) for arg in check.args] == [
        "args.hood_w", "args.hood_z0", "args.hood_t", "args.plug_name", "SHAFT_R", "SHAFT_L", "BORE_D",
    ]
