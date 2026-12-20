"""カメラの指定と黒画像を検査し、変換・推論スクリプトは実行せずに読む。"""

import ast
from pathlib import Path

import numpy as np
import pytest

from scripts import cam_blank


@pytest.mark.parametrize("names, expected", [
    ([], []),
    (["front"], ["front"]),
    (["wrist"], ["wrist"]),
    (["front", "wrist"], ["front", "wrist"]),
    (["wrist", "front"], ["front", "wrist"]),
])
def test_validate_blank_cams(names, expected):
    assert cam_blank.validate_blank_cams(names) == expected


@pytest.mark.parametrize("names", [
    ["side"], ["front", "Wrist"], ["wrist", "wrist"], ["front", "wrist", "front"],
])
def test_invalid_camera_names(names):
    with pytest.raises(ValueError):
        cam_blank.validate_blank_cams(names)


@pytest.mark.parametrize("shape", [(4, 5, 3), (2, 4, 5, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_blank_image(shape, dtype):
    image = np.full(shape, 42, dtype=dtype)
    original = image.copy()
    result = cam_blank.blank_image(image)
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert np.all(result == 0)
    assert not np.shares_memory(result, image)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("script", ["build_lerobot_dataset.py", "policy_server.py"])
def test_blank_cams_in_scripts(script):
    # 構文を調べ、コメントやヘルプに関数名があるだけでは合格にしない。
    path = Path(__file__).parents[1] / "scripts" / script
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    flag = next(call for call in calls if ast.unparse(call.func) == "p.add_argument"
                and ast.literal_eval(call.args[0]) == "--blank_cams")
    options = {kw.arg: kw.value for kw in flag.keywords}
    assert ast.literal_eval(options["nargs"]) == "*"
    assert ast.literal_eval(options["default"]) == []
    assert ast.unparse(options["choices"]) == "cam_blank.CAMERA_NAMES"
    names = {ast.unparse(call.func) for call in calls}
    assert {"cam_blank.validate_blank_cams", "cam_blank.blank_image"} <= names
