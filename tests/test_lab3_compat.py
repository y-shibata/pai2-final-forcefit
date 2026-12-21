"""Isaac Lab や torch がない環境でも、座標と成分の順序を検査する。"""

import numpy as np
import pytest

from scripts.lab3_compat import wrench_to_world, wxyz_to_xyzw, xyzw_to_wxyz


@pytest.mark.parametrize("batched", [False, True])
def test_quaternion_order_and_round_trip(batched):
    wxyz = np.array([[1, 0, 0, 0], [4, 1, 2, 3]], dtype=np.float32)
    xyzw = np.array([[0, 0, 0, 1], [1, 2, 3, 4]], dtype=np.float32)
    if not batched:
        wxyz, xyzw = wxyz[1], xyzw[1]
    for src, dst, convert, reverse in (
        (wxyz, xyzw, wxyz_to_xyzw, xyzw_to_wxyz),
        (xyzw, wxyz, xyzw_to_wxyz, wxyz_to_xyzw),
    ):
        result = convert(src)
        assert result.shape == src.shape
        assert result.dtype == src.dtype
        np.testing.assert_array_equal(result, dst)
        np.testing.assert_array_equal(reverse(result), src)


def test_camera_rotation_is_not_normalized():
    assert wxyz_to_xyzw((1, 0, 0, 0)) == (0, 0, 0, 1)
    wrist = (0.9763, 0.0, -0.2164, 0.0)
    assert wxyz_to_xyzw(wrist) == (0.0, -0.2164, 0.0, 0.9763)
    assert xyzw_to_wxyz(wxyz_to_xyzw(wrist)) == wrist


def test_wrench_rotation_and_moment_arm():
    # 関節の +x をリンクの +y に回す。固定点が +x に 0.5 m ずれるので、
    # 4 N の力によって原点まわりのトルクは +z に 2 Nm 増える。
    joint_to_body = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    body_to_world = np.array([np.eye(3), [[1, 0, 0], [0, 0, -1], [0, 1, 0]]])
    result = wrench_to_world(np.array([[4., 0, 0]] * 2), np.array([[0., 1, 3]] * 2),
                             np.array([0.5, 0, 0]), joint_to_body, body_to_world)
    np.testing.assert_allclose(result, [[0, 4, 0, -1, 0, 5], [0, 0, 4, -1, -5, 0]])


def test_wrench_preserves_sign_at_coincident_origins():
    result = wrench_to_world(np.array([[1., 2, -3]]), np.array([[-4., 5, -6]]),
                             np.zeros(3), np.eye(3), np.eye(3)[None])
    np.testing.assert_allclose(result, [[1, 2, -3, -4, 5, -6]])
