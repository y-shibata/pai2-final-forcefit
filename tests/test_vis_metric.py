"""シミュレーターを使わず、既知の座標と距離画像で可視率を確かめる。"""

import numpy as np
import pytest

from scripts import vis_metric


K = np.array([[200, 0, 160], [0, 150, 120], [0, 0, 1]])


def test_socket_top_points():
    center = np.array([10.3, -9.99, 0.117])
    points = vis_metric.socket_top_points(center, 0.0113, 0.0273)
    # 各軸 -13 ～ 13 mm の格子から、中央の -6 ～ 6 mm の正方形を除く。
    assert points.shape == (27**2 - 13**2, 3)
    offset = (points - center) * 1000
    np.testing.assert_allclose(offset[:, 2], 0)
    np.testing.assert_allclose(offset, np.rint(offset), atol=1e-10)
    radius = np.max(np.abs(offset[:, :2]), axis=1)
    assert np.all((radius >= 5.65 + 0.5) & (radius <= 13.65 - 0.5))
    grid = set(map(tuple, np.rint(offset)))
    assert len(grid) == len(points)
    assert grid == set(map(tuple, -np.rint(offset)))


def test_custom_spacing_includes_points_exactly_on_margin():
    points = vis_metric.socket_top_points([0, 0, 0], 0.003, 0.009, spacing=0.002)
    assert points.shape == (5**2 - 1, 3)
    np.testing.assert_allclose(np.unique(points[:, 0]), [-0.004, -0.002, 0, 0.002, 0.004])


def test_compose_camera_pose_without_parent_rotation():
    # 既定の取り付け向きは丸めてある。投影には長さを 1 にそろえた四元数を使う。
    mount = np.array([0.9763, 0, -0.2164, 0])
    pos, quat = vis_metric.compose_camera_pose(
        [[10, -5, 0.2]], [[1, 0, 0, 0]], [0.07, 0, 0.03], mount,
    )
    np.testing.assert_allclose(pos, [[10.07, -5, 0.23]])
    np.testing.assert_allclose(quat, [mount / np.linalg.norm(mount)])


def test_compose_camera_pose_rotates_offset_per_environment():
    # 同じ取り付け位置でも、親が z 軸まわりに ±90 度回ると左右が逆になる。
    c = np.sqrt(0.5)
    parents = np.array([[c, 0, 0, c], [c, 0, 0, -c]], dtype=np.float32)
    pos, quat = vis_metric.compose_camera_pose(
        [[1, 2, 3], [-1, -2, 0]], parents, [0.07, 0.02, 0.03], [1, 0, 0, 0],
    )
    np.testing.assert_allclose(pos, [[0.98, 2.07, 3.03], [-0.98, -2.07, 0.03]])
    np.testing.assert_allclose(quat, parents)


def test_compose_camera_pose_rotation_order():
    # 取り付けの x 回転で前方は -y、親の z 回転で +x になる。逆順なら -y のまま。
    c = np.sqrt(0.5)
    pos, quat = vis_metric.compose_camera_pose(
        [[1, 2, 3]], [[c, 0, 0, c]], [0, 0, 0], [c, c, 0, 0],
    )
    np.testing.assert_allclose(quat, [[0.5, 0.5, 0.5, 0.5]])
    u, v, z = vis_metric.project_points([[2, 2, 3]], pos[0], quat[0], K)
    np.testing.assert_allclose([u[0], v[0], z[0]], [160, 120, 1])


def test_project_from_above():
    # x 軸まわりに 180 度回すと、右が +x、上が +y、前が -z になる。
    points = [[0, 0, 0], [-0.1, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, -0.1, 0]]
    u, v, z = vis_metric.project_points(points, [0, 0, 0.5], [0, 1, 0, 0], K)
    np.testing.assert_allclose(u, [160, 120, 200, 160, 160])
    np.testing.assert_allclose(v, [120, 120, 120, 90, 150])
    np.testing.assert_allclose(z, 0.5)


def test_project_oblique_camera():
    # y 軸まわりに 45 度。x と z の和が同じ点では光軸に沿った距離も同じになる。
    quat = [np.cos(np.pi / 8), 0, np.sin(np.pi / 8), 0]
    eye = np.array([1, 2, 3])
    points = eye + [[0.3, 0, 0.3], [0.4, 0, 0.2], [0.2, -0.1, 0.4]]
    u, v, z = vis_metric.project_points(points, eye, quat, K)
    np.testing.assert_allclose(z, 0.6 / np.sqrt(2))
    np.testing.assert_allclose(u, [160, 160 + 200 / 3, 160 - 200 / 3])
    np.testing.assert_allclose(v, [120, 120, 120 - 25 * np.sqrt(2)])


@pytest.mark.parametrize("columns, expected", [(0, 1.0), (2, 0.5), (4, 0.0)])
def test_occluding_plate(columns, expected):
    depth = np.full((2, 4, 1), 0.5)
    depth[:, :columns] = 0.4
    v, u = np.indices((2, 4))
    fractions = vis_metric.visibility(u.ravel(), v.ravel(), np.full(8, 0.5), depth)
    assert fractions == (expected, 0.0, 1 - expected)
    assert sum(fractions) == pytest.approx(1)


def test_visibility_depth_and_tolerance():
    depth = np.array([[0.4969, 0.497, 0.5, 0.503, 0.5031]])
    coords = np.arange(5), np.zeros(5), np.full(5, 0.5)
    assert vis_metric.visibility(*coords, depth) == (3/5, 0, 2/5)
    assert vis_metric.visibility(*coords, depth, tol=0) == (1/5, 0, 4/5)


@pytest.mark.parametrize("background", [1.0, np.inf, -np.inf, np.nan])
def test_no_surface_in_image(background):
    depth = np.full((2, 3), background)
    v, u = np.indices(depth.shape)
    assert vis_metric.visibility(u.ravel(), v.ravel(), np.full(6, 0.5), depth) == (0, 0, 1)


def test_zero_tolerance_uses_depth_precision():
    # 0.12 は float32 と float64 で表現が異なる。隣の値との差はゼロではない。
    z = np.float32(0.12)
    depth = np.array([[np.nextafter(z, np.float32(0)), z, np.nextafter(z, np.float32(1))]])
    coords = np.arange(3), np.zeros(3), np.full(3, 0.12)
    assert depth.dtype == np.float32
    assert vis_metric.visibility(*coords, depth, tol=0) == (1/3, 0, 2/3)


def test_socket_in_shifted_environment():
    # 環境の原点と上面の高さをずらし、斜めから見た枠の左半分を板で隠す。
    center = np.array([10.3, -9.99, 0.117])
    eye = center + [0.17, -0.17, 0.12]
    points = vis_metric.socket_top_points(center, 0.0113, 0.0273)
    coords = vis_metric.project_points(points, eye, vis_metric.look_at_ros(eye, center), K)
    depth = np.full((240, 320), np.inf)
    # 同じ画素に複数の点が投影されたら最も近い点の距離を記録する。
    u, v, z = coords
    np.minimum.at(depth, (np.floor(v).astype(int), np.floor(u).astype(int)), z)
    assert vis_metric.visibility(*coords, depth, tol=0.004) == (1, 0, 0)
    depth[:, :160] = 0.05
    vis, out, occ = vis_metric.visibility(*coords, depth, tol=0.004)
    assert out == 0
    assert vis == pytest.approx(0.5, abs=0.03)
    assert vis + occ == pytest.approx(1)


def test_pixel_boundaries():
    depth = np.zeros((240, 320))
    depth[120, 160] = depth[239, 319] = depth[0, 0] = 1
    u = [160.6, -0.2, 319.8, 320, 0, 0, 0, 161]
    v = [120.9, 0, 239.8, 0, -0.2, 240, 0, 120]
    labels = vis_metric.classify_points(u, v, np.ones(8), depth)
    np.testing.assert_array_equal(labels, [
        vis_metric.VISIBLE, vis_metric.OUTSIDE, vis_metric.VISIBLE, vis_metric.OUTSIDE,
        vis_metric.OUTSIDE, vis_metric.OUTSIDE, vis_metric.VISIBLE, vis_metric.OCCLUDED,
    ])
    fractions = vis_metric.visibility(u, v, np.ones(8), depth)
    assert fractions == (3/8, 4/8, 1/8)
    assert sum(fractions) == pytest.approx(1)


def test_point_labels_and_overlay():
    depth = np.array([[0.5, 0.4, 0.6, np.inf, np.nan, 0.5, 0.5]])
    u = [0.6, 1, 2, 3, 4, -0.2, 7, 5]
    v = np.full(8, 0.8)
    z = [0.5] * 7 + [-1]
    labels = vis_metric.classify_points(u, v, z, depth)
    np.testing.assert_array_equal(labels, [
        vis_metric.VISIBLE, vis_metric.OCCLUDED, vis_metric.MISSING, vis_metric.MISSING,
        vis_metric.MISSING, vis_metric.OUTSIDE, vis_metric.OUTSIDE, vis_metric.OUTSIDE,
    ])
    assert vis_metric.visibility_fractions(labels) == (1/8, 3/8, 4/8)
    rgb = np.full((1, 7, 3), 42, dtype=np.uint8)
    overlay = vis_metric.overlay_points(rgb, u, v, labels)
    # 画像外の点やカメラの後ろの点で最後の 2 画素や元画像が変わらないことも確認する。
    np.testing.assert_array_equal(overlay[0], [
        [0, 255, 0], [255, 0, 0], [255, 255, 0], [255, 255, 0], [255, 255, 0],
        [42, 42, 42], [42, 42, 42],
    ])
    assert np.all(rgb == 42)


def test_on_and_behind_camera_plane_are_outside():
    points = [[0, 0, 0], [0, 0, -1], [0, 0, 1]]
    coords = vis_metric.project_points(points, [0, 0, 0], [1, 0, 0, 0], np.eye(3))
    assert vis_metric.visibility(*coords, [[1.0]]) == pytest.approx((1/3, 2/3, 0))


@pytest.mark.parametrize("eye, up", [
    ([0.17, -0.17, 0.09], [0, 0, 1]),
    ([0, 0, 0.5], [1, 0, 0]),
    ([0, 0, -0.5], [1, 0, 0]),
    ([0, 0.0009, 0.5], [1, 0, 0]),
    ([0, 0.001, 0.5], [0, 0, 1]),
])
def test_look_at_ros(eye, up):
    target = np.zeros(3)
    quat = vis_metric.look_at_ros(eye, target)
    assert np.linalg.norm(quat) == pytest.approx(1)
    # 見る点から基準軸に沿ってずらした点は、画像中心の真上に写る。
    points = [target, target + 0.01 * np.array(up)]
    u, v, z = vis_metric.project_points(points, eye, quat, K)
    np.testing.assert_allclose(u, 160)
    assert v[0] == pytest.approx(120)
    assert v[1] < v[0]
    assert z[0] == pytest.approx(np.linalg.norm(eye))


@pytest.mark.parametrize("eye, right, down", [
    ([0, -1, 0], [0.1, 0, 0], [0, 0, -0.1]),
    ([0, 0, 1], [0, -0.1, 0], [-0.1, 0, 0]),
])
def test_look_at_ros_image_axes(eye, right, down):
    center = [0, 0, 0]
    quat = vis_metric.look_at_ros(eye, center)
    u, v, _ = vis_metric.project_points([center, right, down], eye, quat, K)
    assert u[1] > u[0] and v[1] == pytest.approx(v[0])
    assert v[2] > v[0] and u[2] == pytest.approx(u[0])


def test_look_at_ros_matches_isaac_lab_view():
    # Isaac Lab の Z-up の式で OpenGL カメラの後ろ、右、上を求める。
    eye = np.array([0.47, -0.17, 0.24])
    target = np.array([0.30, 0.0, 0.15])
    distance = np.linalg.norm(eye - target)
    back = (eye - target) / distance
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    # 右・上にそれぞれ 1 cm ずらすと、ROS の画像では u が増え、v が減る。
    points = [target, target + 0.01 * right, target + 0.01 * up]
    u, v, z = vis_metric.project_points(points, eye, vis_metric.look_at_ros(eye, target), K)
    np.testing.assert_allclose(u, [160, 160 + 200 * 0.01 / distance, 160])
    np.testing.assert_allclose(v, [120, 120, 120 - 150 * 0.01 / distance])
    np.testing.assert_allclose(z, distance)


def test_look_at_same_position():
    with pytest.raises(ValueError):
        vis_metric.look_at_ros([1, 2, 3], [1, 2, 3])
