"""受け側の上面を画像に投影し、見えている割合を測る。長さの単位は m。"""

import numpy as np


OUTSIDE = 0   # 画像の外、またはカメラの前方にない
VISIBLE = 1   # 距離が上面と一致する
OCCLUDED = 2  # 手前に物がある
MISSING = 3   # 背景など、上面より遠いか距離を取得できない


def socket_top_points(center, bore, outer, spacing=0.001):
    """穴と外形の縁から 0.5 mm 以上離れた枠上の点をワールド座標 [M, 3] で返す。"""
    if not (0 < bore < outer and spacing > 0):
        raise ValueError("穴と外形の寸法または点の間隔が不正です")
    margin = 0.0005
    # 中心を基準に左右同じ個数を取る。端がちょうど格子に重なる場合も含める。
    n = int(np.floor(np.nextafter((outer / 2 - margin) / spacing, np.inf)))
    axis = np.arange(-n, n + 1) * spacing
    x, y = np.meshgrid(axis, axis)
    keep = np.maximum(np.abs(x), np.abs(y)) >= np.nextafter(bore / 2 + margin, -np.inf)
    if not keep.any():
        raise ValueError("指定した間隔では枠の上に点を置けません")
    return np.column_stack((x[keep], y[keep], np.zeros(keep.sum()))) + center


def compose_camera_pose(parent_pos, parent_quat, offset_pos, offset_quat):
    """親リンクの姿勢と共通の取り付け位置・向きから、カメラのワールド姿勢を求める。

    親とカメラの位置は [N, 3]、四元数は [N, 4]（w, x, y, z）。カメラの向きは ROS 規約。
    """
    parent = np.asarray(parent_quat, dtype=float)
    mount = np.asarray(offset_quat, dtype=float)
    parent_norm = np.linalg.norm(parent, axis=-1, keepdims=True)
    mount_norm = np.linalg.norm(mount)
    if not np.all(np.isfinite(parent_norm) & (parent_norm > 0)) or not np.isfinite(mount_norm) or mount_norm == 0:
        raise ValueError("親リンクまたはカメラの取り付け向きの四元数が不正です")
    parent = parent / parent_norm
    mount = mount / mount_norm
    w, xyz = parent[..., :1], parent[..., 1:]

    # 取り付け位置を親の四元数で回し、親のワールド位置に足す。
    offset = np.asarray(offset_pos, dtype=float)
    t = 2 * np.cross(xyz, offset)
    rotated = offset + w * t + np.cross(xyz, t)
    pos = np.asarray(parent_pos, dtype=float) + rotated

    # 四元数の積（親 × 取り付け）を実部とベクトル部に分けて計算する。
    scalar = w * mount[0] - np.sum(xyz * mount[1:], axis=-1, keepdims=True)
    vector = w * mount[1:] + mount[0] * xyz + np.cross(xyz, mount[1:])
    return pos, np.concatenate((scalar, vector), axis=-1)


def project_points(points, pos_w, quat_w_ros, intrinsics):
    """ワールド座標の点を、画像の右向き u、下向き v、カメラの前向き z に変換する。"""
    quat = np.asarray(quat_w_ros, dtype=float)
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("カメラの四元数が不正です")
    w, x, y, z = quat / norm
    # 各列はカメラの各軸をワールド座標で表したもの。各点と各軸の内積を取る。
    rotation = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])
    camera = (np.asarray(points, dtype=float) - pos_w) @ rotation
    pixels = camera @ np.asarray(intrinsics).T
    depth = camera[:, 2]
    # z = 0 の点は投影できない。後段でカメラの後ろの点とともに画像外に数える。
    with np.errstate(divide="ignore", invalid="ignore"):
        return pixels[:, 0] / depth, pixels[:, 1] / depth, depth


def _pixel_indices(u, v, inside):
    """画素の中心は整数 + 0.5。画像内の点だけを行・列の番号に変換する。"""
    return np.floor(v[inside]).astype(int), np.floor(u[inside]).astype(int)


def classify_points(u, v, z, depth_image, tol=0.003):
    """各点を画像外、可視、手前の物による遮蔽、上面が写っていない点に分ける。"""
    depth = np.asarray(depth_image)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    height, width = depth.shape
    u, v, z = np.asarray(u), np.asarray(v), np.asarray(z)
    if z.size == 0:
        raise ValueError("判定する点がありません")
    inside = (z > 0) & np.isfinite(z) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    measured = depth[_pixel_indices(u, v, inside)]
    # 許容差がゼロでも同じ面を判定できるよう、比較前に距離画像の精度にそろえる。
    expected = z[inside].astype(depth.dtype, copy=False)
    lower, upper = expected - tol, expected + tol
    finite = np.isfinite(measured)
    labels = np.full(z.shape, OUTSIDE, dtype=np.uint8)
    within = np.full(measured.shape, MISSING, dtype=np.uint8)
    within[finite & (measured < lower)] = OCCLUDED
    within[finite & (lower <= measured) & (measured <= upper)] = VISIBLE
    labels[inside] = within
    return labels


def visibility_fractions(labels):
    """全点を分母に、可視、画像外、画像内で見えていない割合の順に返す。"""
    visible = np.count_nonzero(labels == VISIBLE)
    outside = np.count_nonzero(labels == OUTSIDE)
    return visible / labels.size, outside / labels.size, (labels.size - visible - outside) / labels.size


def visibility(u, v, z, depth_image, tol=0.003):
    """投影した点と距離画像から 3 つの割合を求める。"""
    return visibility_fractions(classify_points(u, v, z, depth_image, tol))


def overlay_points(rgb, u, v, labels):
    """元の RGB 画像を保ち、画像内の点を可視は緑、遮蔽は赤、上面なしは黄で描く。"""
    image = np.asarray(rgb).copy()
    inside = labels != OUTSIDE
    pixels = _pixel_indices(np.asarray(u), np.asarray(v), inside)
    colors = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 0], [255, 255, 0]], dtype=np.uint8)
    image[pixels] = colors[labels[inside]]
    return image


def look_at_ros(eye, target):
    """目から見る点へ +z 軸を向けた ROS カメラの四元数 (w, x, y, z) を返す。"""
    forward = np.asarray(target, dtype=float) - eye
    distance = np.linalg.norm(forward)
    if distance == 0:
        raise ValueError("カメラの位置と見る点は別の位置にしてください")
    # 真上・真下の近くでは、画像の上の基準をワールドの +z から +x に切り替える。
    up = [1, 0, 0] if np.hypot(*forward[:2]) < 0.001 else [0, 0, 1]
    forward /= distance
    right = np.cross(forward, up)
    if not right.any():  # 1 mm 未満の真横を見て +x と平行になった場合
        right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)

    # 回転行列から 4 倍した四元数の成分同士の積を作る。最大の対角成分の行を
    # 正規化すれば、180 度の回転でもゼロで割らずに四元数を取り出せる。
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = np.column_stack((right, down, forward))
    products = np.array([
        [1 + xx + yy + zz, zy - yz, xz - zx, yx - xy],
        [zy - yz, 1 + xx - yy - zz, xy + yx, xz + zx],
        [xz - zx, xy + yx, 1 - xx + yy - zz, yz + zy],
        [yx - xy, xz + zx, yz + zy, 1 - xx - yy + zz],
    ])
    quat = products[np.argmax(products.diagonal())]
    return quat / np.linalg.norm(quat)
