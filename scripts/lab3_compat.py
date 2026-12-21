"""記録とシミュレーターの間で四元数と力覚の座標を変換する。"""

import numpy as np


def _reorder(q, indices):
    # 設定にはタプル、計算には元の配列と同じ型・デバイスを使う。
    if isinstance(q, (tuple, list)):
        if len(q) != 4:
            raise ValueError("四元数には 4 成分が必要です")
        return tuple(q[i] for i in indices)
    if q.shape[-1:] != (4,):
        raise ValueError("四元数の最後の次元は 4 です")
    return q[..., indices]


def wxyz_to_xyzw(q):
    """引数・記録の wxyz を Isaac Lab の xyzw に並べ替える。"""
    return _reorder(q, [1, 2, 3, 0])


def xyzw_to_wxyz(q):
    """Isaac Lab の xyzw を記録・投影用の wxyz に戻す。"""
    return _reorder(q, [3, 0, 1, 2])


def wrench_to_world(force_j, torque_j, anchor_b, joint_to_body, body_to_world):
    """子側の関節の反力を、リンク原点まわりの世界座標の 6 成分に変換する。

    力とトルクは各 [N, 3]。全環境で同じ固定点 [3] と回転行列 [3, 3] を使い、
    リンクから世界への回転行列 [N, 3, 3] だけを毎ステップ更新する。
    """
    # 行ごとに関節座標からリンク座標へ回す。反力の符号は変えない。
    force_b = force_j @ joint_to_body.T
    torque_b = torque_j @ joint_to_body.T
    # 固定点からリンク原点へ基準を移す。r は原点から固定点へ向かう。
    if isinstance(force_b, np.ndarray):
        torque_b = torque_b + np.cross(anchor_b, force_b)
        vectors = np.stack((force_b, torque_b), axis=-1)
    else:
        import torch

        torque_b = torque_b + torch.cross(anchor_b.expand_as(force_b), force_b, dim=-1)
        vectors = torch.stack((force_b, torque_b), dim=-1)
    # 力とトルクを別々の列にしたまま回し、Fx, Fy, Fz, Tx, Ty, Tz の順に並べる。
    return (body_to_world @ vectors).swapaxes(-2, -1).reshape(-1, 6)
