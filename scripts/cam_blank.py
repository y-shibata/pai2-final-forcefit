"""データ変換と推論で、指定したカメラの画像を黒くする。"""

import numpy as np


CAMERA_NAMES = ("front", "wrist")


def validate_blank_cams(names):
    """未知の名前と重複を拒否し、指定されたカメラを記録用の順序で返す。"""
    selected = set()
    for name in names:
        if name not in CAMERA_NAMES:
            raise ValueError(f"不明なカメラ名です: {name}")
        if name in selected:
            raise ValueError(f"カメラ名が重複しています: {name}")
        selected.add(name)
    return [name for name in CAMERA_NAMES if name in selected]


def blank_image(image):
    """1 枚の画像でもバッチでも、元の配列と同じ形・型の新しい黒画像を返す。"""
    return np.zeros_like(image)
