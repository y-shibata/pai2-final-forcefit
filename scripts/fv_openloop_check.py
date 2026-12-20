"""学習したモデルの配線の確認。お手本のデモの観測を推論サーバーに渡し、返ってきた行動をお手本の行動と比べる。

シミュレーターは使わない。推論サーバー（policy_server_fv.py --keep_alive）を先に起動しておく。
比べる相手として「その場にとどまる」（いまの位置をそのまま目標にする）場合の誤差も出す。
使い方: python fv_openloop_check.py <ポート> <生のデモのフォルダ>
"""
import glob
import io
import os
import socket
import struct
import sys

import numpy as np
from PIL import Image


def send(s, **a):
    b = io.BytesIO()
    np.savez(b, **a)
    b = b.getvalue()
    s.sendall(struct.pack("<I", len(b)) + b)


def rx(s, n):
    buf = b""
    while len(buf) < n:
        buf += s.recv(n - len(buf))
    return buf


def recv(s):
    n = struct.unpack("<I", rx(s, 4))[0]
    z = np.load(io.BytesIO(rx(s, n)))
    return {k: z[k] for k in z.files}


eps = sorted(glob.glob(os.path.join(sys.argv[2], "ep_*")))[:25]
front, wrist, state, wrench, truth, hold, phase = [], [], [], [], [], [], []
for k, e in enumerate(eps):
    d = np.load(os.path.join(e, "data.npz"))
    n = len(d["peg_z"])
    t = int((0.1 + 0.8 * k / (len(eps) - 1)) * (n - 11))   # 序盤から終盤まで、ばらして取る
    front.append(np.array(Image.open(os.path.join(e, "front_" + str(t).zfill(4) + ".jpg"))))
    wrist.append(np.array(Image.open(os.path.join(e, "wrist_" + str(t).zfill(4) + ".jpg"))))
    state.append(np.concatenate([d["tcp_rel"][t], [d["finger"][t]]]))
    wrench.append(d["wrench"][t])
    truth.append(d["action_rel"][t:t + 10])
    hold.append(np.repeat(d["tcp_rel"][t][None], 10, axis=0))
    phase.append(t / n)
truth, hold = np.array(truth), np.array(hold)
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=600)
send(s, kind=np.array(3), front=np.array(front), wrist=np.array(wrist),
     state=np.array(state, np.float32), wrench=np.array(wrench, np.float32))
pred = recv(s)["chunk"]
s.close()
e_pred = np.abs(pred - truth) * 1000
e_hold = np.abs(hold - truth) * 1000
print("誤差の平均 mm（x, y, z）  モデル:", np.round(e_pred.mean(axis=(0, 1)), 3), " その場にとどまる:", np.round(e_hold.mean(axis=(0, 1)), 3))
print("z の誤差 mm（時期ごと。序盤→終盤）")
for a, b in [(0, 8), (8, 17), (17, 25)]:
    print("  ", round(phase[a], 2), "〜", round(phase[b - 1], 2), " モデル:", round(float(e_pred[a:b, :, 2].mean()), 3),
          " その場にとどまる:", round(float(e_hold[a:b, :, 2].mean()), 3))
