"""シミュレーターと、離れた場所（クラウド）に置いた推論サーバー policy_server_fv.py の間に立つ中継。

シミュレーターからは policy_server.py と同じに見える。
行動を使い切ったときだけ、観測（画像 2 枚と状態）を圧縮して推論サーバーへ送り、行動のまとまりを受け取る。
推論サーバーへは ssh のポート転送でつなぐ（--upstream_port は手元側のポート）。numpy だけで動く。
"""
import argparse
import io
import socket
import struct
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, required=True, help="シミュレーターがつなぐポート")
p.add_argument("--upstream_port", type=int, required=True)
p.add_argument("--upstream_host", default="127.0.0.1")
args = p.parse_args()


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return buf


def recv_msg(conn):
    n = struct.unpack("<I", recv_exact(conn, 4))[0]
    with np.load(io.BytesIO(recv_exact(conn, n)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def send_msg(conn, compress=False, **arrays):
    bio = io.BytesIO()
    (np.savez_compressed if compress else np.savez)(bio, **arrays)
    b = bio.getvalue()
    conn.sendall(struct.pack("<I", len(b)) + b)
    return len(b)


up = socket.create_connection((args.upstream_host, args.upstream_port), timeout=900)
up.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
send_msg(up, kind=np.array(0))
recv_msg(up)  # 推論サーバーが応えることを確かめる
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.port))
srv.listen(1)
print("[S] READY port=" + str(args.port) + " upstream=" + args.upstream_host + ":" + str(args.upstream_port), flush=True)
conn, _ = srv.accept()
conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
queue = []
steps = n_inf = sent = 0
t_inf = 0.0
while True:
    try:
        m = recv_msg(conn)
    except ConnectionError:
        break
    kind = int(m["kind"])
    if kind == 0:
        queue = []
        send_msg(conn, ok=np.array(1))
    elif kind == 1:
        if not queue:
            t0 = time.time()
            sent += send_msg(up, compress=True, kind=np.array(3), front=m["front"], wrist=m["wrist"],
                             state=m["state"], wrench=m["wrench"])
            chunk = recv_msg(up)["chunk"]
            t_inf += time.time() - t0
            n_inf += 1
            queue = [chunk[:, i] for i in range(chunk.shape[1])]
        steps += 1
        send_msg(conn, action=queue.pop(0))
    else:
        break
try:
    send_msg(up, kind=np.array(2))
except OSError:
    pass
print("[S] DONE steps=" + str(steps) + " inferences=" + str(n_inf) + " mean_roundtrip_ms="
      + str(round(1000 * t_inf / max(1, n_inf), 1)) + " sent_MB=" + str(round(sent / 1e6, 1)), flush=True)
