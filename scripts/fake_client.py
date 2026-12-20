"""配線の確認用: policy_server.py に乱数の観測を送り、行動が返るかを見る。"""
import io, socket, struct, sys
import numpy as np
def send(s, **a):
    b = io.BytesIO(); np.savez(b, **a); b = b.getvalue(); s.sendall(struct.pack("<I", len(b)) + b)
def rx(s, n):
    buf = b""
    while len(buf) < n:
        buf += s.recv(n - len(buf))
    return buf
def recv(s):
    n = struct.unpack("<I", rx(s, 4))[0]
    z = np.load(io.BytesIO(rx(s, n))); return {k: z[k] for k in z.files}
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=120)
send(s, kind=np.array(0)); recv(s)
rng = np.random.default_rng(0)
for i in range(3):
    send(s, kind=np.array(1), front=rng.integers(0, 255, (240, 320, 3), dtype=np.uint8), wrist=rng.integers(0, 255, (240, 320, 3), dtype=np.uint8),
         state=np.zeros(4, np.float32), wrench=np.zeros(6, np.float32))
    print("action", recv(s)["action"])
send(s, kind=np.array(2))
