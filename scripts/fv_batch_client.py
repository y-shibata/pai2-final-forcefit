import io, socket, struct, sys, time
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
N = 25
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=600)
send(s, kind=np.array(0)); recv(s)
rng = np.random.default_rng(0)
for i in range(int(sys.argv[2]) if len(sys.argv) > 2 else 4):
    t = time.time()
    send(s, kind=np.array(1), front=rng.integers(0, 255, (N, 240, 320, 3), dtype=np.uint8), wrist=rng.integers(0, 255, (N, 240, 320, 3), dtype=np.uint8),
         state=np.zeros((N, 4), np.float32), wrench=np.zeros((N, 6), np.float32))
    a = recv(s)["action"]
    print("action", a.shape, a[0], round(time.time() - t, 2), "s")
if len(sys.argv) <= 3:
    send(s, kind=np.array(2))  # 3 つ目の引数があるときは、サーバーを終わらせずに接続だけ切る
