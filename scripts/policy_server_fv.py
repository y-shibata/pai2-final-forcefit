"""学習した ForceVLA か π0 を読み込み、snap_rollout_batch.py --controller remote からの観測に行動を返す。

通信の決まりは policy_server.py と同じ。third_party/ForceVLA/.venv の python で動かす。
  --config ur3e_snap1_forcevla : 手首の力とトルクを渡す（状態 13 次元）
  --config ur3e_snap1_pi0      : 渡さない（状態 7 次元）
モデルは 1 回の推論で 50 歩ぶんの行動を出す。そのうち先頭の --n_action_steps 歩を使い、使い切ったら推論し直す。
クラウドに置くときは --keep_alive を付け、手元の fv_relay.py から使う（kind 3 = 行動のまとまりをそのまま返す）。
"""
import argparse
import io
import socket
import struct
import time

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as _model
from openpi.models import pi0_force
from openpi.policies import policy_config
from openpi.training import config as _config

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--ckpt", required=True, help=".../checkpoints/<config>/<exp>/<step>")
p.add_argument("--port", type=int, default=5555)
p.add_argument("--n_action_steps", type=int, default=10)
p.add_argument("--keep_alive", action="store_true", help="接続が切れても終わらず、次の接続を待つ")
args = p.parse_args()

PROMPT = "insert the peg into the hole"
cfg = _config.get_config(args.config)
with_force = isinstance(cfg.model, pi0_force.Pi0_GuidanceConfig)
policy = policy_config.create_trained_policy(cfg, args.ckpt, default_prompt=PROMPT)
rng = jax.random.key(0)
print("[S] loaded " + args.ckpt + " config=" + args.config + " with_force=" + str(with_force)
      + " n_action_steps=" + str(args.n_action_steps), flush=True)


def infer_batch(front, wrist, st):
    """front, wrist: [N, H, W, 3] uint8。st: [N, 7 か 13]。戻り値: [N, 50, 7]"""
    global rng
    n = st.shape[0]
    items = [policy._input_transform({"image": front[i], "wrist_image": wrist[i], "state": st[i], "prompt": PROMPT})
             for i in range(n)]
    if with_force:
        # 力覚を混ぜる部品（MoE）は、まとめて処理する数が 4 の倍数でないと止まる。最後の観測を写して数を合わせる
        items += [items[-1]] * ((-n) % 4)
    batch = jax.tree.map(lambda *xs: jnp.asarray(np.stack([np.asarray(x) for x in xs])), *items)
    rng, sample_rng = jax.random.split(rng)
    actions = np.asarray(policy._sample_actions(sample_rng, _model.Observation.from_dict(batch), **policy._sample_kwargs))
    state = np.asarray(batch["state"])
    return np.stack([policy._output_transform({"state": state[i], "actions": actions[i]})["actions"] for i in range(n)])


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed")
        buf += chunk
    return buf


def recv_msg(conn):
    n = struct.unpack("<I", recv_exact(conn, 4))[0]
    with np.load(io.BytesIO(recv_exact(conn, n)), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def send_msg(conn, **arrays):
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    b = bio.getvalue()
    conn.sendall(struct.pack("<I", len(b)) + b)


srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.port))
srv.listen(1)
print("[S] READY port=" + str(args.port), flush=True)


def make_chunk(m):
    """観測から、先頭 n_action_steps 歩ぶんの位置の目標 [N, n, 3] を作る"""
    s4 = np.atleast_2d(m["state"].astype(np.float32))  # 位置 3 + 指 1
    st = np.concatenate([s4[:, :3], np.zeros((s4.shape[0], 3), np.float32), s4[:, 3:4]], axis=-1)
    if with_force:
        st = np.concatenate([st, np.atleast_2d(m["wrench"].astype(np.float32))], axis=-1)
    front = m["front"] if m["front"].ndim == 4 else m["front"][None]
    wrist = m["wrist"] if m["wrist"].ndim == 4 else m["wrist"][None]
    return infer_batch(front, wrist, st)[:, :args.n_action_steps, :3].astype(np.float32)


while True:
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    queue = []
    steps = n_inf = 0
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
        elif kind in (1, 3):
            if kind == 3 or not queue:
                t0 = time.time()
                chunk = make_chunk(m)
                t_inf += time.time() - t0
                n_inf += 1
                queue = [chunk[:, i] for i in range(chunk.shape[1])]
            steps += 1
            if kind == 3:
                send_msg(conn, chunk=chunk)
            else:
                send_msg(conn, action=queue.pop(0))
        else:
            break
    conn.close()
    print("[S] DONE steps=" + str(steps) + " inferences=" + str(n_inf)
          + " mean_infer_ms=" + str(round(1000 * t_inf / max(1, n_inf), 1)), flush=True)
    if not args.keep_alive:
        break
