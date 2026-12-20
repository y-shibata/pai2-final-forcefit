"""学習した ACT・SmolVLA・X-VLA・π0.5 を読み込み、peg_rollout.py --controller remote からの観測に行動を返す。

状態の次元が 10 のモデルには手首の力とトルクを渡し、4 のモデルには渡さない。
"""
import argparse
import io
import socket
import struct
import time

import numpy as np
import torch

from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.processor.factory import load_pretrained_policy_processors

if __package__:
    from . import cam_blank
else:
    import cam_blank

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True, help=".../checkpoints/<step>/pretrained_model")
p.add_argument("--port", type=int, default=5555)
p.add_argument("--device", default="cuda")
p.add_argument("--n_action_steps", type=int, default=0, help="1 回の推論で使う行動の数（0 = 学習時の設定のまま）")
p.add_argument("--ensemble", type=float, default=0.0, help="毎回推論して重ね合わせる係数（0 = 使わない。ACT の原論文は 0.01）")
p.add_argument("--blank_cams", nargs="*", choices=cam_blank.CAMERA_NAMES, action="extend", default=[],
               help="画像を黒くするカメラ名（複数可）")
args = p.parse_args()
try:
    blank_cams = cam_blank.validate_blank_cams(args.blank_cams)
except ValueError as exc:
    p.error(str(exc))

import json
import os

ptype = json.load(open(os.path.join(args.ckpt, "config.json")))["type"]
VLA_TYPES = ("smolvla", "xvla", "pi05")
if ptype in VLA_TYPES:
    from lerobot.policies.factory import get_policy_class

    policy = get_policy_class(ptype).from_pretrained(args.ckpt)
    policy.to(args.device)
    policy.eval()
    if args.n_action_steps > 0:
        policy.config.n_action_steps = args.n_action_steps
    policy.config.temporal_ensemble_coeff = None
elif ptype == "diffusion":
    from lerobot.policies.factory import get_policy_class

    policy = get_policy_class(ptype).from_pretrained(args.ckpt)
    policy.to(args.device)
    policy.eval()
    if args.n_action_steps > 0:
        policy.config.n_action_steps = args.n_action_steps
    policy.config.temporal_ensemble_coeff = None
    policy.config.chunk_size = policy.config.horizon
else:
    policy = ACTPolicy.from_pretrained(args.ckpt)
    policy.to(args.device)
    policy.eval()
    if args.ensemble > 0:
        policy.config.n_action_steps = 1
        policy.config.temporal_ensemble_coeff = args.ensemble
        policy.temporal_ensembler = ACTTemporalEnsembler(args.ensemble, policy.config.chunk_size)
    elif args.n_action_steps > 0:
        policy.config.n_action_steps = args.n_action_steps
policy.reset()
pre, post = load_pretrained_policy_processors(args.ckpt)
state_dim = policy.config.input_features["observation.state"].shape[0]
if ptype in VLA_TYPES:
    # 公開モデルから追加学習した SmolVLA・X-VLA・π0.5 は、設定に元の次元が残る。学習データの統計から状態の次元を読む
    import glob
    from safetensors.torch import load_file

    stats = load_file(glob.glob(os.path.join(args.ckpt, "policy_preprocessor_step_*_normalizer_processor.safetensors"))[0])
    state_dim = [v.shape[-1] for k, v in stats.items() if k.startswith("observation.state") and k.endswith("mean")][0]
print("[S] loaded " + args.ckpt + " state_dim=" + str(state_dim) + " chunk=" + str(policy.config.chunk_size)
      + " n_action_steps=" + str(policy.config.n_action_steps) + " ensemble=" + str(policy.config.temporal_ensemble_coeff), flush=True)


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


def to_img(a):
    # [H, W, 3] でも [N, H, W, 3] でも受け付ける
    t = torch.from_numpy(a.copy()).float() / 255.0
    return t.permute(2, 0, 1) if t.dim() == 3 else t.permute(0, 3, 1, 2)


srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", args.port))
srv.listen(1)
print("[S] blank_cams=" + (",".join(blank_cams) or "none"), flush=True)
print("[S] READY port=" + str(args.port), flush=True)
conn, _ = srv.accept()
conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
steps = 0
t_inf = 0.0
while True:
    try:
        m = recv_msg(conn)
    except ConnectionError:
        break
    kind = int(m["kind"])
    if kind == 0:
        policy.reset()
        pre.reset()
        post.reset()
        send_msg(conn, ok=np.array(1))
    elif kind in (1, 3):  # 3 = 中継（fv_relay.py）から。行動のまとまりを 1 回で返す
        st = m["state"].astype(np.float32)
        if state_dim == 10:
            st = np.concatenate([st, m["wrench"].astype(np.float32)], axis=-1)
        nb = st.shape[0] if st.ndim == 2 else 0
        # 通常の推論と中継のどちらでも、テンソルに変換する前に画像を差し替える。
        for name in blank_cams:
            m[name] = cam_blank.blank_image(m[name])
        batch = {
            "observation.images.front": to_img(m["front"]),
            "observation.images.wrist": to_img(m["wrist"]),
            "observation.state": torch.from_numpy(st),
            "task": ["insert the peg into the hole"] * nb if nb else "insert the peg into the hole",
        }
        t0 = time.time()
        if kind == 3:
            policy.reset()
            with torch.inference_mode():
                x = pre(batch)
                acts = [post(policy.select_action(x)).float().reshape(-1, 3).cpu().numpy().astype(np.float32)
                        for _ in range(policy.config.n_action_steps)]
            t_inf += time.time() - t0
            steps += 1
            send_msg(conn, chunk=np.stack(acts, axis=1))
            continue
        with torch.inference_mode():
            a = post(policy.select_action(pre(batch)))
        t_inf += time.time() - t0
        steps += 1
        send_msg(conn, action=a.float().reshape(-1, 3).cpu().numpy().astype(np.float32))
    else:
        break
print("[S] DONE steps=" + str(steps) + " mean_infer_ms=" + str(round(1000 * t_inf / max(1, steps), 1)), flush=True)
