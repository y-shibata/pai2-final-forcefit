"""snap_rollout_batch.py --record の出力を、ForceVLA（π0 がもと・LeRobot v2.1）のデータセットに変換する。

ForceVLA の公開コードの並びに合わせる。
  状態  --with_force 1 : 位置 3 + 姿勢 3（0 で埋める）+ 指 1 + 手首の力とトルク 6（13 次元）
        --with_force 0 : 位置 3 + 姿勢 3（0 で埋める）+ 指 1（7 次元。力覚なしの π0 用）
  行動  位置の目標 3 + 姿勢 3（0 で埋める）+ 指 1（7 次元）。位置は状態と同じ座標（開始位置からの差）
成功したデモだけを入れる。third_party/ForceVLA/.venv の python で動かす。
出力先は 環境変数 HF_LEROBOT_HOME の下の <repo_id>。
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

p = argparse.ArgumentParser()
p.add_argument("--raw", nargs="+", required=True)
p.add_argument("--repo_id", required=True)
p.add_argument("--with_force", type=int, default=1)
p.add_argument("--max_episodes", type=int, default=0)
p.add_argument("--fps", type=int, default=20)
args = p.parse_args()

eps = []
for r in args.raw:
    eps += sorted(glob.glob(os.path.join(r, "ep_*")))
first = np.array(Image.open(sorted(glob.glob(os.path.join(eps[0], "front_*.jpg")))[0]))
h, w = first.shape[:2]
sdim = 13 if args.with_force else 7
img = {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channel"]}
features = {
    "observation.image": img,
    "observation.wrist_image": img,
    "observation.state": {"dtype": "float32", "shape": (sdim,), "names": ["state"]},
    "action": {"dtype": "float32", "shape": (7,), "names": ["action"]},
}
ds = LeRobotDataset.create(repo_id=args.repo_id, fps=args.fps, features=features, robot_type="ur3e_2f85",
                           use_videos=False, image_writer_threads=8)
kept = skipped = frames = 0
zero3 = np.zeros(3)
for e in eps:
    with open(os.path.join(e, "info.json")) as fh:
        info = json.load(fh)
    if not info["success"]:
        skipped += 1
        continue
    d = np.load(os.path.join(e, "data.npz"))
    n = len(d["peg_z"])
    for i in range(n):
        st = np.concatenate([d["tcp_rel"][i], zero3, [d["finger"][i]]])
        if args.with_force:
            st = np.concatenate([st, d["wrench"][i]])
        act = np.concatenate([d["action_rel"][i], zero3, [d["finger"][i]]])
        ds.add_frame({
            "task": "insert the peg into the hole",
            "observation.image": np.array(Image.open(os.path.join(e, "front_" + str(i).zfill(4) + ".jpg"))),
            "observation.wrist_image": np.array(Image.open(os.path.join(e, "wrist_" + str(i).zfill(4) + ".jpg"))),
            "observation.state": st.astype(np.float32),
            "action": act.astype(np.float32),
        })
    ds.save_episode()
    kept += 1
    frames += n
    if kept % 20 == 0:
        print("[D] episodes " + str(kept), flush=True)
    if args.max_episodes and kept >= args.max_episodes:
        break
print("[D] DONE repo_id=" + args.repo_id + " episodes=" + str(kept) + " skipped_failed=" + str(skipped)
      + " frames=" + str(frames) + " state_dim=" + str(sdim), flush=True)
