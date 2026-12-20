"""peg_rollout.py --record の出力を LeRobot のデータセットに変換する。

--with_force 1 : 状態 = 手先の位置 3 + 指 1 + 手首の力とトルク 6（10 次元）
--with_force 0 : 状態 = 手先の位置 3 + 指 1（4 次元）
成功したデモだけを入れる。
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

from lerobot.datasets.lerobot_dataset import LeRobotDataset

p = argparse.ArgumentParser()
p.add_argument("--raw", nargs="+", required=True, help="peg_rollout.py の出力フォルダ（複数可）")
p.add_argument("--root", required=True)
p.add_argument("--repo_id", default="local/ur3e_peg")
p.add_argument("--with_force", type=int, default=1)
p.add_argument("--max_episodes", type=int, default=0)
p.add_argument("--fps", type=int, default=20)
args = p.parse_args()

eps = []
for r in args.raw:
    eps += sorted(glob.glob(os.path.join(r, "ep_*")))
first = None
for e in eps:
    f = sorted(glob.glob(os.path.join(e, "front_*.jpg")))
    if f:
        first = np.array(Image.open(f[0]))
        break
h, w = first.shape[:2]
names = ["x", "y", "z", "finger"]
if args.with_force:
    names += ["fx", "fy", "fz", "tx", "ty", "tz"]
features = {
    "observation.images.front": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (len(names),), "names": names},
    "action": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
}
ds = LeRobotDataset.create(repo_id=args.repo_id, fps=args.fps, features=features, root=args.root,
                           robot_type="ur3e_2f85", use_videos=True)
kept = 0
skipped = 0
frames = 0
for e in eps:
    with open(os.path.join(e, "info.json")) as fh:
        info = json.load(fh)
    if not info["success"]:
        skipped += 1
        continue
    d = np.load(os.path.join(e, "data.npz"))
    n = len(d["peg_z"])
    for i in range(n):
        st = np.concatenate([d["tcp_rel"][i], [d["finger"][i]]])
        if args.with_force:
            st = np.concatenate([st, d["wrench"][i]])
        ds.add_frame({
            "task": "insert the peg into the hole",
            "observation.images.front": np.array(Image.open(os.path.join(e, "front_" + str(i).zfill(4) + ".jpg"))),
            "observation.images.wrist": np.array(Image.open(os.path.join(e, "wrist_" + str(i).zfill(4) + ".jpg"))),
            "observation.state": st.astype(np.float32),
            "action": d["action_rel"][i].astype(np.float32),
        })
    ds.save_episode()
    kept += 1
    frames += n
    if kept % 20 == 0:
        print("[D] episodes " + str(kept), flush=True)
    if args.max_episodes and kept >= args.max_episodes:
        break
ds.finalize()
print("[D] DONE root=" + args.root + " episodes=" + str(kept) + " skipped_failed=" + str(skipped) + " frames=" + str(frames)
      + " state_dim=" + str(len(names)), flush=True)
