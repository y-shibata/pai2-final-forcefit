"""配線の確認用: にせのデモを作る（中身は乱数）。"""
import json, os, sys
import numpy as np
from PIL import Image
out = sys.argv[1]
rng = np.random.default_rng(0)
for ep in range(3):
    d = os.path.join(out, "ep_" + str(ep).zfill(4))
    os.makedirs(d, exist_ok=True)
    n = 30
    for i in range(n):
        for k in ("front", "wrist"):
            Image.fromarray(rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)).save(os.path.join(d, k + "_" + str(i).zfill(4) + ".jpg"))
    np.savez(os.path.join(d, "data.npz"), tcp_rel=rng.normal(0, 0.002, (n, 3)).astype(np.float32), finger=np.full(n, 0.75, np.float32),
             wrench=rng.normal(0, 2, (n, 6)).astype(np.float32), action_rel=rng.normal(0, 0.002, (n, 3)).astype(np.float32),
             peg_z=np.zeros(n, np.float32))
    json.dump({"success": ep != 1}, open(os.path.join(d, "info.json"), "w"))
print("fake ok")
