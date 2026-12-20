# 2 つの評価の出力（ep_XXXX/data.npz と info.json）が、共通の項目でビット単位まで同じかを確かめる（力の見張りを足す前と後の比べ）。
# 使い方: python -B cmp_npz.py <評価のフォルダ A> <評価のフォルダ B>
import glob
import json
import os
import sys

import numpy as np

a, b = sys.argv[1], sys.argv[2]
eps = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a, "ep_*")))
n_arr, n_diff, n_info, extra = 0, 0, 0, set()
for ep in eps:
    za, zb = np.load(os.path.join(a, ep, "data.npz")), np.load(os.path.join(b, ep, "data.npz"))
    extra |= set(zb.files) - set(za.files)
    for k in za.files:
        n_arr += 1
        if za[k].shape != zb[k].shape or not np.array_equal(za[k], zb[k]):
            n_diff += 1
            print("DIFF", ep, k, za[k].shape, zb[k].shape)
    ia, ib = json.load(open(os.path.join(a, ep, "info.json"))), json.load(open(os.path.join(b, ep, "info.json")))
    for k, v in ia.items():
        if ib.get(k) != v:
            n_info += 1
            print("INFO DIFF", ep, k, v, ib.get(k))
print("episodes", len(eps), "arrays compared", n_arr, "array diffs", n_diff, "info diffs", n_info, "new keys in B", sorted(extra))
print("IDENTICAL" if n_diff == 0 and n_info == 0 and eps else "NOT_IDENTICAL")
