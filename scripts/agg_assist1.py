# 押し切りつき（assist1eval_*）の集計。使い方: agg_assist1.py [結果の場所（既定 out/20261122_snap/）]
# 押し切りなし（smolvla1eval_*、Ubuntu 機）と同じ条件どうしでも比べる
import json, glob, sys, numpy as np
from math import comb
B = sys.argv[1] if len(sys.argv) > 1 else "out/20261122_snap/"
def load(p, m, seeds, base=B):
    r = []
    for s in seeds:
        for e in sorted(glob.glob(base + f"{p}_{m}_e{s}/ep_*")):
            i = json.load(open(e + "/info.json")); z = np.load(e + "/data.npz")
            r.append(dict(ok=i["success"], latched=i["latched"], maxp=float((-z["wrench"][:, 2]).max()), a=i.get("assists", 0), d=i["depth_mm"], t=i["time_s"],
                          reached=bool(z["latch"].max() > 0.0003), late=float(np.median(-z["wrench"][len(z["wrench"]) // 2:, 2]))))
    return r
def mcn(a, b):
    x = sum(1 for i, j in zip(a, b) if i["ok"] and not j["ok"]); y = sum(1 for i, j in zip(a, b) if j["ok"] and not i["ok"]); n = x + y; k = min(x, y)
    return x, y, (round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4) if n else 1.0)
for seeds in ((301, 302), (303,)):
    print("#### seed", seeds)
    R = {m: load("assist1eval", m, seeds) for m in ("force", "noforce")}
    for m, r in R.items():
        print(m, "n", len(r), "成功", sum(x["ok"] for x in r), "はまった", sum(x["latched"] for x in r), "最大の押す力", round(max(x["maxp"] for x in r), 1), ">15N", sum(x["maxp"] > 15 for x in r), ">12N", sum(x["maxp"] > 12 for x in r),
              "押し切りが働いた回", sum(x["a"] > 0 for x in r), "うち成功", sum(x["a"] > 0 and x["ok"] for x in r), "押し切りの回数の合計", sum(x["a"] for x in r),
              "成功の平均時間 %.1f s" % np.mean([x["t"] for x in r if x["ok"]]))
        for x in r:
            if not x["ok"]: print("   失敗: 深さ %.1f mm 爪まで %s はまった %s 押し切り %d 回 後半の押す力 %.1f N 最大 %.1f N" % (x["d"], x["reached"], x["latched"], x["a"], x["late"], x["maxp"]))
    print("力あり vs 力なし（押し切りつき）", mcn(R["force"], R["noforce"]))
    if seeds == (301, 302):
        for m in ("force", "noforce"):
            b = load("smolvla1eval", m, seeds, "out/20261122_snap/"); print(m, "押し切りなしの成功", sum(x["ok"] for x in b), " 押し切りつきだけ成功／なしだけ成功／p", mcn(R[m], b))
