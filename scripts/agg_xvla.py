# 1 回の推論で実行する歩数を変えた評価（10 歩・2 歩・1 歩）の集計。seed 301・302 の同じ 100 条件で比べる
import json, glob, numpy as np
from math import comb
B = "out/20261122_snap/"
def load(p, m):
    r = []
    for s in (301, 302):
        for e in sorted(glob.glob(B + f"{p}_{m}_e{s}/ep_*")):
            i = json.load(open(e + "/info.json")); z = np.load(e + "/data.npz")
            r.append(dict(ok=bool(i["success"]), maxp=float((-z["wrench"][:, 2]).max()), t=i["time_s"]))
    return r
def mcn(a, b):
    x = sum(1 for i, j in zip(a, b) if i["ok"] and not j["ok"]); y = sum(1 for i, j in zip(a, b) if j["ok"] and not i["ok"]); n = x + y; k = min(x, y)
    return x, y, (round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4) if n else 1.0)
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z * ((p*(1-p)/n + z*z/(4*n*n)) ** 0.5) / d
    return "%.1f-%.1f%%" % (100*(c-h), 100*(c+h))
R = {}
for grp, names in (("押し切りなし", (("SmolVLA", "smolvla1eval"), ("X-VLA", "xvla1eval"))), ("押し切り8N", (("SmolVLA", "assist8eval"), ("X-VLA", "xvlaa8eval")))):
    print("####", grp)
    for lab, p in names:
        for m in ("force", "noforce"):
            r = load(p, m); R[(grp, lab, m)] = r; k = sum(x["ok"] for x in r)
            print(lab, m, "n", len(r), "成功", k, wil(k, len(r)), "最大の押す力 %.1f" % max(x["maxp"] for x in r), ">15N", sum(x["maxp"] > 15 for x in r), "成功の平均時間 %.1f s" % np.mean([x["t"] for x in r if x["ok"]]))
        print("  ", lab, "力あり vs 力なし", mcn(R[(grp, lab, "force")], R[(grp, lab, "noforce")]))
    for m in ("force", "noforce"):
        for lab, _ in names[1:]:
            print("  ", m, "SmolVLA vs", lab, mcn(R[(grp, "SmolVLA", m)], R[(grp, lab, m)]))
