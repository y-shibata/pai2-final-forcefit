import json, glob, numpy as np
from math import comb
B = "out/20261122_snap/"
def load(names):
    r = []
    for n in names:
        for e in sorted(glob.glob(B + n + "/ep_*")):
            i = json.load(open(e + "/info.json")); z = np.load(e + "/data.npz")
            p = -z["wrench"][:, 2]; top = 0.12 - i["sock_dz_mm"] / 1000
            d = (top - z["peg_z"]) * 1000
            entered = bool(d.max() > 3.0)
            reached_latch = bool(z["latch"].max() > 0.0003)
            # 分類
            if i["success"]: c = "成功（はまって、押すのをやめた）"
            elif i["latched"]: c = "はまったが、押し続けた"
            elif reached_latch: c = "爪まで来たが、はまる前に止まった"
            elif entered: c = "穴には入ったが、爪の手前で止まった"
            else: c = "穴を見つけられなかった"
            r.append(dict(ok=i["success"], latched=i["latched"], c=c, maxp=float(p.max()), fin=i["final_push_N"], t=i["time_s"], dz=i["sock_dz_mm"], off=i["off_mm"]))
    return r
R = {"力あり": load(["smolvla1eval_force_e301", "smolvla1eval_force_e302"]), "力なし": load(["smolvla1eval_noforce_e301", "smolvla1eval_noforce_e302"])}
for k, r in R.items():
    print("==", k, "n", len(r), "成功", sum(x["ok"] for x in r), "はまった", sum(x["latched"] for x in r), "最大押し返し 平均", np.mean([x["maxp"] for x in r]).round(1), "最悪", np.max([x["maxp"] for x in r]).round(1), ">15N", sum(x["maxp"] > 15 for x in r))
    cs = {}
    for x in r: cs[x["c"]] = cs.get(x["c"], 0) + 1
    for c, n in sorted(cs.items(), key=lambda t: -t[1]): print("   ", n, c)
    print("    はまったが押し続けた回の、終わりの押す力 平均", np.mean([x["fin"] for x in r if x["latched"] and not x["ok"]] or [0]).round(1))
a = np.array([x["ok"] for x in R["力あり"]]); b = np.array([x["ok"] for x in R["力なし"]])
n1, n2 = int((a & ~b).sum()), int((~a & b).sum()); n = n1 + n2; k = min(n1, n2)
print("対応: 力ありだけ成功", n1, " 力なしだけ成功", n2, " McNemar p =", round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4))
a = np.array([x["latched"] for x in R["力あり"]]); b = np.array([x["latched"] for x in R["力なし"]])
n1, n2 = int((a & ~b).sum()), int((~a & b).sum()); n = n1 + n2; k = min(n1, n2)
print("対応（はまったか）: 力ありだけ", n1, " 力なしだけ", n2, " McNemar p =", round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4))
