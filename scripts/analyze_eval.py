# 評価の保存データから、失敗と強く押す回の中身を調べる（GPU は使わない）
import numpy as np, json, glob, sys, os
SIGN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
B = os.path.expanduser("~/isaac_ws/ur3e_force_vla/out/20261122_act")
def load(names):
    E = []
    for n in names:
        for p in sorted(glob.glob(f"{B}/{n}/ep_*")):
            d = dict(np.load(p + "/data.npz")); i = json.load(open(p + "/info.json")); E.append((n, i, d))
    return E
def feats(i, d):
    push = -d["wrench"][:, 2]; z = d["tcp"][:, 2]; az = d["action"][:, 2]; xy = d["tcp_rel"][:, :2] * 1000
    T = len(z); pz = d["peg_z"]
    hole = SIGN * np.array([i["off_x_mm"], i["off_y_mm"]])
    c = np.where((push[:-1] > 3) & (push[1:] > 3))[0]
    f = {"T": T, "ok": i["success"], "maxp": i["max_push_N"], "off": i["off_mm"]}
    f["d0"] = float(np.linalg.norm(xy[c[0]] - hole)) if len(c) else float("nan")   # 当たった瞬間の穴までの横の距離
    if not len(c): f["nocontact"] = True; return f
    t0 = c[0]; f["t0"] = t0 / 20
    seg = slice(t0, T)
    f["press_mm"] = float((z[t0] - az[seg]).max() * 1000)          # 当たった高さより、どれだけ下を目標にしたか（最大）
    f["lat_path"] = float(np.abs(np.diff(xy[seg], axis=0)).sum())  # 当たってからの横の移動量
    f["dend"] = float(np.linalg.norm(xy[-1] - hole))
    f["dmin"] = float(np.linalg.norm(xy[seg] - hole, axis=1).min())
    k = int(np.argmax(push)); f["peak_t_after"] = (k - t0) / 20
    f["peak_depth"] = float(pz[k]) * (1000 if abs(pz).max() < 1 else 1)
    f["hi_frac"] = float((push[seg] > 15).mean())
    return f
def show(title, E):
    F = [feats(i, d) for _, i, d in E]
    def m(key, sel): 
        v = [f[key] for f in F if sel(f) and key in f and not np.isnan(f[key])]
        return "%.2f(n=%d)" % (np.mean(v), len(v)) if v else "-"
    print("==", title, "n=%d ok=%d" % (len(F), sum(f["ok"] for f in F)))
    groups = [("成功・15N以下", lambda f: f["ok"] and f["maxp"] <= 15), ("成功・15N超", lambda f: f["ok"] and f["maxp"] > 15),
              ("失敗・15N超", lambda f: not f["ok"] and f["maxp"] > 15), ("失敗・15N以下", lambda f: not f["ok"] and f["maxp"] <= 15)]
    for g, sel in groups:
        n = sum(1 for f in F if sel(f))
        print("  %-12s n=%2d d0=%s press=%s lat=%s dmin=%s dend=%s peak_after=%s peak_depth=%s hi_frac=%s" % (g, n, m("d0", sel), m("press_mm", sel), m("lat_path", sel), m("dmin", sel), m("dend", sel), m("peak_t_after", sel), m("peak_depth", sel), m("hi_frac", sel)))
    # 当たった瞬間の穴までの距離ごとの成功
    for lo, hi in ((0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 9)):
        b = [f for f in F if not np.isnan(f["d0"]) and lo <= f["d0"] < hi]
        if b: print("    d0 %.1f-%.1f: ok %d/%d  mean_maxp %.1f" % (lo, hi, sum(f["ok"] for f in b), len(b), np.mean([f["maxp"] for f in b])))
    nc = [f for f in F if f.get("nocontact")]; print("    当たらずに入った回:", len(nc), "ok", sum(f["ok"] for f in nc))
    return F
show("お手本役", load(["base_expert"]))
show("ACT 力あり", load(["eval_force", "eval_force_s302"]))
show("ACT 力なし", load(["eval_noforce", "eval_noforce_s302"]))
show("デモ（学習データ）", load(["demo25"]))
