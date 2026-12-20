"""snap_adm.py の結果（out/20261130_adm/<名前>/meta.json）をまとめる。GPU は使わない。

使い方（Isaac Lab の python で。numpy を使う）:
  ../env_isaaclab/bin/python -B scripts/adm_summary.py table <出力のフォルダー>...      6 通りの表
  ../env_isaaclab/bin/python -B scripts/adm_summary.py compare <A> <B>                  同じ動きかを回ごとに比べる
  ../env_isaaclab/bin/python -B scripts/adm_summary.py sweep <出力のフォルダー>         --k_sweep の硬さごとにまとめる
  ../env_isaaclab/bin/python -B scripts/adm_summary.py torque <出力のフォルダー>        先端まわりのトルクの換算の確かめ
  ../env_isaaclab/bin/python -B scripts/adm_summary.py tilt <出力のフォルダー>          傾き（x 方向）の大きさごとの成功
"""
import collections
import glob
import json
import os
import sys

import numpy as np

LATCHED_D_MM = 10.3


def load(d):
    with open(os.path.join(d, "meta.json")) as fh:
        return json.load(fh)


def fail_kind(e):
    if e["success"]:
        return "success"
    deep = e.get("depth_mm", 0.0) > LATCHED_D_MM
    if deep:
        return e["outcome"] + "/深いが爪が開いたまま"
    return e["outcome"] + "/浅い"


def stats(eps):
    side = np.array([e["side_max_N"] for e in eps])
    side_mean = np.array([e["side_mean_contact_N"] for e in eps])
    push = np.array([e["push_max_true_N"] for e in eps])
    return {
        "n": len(eps), "ok": sum(e["success"] for e in eps),
        "side_med": float(np.median(side)), "side_max": float(side.max()), "side_mean_med": float(np.median(side_mean)),
        "push_med": float(np.median(push)), "push_max": float(push.max()),
        "eps_warn": sum(1 for e in eps if e["n_over_warn"] > 0), "eps_15": sum(1 for e in eps if e["n_over_15"] > 0),
        "fr_warn": sum(e["n_over_warn"] for e in eps), "fr_15": sum(e["n_over_15"] for e in eps),
        "t_mean": float(np.mean([e["time_s"] for e in eps])),
        "fails": collections.Counter(fail_kind(e) for e in eps if not e["success"]),
    }


def table(dirs):
    print("| 名前 | 設定 | 条件 | 成功 | 横の力の最大 中央値/最大 N | 接触中の横の力の平均 中央値 N | 押す力の最大 中央値/最大 N "
          "| f_warn 超えの回（コマ） | 15 N 超えの回（コマ） | 1 回の平均 秒 | 起動の時間 秒 | 失敗の内訳 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in dirs:
        m = load(d)
        eps = m["episodes_info"]
        if "side_max_N" not in eps[0]:
            print("| " + os.path.basename(d) + " | (snap_rollout_batch.py の出力。新しい項目なし) | | " + str(m["success"]) + "/" + str(m["episodes"]) + " | | | | | | | | |")
            continue
        s = stats(eps)
        cond = "offset " + str(m["max_offset_mm"]) + " mm, tilt " + str(m.get("max_tilt_deg", 0)) + " deg"
        mode = m.get("adm_mode", "?") + ("" if m.get("adm_mode") == "stiff" else " K=" + str(m.get("k_mode")) + " rot=" + str(m.get("adm_rot")))
        fails = ", ".join(k + " " + str(v) for k, v in s["fails"].most_common()) or "なし"
        print("| %s | %s | %s | %d/%d | %.1f / %.1f | %.1f | %.1f / %.1f | %d (%d) | %d (%d) | %.1f | %s | %s |" % (
            os.path.basename(d), mode, cond, s["ok"], s["n"], s["side_med"], s["side_max"], s["side_mean_med"], s["push_med"], s["push_max"],
            s["eps_warn"], s["fr_warn"], s["eps_15"], s["fr_15"], s["t_mean"], m.get("wall_s", "?"), fails))
        if m.get("wall_limited") or m.get("wall_abort"):
            print("|  | 注意: 時間の上限で打ち切り rounds_done=" + str(m.get("rounds_done")) + " | | | | | | | | | | |")


def compare(a, b):
    ea = {e["ep"]: e for e in load(a)["episodes_info"]}
    eb = {e["ep"]: e for e in load(b)["episodes_info"]}
    keys = ["success", "outcome", "frames", "n_search", "depth_mm", "max_push_N", "max_side_N", "off_mm"]
    same = 0
    diff = []
    for ep in sorted(set(ea) | set(eb)):
        if ep not in ea or ep not in eb:
            diff.append((ep, "片方にしかない"))
            continue
        d = [k for k in keys if ea[ep].get(k) != eb[ep].get(k)]
        if d:
            diff.append((ep, ", ".join(k + ": " + str(ea[ep].get(k)) + " / " + str(eb[ep].get(k)) for k in d)))
        else:
            same += 1
    print("成功数: " + str(sum(e["success"] for e in ea.values())) + " / " + str(sum(e["success"] for e in eb.values())))
    print("すべての項目（" + ", ".join(keys) + "）が一致した回: " + str(same) + " / " + str(len(set(ea) | set(eb))))
    for ep, s in diff[:30]:
        print("  ep " + str(ep) + ": " + s)


def sweep(d):
    m = load(d)
    g = collections.defaultdict(list)
    for e in m["episodes_info"]:
        g[(tuple(e["k_used"]), tuple(e.get("d_used") or []))].append(e)
    print(os.path.basename(d) + " adm_rot=" + str(m.get("adm_rot")) + " 条件: offset " + str(m["max_offset_mm"]) + " tilt " + str(m.get("max_tilt_deg")))
    print("| 硬さ kx,ky,kz,krx,kry | 減衰 d,dr | 成功 | 横の力の最大 中央値/最大 | 押す力の最大 中央値/最大 | f_warn 超えの回 | 15 N 超えの回 | ずれの最大 mm（中央値/最大） | 傾きのずれの最大 度（中央値/最大） | 1 回の平均 秒 | 失敗 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted(g, key=lambda x: x[0]):
        eps = g[k]
        s = stats(eps)
        am = np.array([e["adm_max_mm"] for e in eps])
        ad = np.array([e["adm_max_deg"] for e in eps])
        fails = ", ".join(a + " " + str(v) for a, v in s["fails"].most_common()) or "なし"
        print("| %s | %s | %d/%d | %.1f / %.1f | %.1f / %.1f | %d | %d | %.2f / %.2f | %.2f / %.2f | %.1f | %s |" % (
            ",".join("%g" % x for x in k[0]), ",".join("%g" % x for x in k[1]), s["ok"], s["n"], s["side_med"], s["side_max"],
            s["push_med"], s["push_max"], s["eps_warn"], s["eps_15"], np.median(am), am.max(), np.median(ad), ad.max(), s["t_mean"], fails))


def torque(d):
    """先端まわりのトルク（雑音なし）が、横の力に比例して大きくならないことを確かめる。
    手首のトルクの基準点の扱いが正しければ、手首まわりのトルクの傾き（てこの長さ）は約 0.2 m、先端まわりは数 mm になる。"""
    fs, tw, tt = [], [], []
    for f in sorted(glob.glob(os.path.join(d, "ep_*", "data.npz"))):
        z = np.load(f)
        ft = z["f_true"]
        m = np.linalg.norm(ft[:, :3], axis=1) > 2.0
        fs.append(ft[m, :2])
        tw.append(ft[m, 3:5])
        tt.append(z["tau_tip_true"][m, :2])
    fs, tw, tt = np.concatenate(fs), np.concatenate(tw), np.concatenate(tt)
    # トルク x は力 y に、トルク y は力 x に比例する（てこが鉛直のとき）
    for nm, t in (("手首まわり", tw), ("先端まわり", tt)):
        lx = np.linalg.lstsq(fs[:, 1:2], t[:, 0], rcond=None)[0][0]
        ly = np.linalg.lstsq(fs[:, 0:1], t[:, 1], rcond=None)[0][0]
        print("%s: 横の力 1 N あたりのトルク Tx/Fy=%.4f m, Ty/Fx=%.4f m, トルクの大きさ 中央値 %.4f N m, 95%% 点 %.4f N m（%d コマ）" % (
            nm, lx, ly, float(np.median(np.linalg.norm(t, axis=1))), float(np.percentile(np.linalg.norm(t, axis=1), 95)), len(t)))


def tilt(d):
    m = load(d)
    eps = m["episodes_info"]
    bins = [(0, 1), (1, 1.75), (1.75, 2.5), (2.5, 3.01)]
    print(os.path.basename(d) + ": x 方向の傾き |lean_x| ごとの成功（爪は ±x の壁にある）")
    for lo, hi in bins:
        sel = [e for e in eps if lo <= abs(e.get("lean_x_deg", 0.0)) < hi]
        if sel:
            print("  |lean_x| %.2f〜%.2f 度: %d/%d 成功, 失敗 %s" % (lo, hi, sum(e["success"] for e in sel), len(sel),
                                                         dict(collections.Counter(fail_kind(e) for e in sel if not e["success"]))))


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"table": lambda: table(rest), "compare": lambda: compare(*rest), "sweep": lambda: [sweep(x) for x in rest],
     "torque": lambda: [torque(x) for x in rest], "tilt": lambda: [tilt(x) for x in rest]}[cmd]()
