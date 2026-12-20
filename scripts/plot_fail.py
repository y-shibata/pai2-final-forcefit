import numpy as np, json, os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = os.path.expanduser("~/isaac_ws/ur3e_force_vla/out/20261122_act")
ep = int(sys.argv[1]); out = sys.argv[2]
runs = [("expert (scripted)", "base_expert", "tab:green"), ("ACT with force", "eval_force", "tab:red"), ("ACT without force", "eval_noforce", "tab:blue")]
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for name, n, col in runs:
    p = f"{B}/{n}/ep_{ep:04d}"; d = np.load(p + "/data.npz"); i = json.load(open(p + "/info.json"))
    t = np.arange(len(d["tcp"])) / 20; push = -d["wrench"][:, 2]; xy = d["tcp_rel"][:, :2] * 1000
    c = np.where((push[:-1] > 3) & (push[1:] > 3))[0]; t0 = c[0] if len(c) else 0
    lab = f"{name}: {'success' if i['success'] else 'FAIL'}, max {i['max_push_N']:.0f} N"
    k = np.convolve(push, np.ones(5) / 5, mode="same")
    ax[0].plot(t, k, color=col, label=lab)
    ax[1].plot(t, (d["tcp"][t0, 2] - d["action"][:, 2]) * 1000, color=col, label=name)
    ax[2].plot(xy[:, 0], xy[:, 1], color=col, lw=1, label=name)
    hole = -np.array([i["off_x_mm"], i["off_y_mm"]])
ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("push-back force [N] (0.25 s average)"); ax[0].legend(fontsize=9); ax[0].grid()
ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("commanded depth below contact height [mm]"); ax[1].set_ylim(-5, 30); ax[1].legend(fontsize=9); ax[1].grid()
ax[2].plot(0, 0, "ko", label="start"); ax[2].plot(hole[0], hole[1], "r+", ms=18, mew=2, label="hole center")
ax[2].add_patch(plt.Circle(hole, 0.5, fill=False, ls="--", color="gray")); ax[2].set_aspect("equal"); ax[2].set_xlabel("x from start [mm]"); ax[2].set_ylabel("y from start [mm]"); ax[2].legend(fontsize=9); ax[2].grid()
fig.suptitle(f"same condition (seed 301, episode {ep}, start offset {i['off_mm']:.1f} mm)"); fig.tight_layout(); fig.savefig(out, dpi=90)
