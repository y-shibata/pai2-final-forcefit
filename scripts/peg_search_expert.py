"""UR3e + Robotiq 2F-85 のペグ挿入: 決めた手順（お手本役）の評価。

手順 = 位置指令で下ろす → 力で接触を検知 → 軽く押し当てたまま渦巻き状に探す → 力が抜けたら再び下ろす。
穴の正確な位置は使わない（使うのは手先の位置と手首の力だけ）。
--mode search : 上の手順 / --mode blind : 探さずに下ろすだけ（比較用）
"""
import argparse
import math
import os

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--usd", required=True)
p.add_argument("--out", required=True)
p.add_argument("--tag", default="eval")
p.add_argument("--mode", choices=["search", "blind"], default="search")
p.add_argument("--episodes", type=int, default=20)
p.add_argument("--max_offset_mm", type=float, default=3.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--speed", type=float, default=0.01)
p.add_argument("--arm_kp", type=float, default=400.0)
p.add_argument("--arm_kd", type=float, default=40.0)
p.add_argument("--grip_kp", type=float, default=60.0, help="指の駆動の硬さ（大きいほど強くつかむ）")
p.add_argument("--admit", type=float, default=0.0005, help="横の力を逃がす速さ m/(N s)")
p.add_argument("--shots_episode", type=int, default=0, help="画像を撮るエピソード番号")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
args.headless = True
app = AppLauncher(args).app

import numpy as np
import torch
from PIL import Image
from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialCfg
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.direct.factory.factory_tasks_cfg import PegInsert

HOLE_XY = (0.30, 0.0)
TABLE_H = 0.10
task = PegInsert()
PEG_LEN = task.held_asset_cfg.height
HOLE_H = task.fixed_asset_cfg.height
HOLE_TOP = TABLE_H + HOLE_H
GRIP_BELOW_TOP = 0.005  # TCP はペグの上端から 5 mm 下

# 手順のしきい値
F_CONTACT = 3.0      # N  これ以上押し返されたら「当たった」
F_RELEASE = 1.0      # N  これ未満に抜けたら「穴に落ちた」
PRESS = 0.0008       # m  探す間、当たった高さからこれだけ下を指令（軽く押し当てる）
SPIRAL_PITCH = 0.0005
SPIRAL_SPEED = 0.004
SPIRAL_RMAX = 0.0045
F_EMA = 0.2
F_SLOW = 5.0         # N  穴の中で押し返しがこの値に近づくほど下降を遅くする
STALL_S = 4.0        # s  穴の中でこれだけ進まなければ失敗
# ペグの下端が穴の上面より 3 mm 以上入ったとみなす TCP の高さ（つかみ位置から計算。穴の正確な位置は使わない）
TCP_Z_INHOLE = None

sim = sim_utils.SimulationContext(SimulationCfg(
    dt=1 / 120, device=args.device, gravity=(0.0, 0.0, -9.81),
    physx=PhysxCfg(solver_type=1, max_position_iteration_count=192, max_velocity_iteration_count=1,
                   bounce_threshold_velocity=0.2, friction_offset_threshold=0.01, friction_correlation_distance=0.00625,
                   gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**23, gpu_collision_stack_size=2**28,
                   gpu_max_num_partitions=1),
    physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=2500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))
tb = sim_utils.CuboidCfg(size=(0.25, 0.25, TABLE_H), collision_props=sim_utils.CollisionPropertiesCfg(),
                         visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.42)))
tb.func("/World/table", tb, translation=(HOLE_XY[0], HOLE_XY[1], TABLE_H / 2))

robot = Articulation(ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=args.usd,
        # 実機の UR は重力を内部で打ち消すので、腕の重力は切る
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=192, solver_velocity_iteration_count=1),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0)),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={
        "shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.5708, "elbow_joint": 1.5708,
        "wrist_1_joint": -1.5708, "wrist_2_joint": -1.5708, "wrist_3_joint": 0.0,
        "finger_joint": 0.0, ".*_inner_finger_joint": 0.0, ".*_inner_finger_knuckle_joint": 0.0, ".*_outer_.*_joint": 0.0}),
    actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=["shoulder_.*", "elbow_joint", "wrist_.*"], stiffness=args.arm_kp, damping=args.arm_kd),
        "gripper_drive": ImplicitActuatorCfg(joint_names_expr=["finger_joint"], effort_limit_sim=10.0, velocity_limit_sim=1.0, stiffness=args.grip_kp, damping=0.5),
        "gripper_finger": ImplicitActuatorCfg(joint_names_expr=[".*_inner_finger_joint"], effort_limit_sim=1.0, velocity_limit_sim=1.0, stiffness=0.2, damping=0.001),
        "gripper_passive": ImplicitActuatorCfg(joint_names_expr=[".*_inner_finger_knuckle_joint", "right_outer_knuckle_joint"], effort_limit_sim=1.0, velocity_limit_sim=1.0, stiffness=0.0, damping=0.0),
    }))
hole_cfg = task.fixed_asset.replace(prim_path="/World/FixedAsset")
hole_cfg.init_state.pos = (HOLE_XY[0], HOLE_XY[1], TABLE_H)
hole = Articulation(hole_cfg)
peg_cfg = task.held_asset.replace(prim_path="/World/HeldAsset")
peg_cfg.spawn.rigid_props.disable_gravity = False
peg_cfg.init_state.pos = (HOLE_XY[0] + 0.08, 0.08, TABLE_H + 0.001)
peg = Articulation(peg_cfg)
cam = Camera(CameraCfg(prim_path="/World/cam", width=1280, height=720, data_types=["rgb"],
                       spawn=sim_utils.PinholeCameraCfg(focal_length=24.0)))
sim.reset()
dev = sim.device
dt = sim.get_physics_dt()
cam.set_world_poses_from_view(torch.tensor([[0.47, -0.17, 0.24]], device=dev),
                              torch.tensor([[HOLE_XY[0], 0.0, TABLE_H + 0.05]], device=dev))

names = robot.body_names
ee = names.index("base_link_0")
w3 = names.index("wrist_3_link")
fj = robot.joint_names.index("finger_joint")
stage = sim_utils.SimulationContext.instance().stage
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
corners = {}
for prim in stage.Traverse():
    if prim.GetName() in ("left_inner_finger", "right_inner_finger") and str(prim.GetPath()).startswith("/World/Robot"):
        r = bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()
        mn, mx = r.GetMin(), r.GetMax()
        c = [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])]
        corners[prim.GetName()] = torch.tensor(c, dtype=torch.float32, device=dev)

ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
                              num_envs=1, device=dev)
target = robot.data.default_joint_pos.clone()
S = {"base": torch.zeros(3, device=dev), "peg_hold": None, "a_local": None, "depth": 0.15, "q_down": None}


def approach():
    return quat_apply(robot.data.body_quat_w[0, ee], S["a_local"])


def tcp():
    return robot.data.body_pos_w[0, ee] + approach() * S["depth"]


def base_for(tcp_pos):
    return tcp_pos - quat_apply(S["q_down"], S["a_local"]) * S["depth"]


def force_w():
    w = robot.data.body_incoming_joint_wrench_b[0, w3]
    return quat_apply(robot.data.body_quat_w[0, w3], w[:3]) - S["base"]


def step(tcp_des=None):
    if tcp_des is not None:
        ik.set_command(torch.cat([base_for(tcp_des), S["q_down"]]).unsqueeze(0))
        jac = robot.root_physx_view.get_jacobians()[:, ee - 1, :, :6]
        target[:, :6] = ik.compute(robot.data.body_pos_w[:, ee], robot.data.body_quat_w[:, ee], jac, robot.data.joint_pos[:, :6])
    if S["peg_hold"] is not None:
        peg.write_root_pose_to_sim(S["peg_hold"])
        peg.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    robot.set_joint_position_target(target)
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(dt)
    peg.update(dt)
    hole.update(dt)


def shot(name):
    for _ in range(3):
        sim.render()
        cam.update(dt)
    img = cam.data.output["rgb"][0, ..., :3].cpu().numpy()
    path = os.path.join(args.out, f"{args.tag}_{name}.png")
    Image.fromarray(img).save(path)
    print(f"[E] saved {path} mean={img.mean():.1f}", flush=True)


os.makedirs(args.out, exist_ok=True)

# --- 初期化: 落ち着かせ、指を途中まで閉じ、手先の寸法を測る ---
for _ in range(120):
    step()
target[:, fj] = 0.55
for _ in range(150):
    step()
bq = robot.data.body_quat_w[0, ee]
best = None
for k in range(3):
    for s in (1.0, -1.0):
        e = torch.zeros(3, device=dev)
        e[k] = s
        z = float(quat_apply(bq, e)[2])
        if best is None or z < best[0]:
            best = (z, e)
S["a_local"] = best[1]
bp = robot.data.body_pos_w[0, ee]
dmax = 0.0
for n, c in corners.items():
    i = names.index(n)
    w = robot.data.body_pos_w[0, i] + quat_apply(robot.data.body_quat_w[0, i].repeat(8, 1), c)
    dmax = max(dmax, float(((w - bp) @ approach()).max()))
S["depth"] = dmax - 0.012
S["q_down"] = robot.data.body_quat_w[0, ee].clone()

TCP_Z0 = HOLE_TOP + 0.020 + PEG_LEN - GRIP_BELOW_TOP        # 開始時の TCP の高さ（ペグ下端が穴の上面 +20 mm）
TCP_Z_END = TABLE_H + PEG_LEN - GRIP_BELOW_TOP + 0.0005     # 底に着く高さ（+0.5 mm）
nominal = torch.tensor([HOLE_XY[0], HOLE_XY[1], TCP_Z0], device=dev)
TCP_Z_INHOLE = HOLE_TOP - 0.003 + PEG_LEN - GRIP_BELOW_TOP
p0 = tcp().clone()
for i in range(300):
    s = min(1.0, (i + 1) / 240.0)
    step(p0 + (nominal - p0) * s)
home_joint_pos = robot.data.joint_pos.clone()
print(f"[E] ready: tcp={tcp().cpu().numpy().round(4).tolist()} depth={S['depth']*1000:.1f} mm kp={args.arm_kp}", flush=True)

rng = np.random.default_rng(args.seed)
results = []
for ep in range(args.episodes):
    do_shot = ep == args.shots_episode
    # --- リセット ---
    S["peg_hold"] = None
    S["base"] = torch.zeros(3, device=dev)
    robot.write_joint_state_to_sim(home_joint_pos, torch.zeros_like(home_joint_pos))
    target[:] = home_joint_pos
    target[:, fj] = 0.55
    rr = args.max_offset_mm / 1000.0 * math.sqrt(rng.random())
    th = 2 * math.pi * rng.random()
    off = torch.tensor([rr * math.cos(th), rr * math.sin(th), 0.0], device=dev)
    start = nominal + off
    park = torch.zeros(1, 7, device=dev)
    park[0, :3] = torch.tensor([HOLE_XY[0] + 0.08, 0.08, TABLE_H + 0.03], device=dev)
    park[0, 3] = 1.0
    peg.write_root_pose_to_sim(park)
    peg.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    for _ in range(90):
        step(start)
    # --- つかむ ---
    pose = torch.zeros(1, 7, device=dev)
    pose[0, :3] = tcp() + torch.tensor([0.0, 0.0, GRIP_BELOW_TOP - PEG_LEN], device=dev)
    pose[0, 3] = 1.0
    S["peg_hold"] = pose
    target[:, fj] = 0.80
    for _ in range(200):
        step(start)
    S["peg_hold"] = None
    for _ in range(60):
        step(start)
    acc = torch.zeros(3, device=dev)
    for _ in range(30):
        step(start)
        acc += force_w()
    S["base"] = acc / 30
    if do_shot:
        shot("1_start")

    # --- 手順の実行 ---
    cmd = start.clone()
    phase = "descend"
    fz_f = 0.0
    theta = 0.0
    center = None
    z_contact = None
    z_best = 0.0
    t_best = 0.0
    n_search = 0
    t = 0.0
    tr = {"t": [], "fx": [], "fy": [], "fz": [], "tcp_x": [], "tcp_y": [], "tcp_z": [], "cmd_x": [], "cmd_y": [], "cmd_z": [], "phase": [], "peg_z": []}
    outcome = "timeout"
    shot_search = False
    for it in range(int(20.0 / dt)):
        f = force_w()
        fz_f = (1 - F_EMA) * fz_f + F_EMA * float(f[2])
        push = -fz_f  # 押し返される力（上向きが正）
        tz = float(tcp()[2])
        fxy_ext = -f[:2]  # 外から手先にかかる横の力
        if phase == "descend":
            cmd[2] -= args.speed * dt
            if push > F_CONTACT:
                if tz > TCP_Z_INHOLE:
                    if args.mode == "search":
                        phase = "search"
                        n_search += 1
                        center = cmd[:2].clone()
                        z_contact = tz
                        theta = 0.0
                        cmd[2] = z_contact - PRESS
                else:
                    phase = "insert"
                    z_best = tz
                    t_best = t
            if cmd[2] < TCP_Z_END - 0.003:
                outcome = "end_of_travel"
                break
        elif phase == "search":
            rad = SPIRAL_PITCH * theta / (2 * math.pi)
            theta += SPIRAL_SPEED * dt / max(rad, 0.0002)
            cmd[0] = center[0] + rad * math.cos(theta)
            cmd[1] = center[1] + rad * math.sin(theta)
            if do_shot and not shot_search and rad > 0.001:
                shot("2_searching")
                shot_search = True
            if push < F_RELEASE or tz < z_contact - 0.0015:
                phase = "insert"
                cmd[:2] = tcp()[:2].clone()
                cmd[2] = tz
                z_best = tz
                t_best = t
            elif rad > SPIRAL_RMAX:
                outcome = "search_failed"
                break
        elif phase == "insert":
            # 穴の中: 横の力を逃がしながら、押し返しが強いほどゆっくり下ろす
            cmd[:2] += args.admit * fxy_ext * dt
            cmd[2] -= args.speed * dt * max(0.0, 1.0 - push / F_SLOW)
            cmd[2] = max(float(cmd[2]), tz - 0.0015)
            if tz < z_best - 0.0003:
                z_best = tz
                t_best = t
            if tz < TCP_Z_END + 0.0015:
                outcome = "bottom"
                break
            if t - t_best > STALL_S:
                outcome = "stalled"
                break
        step(cmd)
        t += dt
        tc = tcp()
        tr["t"].append(t); tr["fx"].append(float(f[0])); tr["fy"].append(float(f[1])); tr["fz"].append(float(f[2]))
        tr["tcp_x"].append(float(tc[0])); tr["tcp_y"].append(float(tc[1])); tr["tcp_z"].append(float(tc[2]))
        tr["cmd_x"].append(float(cmd[0])); tr["cmd_y"].append(float(cmd[1])); tr["cmd_z"].append(float(cmd[2]))
        tr["phase"].append({"descend": 0, "search": 1, "insert": 2}[phase]); tr["peg_z"].append(float(peg.data.root_pos_w[0, 2]))
    for _ in range(30):
        step(cmd)
    depth = HOLE_TOP - float(peg.data.root_pos_w[0, 2])
    success = depth > HOLE_H - 0.002
    fz = np.array(tr["fz"])
    res = {"ep": ep, "off_mm": rr * 1000, "success": bool(success), "depth_mm": depth * 1000, "outcome": outcome,
           "time_s": t, "n_search": n_search, "max_push_N": float(-fz.min()) if len(fz) else 0.0}
    results.append(res)
    print(f"[E] ep {ep:02d} off={res['off_mm']:.2f}mm success={success} depth={res['depth_mm']:.1f}mm "
          f"outcome={outcome} time={t:.1f}s searches={n_search} max_push={res['max_push_N']:.1f}N", flush=True)
    if do_shot:
        shot("3_end")
        np.savez(os.path.join(args.out, f"{args.tag}_ep{ep}_trace.npz"), **{k: np.array(v) for k, v in tr.items()})
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            tt = np.array(tr["t"])
            fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
            ax[0].plot(tt, tr["fx"], label="Fx"); ax[0].plot(tt, tr["fy"], label="Fy"); ax[0].plot(tt, fz, label="Fz")
            ph = np.array(tr["phase"])
            ax[0].fill_between(tt, -12, 3, where=ph == 1, color="orange", alpha=0.15, label="searching")
            ax[0].fill_between(tt, -12, 3, where=ph == 2, color="green", alpha=0.10, label="inserting")
            ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("wrist force [N]"); ax[0].legend(); ax[0].grid(True)
            ax[1].plot(tt, (np.array(tr["peg_z"]) - HOLE_TOP) * 1000)
            ax[1].axhline(-HOLE_H * 1000, color="gray", ls="--")
            ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("peg bottom - hole top [mm]"); ax[1].grid(True)
            ax[2].plot((np.array(tr["tcp_x"]) - HOLE_XY[0]) * 1000, (np.array(tr["tcp_y"]) - HOLE_XY[1]) * 1000, lw=0.8)
            ax[2].plot([0], [0], "r+", ms=14, label="hole center")
            ax[2].plot([(tr["tcp_x"][0] - HOLE_XY[0]) * 1000], [(tr["tcp_y"][0] - HOLE_XY[1]) * 1000], "go", label="start")
            ax[2].set_xlabel("x [mm]"); ax[2].set_ylabel("y [mm]"); ax[2].set_aspect("equal"); ax[2].legend(); ax[2].grid(True)
            fig.suptitle(f"UR3e peg insertion, mode={args.mode}, start offset {res['off_mm']:.2f} mm, success={success}")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out, f"{args.tag}_ep{ep}_plot.png"), dpi=110)
            print("[E] saved plot", flush=True)
        except Exception as ex:  # noqa: BLE001
            print("[E] plot failed:", ex, flush=True)

n_ok = sum(r["success"] for r in results)
print(f"[E] SUMMARY mode={args.mode} episodes={len(results)} success={n_ok} rate={n_ok / len(results):.2f} "
      f"mean_time={np.mean([r['time_s'] for r in results]):.1f}s max_push={max(r['max_push_N'] for r in results):.1f}N", flush=True)
for lo, hi in ((0, 1), (1, 2), (2, 3)):
    sel = [r for r in results if lo <= r["off_mm"] < hi]
    if sel:
        print(f"[E]   offset {lo}-{hi} mm: {sum(r['success'] for r in sel)}/{len(sel)}", flush=True)
import json
with open(os.path.join(args.out, f"{args.tag}_results.json"), "w") as fh:
    json.dump(results, fh, indent=1)
print("[E] DONE", flush=True)
os._exit(0)  # app.close() が終了時に固まるため、結果を書いた後に直接終了する
