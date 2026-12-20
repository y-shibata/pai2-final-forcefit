"""UR3e + Robotiq 2F-85 で、位置指令（差分 IK）だけを使ってペグを穴に入れる台本どおりの動作。
手首の力を記録し、画像とグラフを保存する。学習は使わない（物理と力の読み取りの確認用）。"""
import argparse, os
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--usd", required=True)
p.add_argument("--out", required=True)
p.add_argument("--tag", default="run")
p.add_argument("--offset_mm", type=float, default=0.0, help="穴の中心からわざとずらす量 (x 方向)")
p.add_argument("--speed", type=float, default=0.01, help="下降の速さ m/s")
p.add_argument("--force_stop", type=float, default=25.0, help="この力を超えたら下降を止める N")
p.add_argument("--arm_kp", type=float, default=800.0)
p.add_argument("--arm_kd", type=float, default=60.0)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args(); args.enable_cameras = True; args.headless = True
app = AppLauncher(args).app

import numpy as np
import torch
from PIL import Image
from pxr import Usd, UsdGeom
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, PhysxCfg
from isaaclab.sim.spawners.materials import RigidBodyMaterialCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.direct.factory.factory_tasks_cfg import PegInsert

HOLE_XY = (0.30, 0.0)
TABLE_H = 0.10
task = PegInsert()
PEG_LEN = task.held_asset_cfg.height          # 0.050
HOLE_H = task.fixed_asset_cfg.height          # 0.025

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
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, max_depenetration_velocity=5.0),  # 実機の UR は重力を内部で打ち消すので、腕の重力は切る
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=192, solver_velocity_iteration_count=1),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0)),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={
        "shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.5708, "elbow_joint": 1.5708,
        "wrist_1_joint": -1.5708, "wrist_2_joint": -1.5708, "wrist_3_joint": 0.0,
        "finger_joint": 0.0, ".*_inner_finger_joint": 0.0, ".*_inner_finger_knuckle_joint": 0.0, ".*_outer_.*_joint": 0.0}),
    actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=["shoulder_.*", "elbow_joint", "wrist_.*"], stiffness=args.arm_kp, damping=args.arm_kd),
        "gripper_drive": ImplicitActuatorCfg(joint_names_expr=["finger_joint"], effort_limit_sim=10.0, velocity_limit_sim=1.0, stiffness=11.25, damping=0.1),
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
cam = Camera(CameraCfg(prim_path="/World/cam", width=1280, height=720, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0)))
sim.reset()
dev = sim.device
dt = sim.get_physics_dt()
cam.set_world_poses_from_view(torch.tensor([[0.50, -0.20, 0.27]], device=dev), torch.tensor([[HOLE_XY[0], 0.0, TABLE_H + 0.06]], device=dev))

names = robot.body_names
ee = names.index("base_link_0"); w3 = names.index("wrist_3_link")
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
        print(f"[P] {prim.GetName()} local bbox min={tuple(round(v,4) for v in mn)} max={tuple(round(v,4) for v in mx)}", flush=True)

ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"), num_envs=1, device=dev)
target = robot.data.default_joint_pos.clone()
log = {"t": [], "phase": [], "fx": [], "fy": [], "fz": [], "tcp_z": [], "peg_z": [], "finger": []}
state = {"t": 0.0, "base": torch.zeros(3, device=dev), "peg_hold": None}

def wrench_w():
    w = robot.data.body_incoming_joint_wrench_b[0, w3]
    return quat_apply(robot.data.body_quat_w[0, w3], w[:3])

def step(phase, des_pos=None, des_quat=None):
    if des_pos is not None:
        ik.set_command(torch.cat([des_pos, des_quat]).unsqueeze(0))
        jac = robot.root_physx_view.get_jacobians()[:, ee - 1, :, :6]
        q = ik.compute(robot.data.body_pos_w[:, ee], robot.data.body_quat_w[:, ee], jac, robot.data.joint_pos[:, :6])
        target[:, :6] = q
    if state["peg_hold"] is not None:
        peg.write_root_pose_to_sim(state["peg_hold"]); peg.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    robot.set_joint_position_target(target); robot.write_data_to_sim()
    sim.step(); robot.update(dt); peg.update(dt); hole.update(dt)
    state["t"] += dt
    f = wrench_w() - state["base"]
    log["t"].append(state["t"]); log["phase"].append(phase)
    log["fx"].append(float(f[0])); log["fy"].append(float(f[1])); log["fz"].append(float(f[2]))
    log["tcp_z"].append(float(tcp()[2])); log["peg_z"].append(float(peg.data.root_pos_w[0, 2])); log["finger"].append(float(robot.data.joint_pos[0, fj]))

geo = {"a_local": None, "depth": 0.1}
def approach():
    return quat_apply(robot.data.body_quat_w[0, ee], geo["a_local"])
def tcp():
    if geo["a_local"] is None:
        return robot.data.body_pos_w[0, ee]
    return robot.data.body_pos_w[0, ee] + approach() * geo["depth"]
def measure_geometry():
    bp = robot.data.body_pos_w[0, ee]; bq = robot.data.body_quat_w[0, ee]
    if geo["a_local"] is None:
        best = None
        for k in range(3):
            for s in (1.0, -1.0):
                e = torch.zeros(3, device=dev); e[k] = s
                z = float(quat_apply(bq, e)[2])
                if best is None or z < best[0]:
                    best = (z, e)
        geo["a_local"] = best[1]
        print(f"[P] approach axis in gripper base frame = {best[1].tolist()} (world z comp {best[0]:.3f})", flush=True)
    a = approach(); dmax = 0.0
    for n, c in corners.items():
        i = names.index(n)
        w = robot.data.body_pos_w[0, i] + quat_apply(robot.data.body_quat_w[0, i].repeat(8, 1), c)
        dmax = max(dmax, float(((w - bp) @ a).max()))
    geo["depth"] = dmax - 0.012
    dd = geo["depth"] * 1000
    print(f"[P] fingertip end is {dmax*1000:.1f} mm from gripper base; TCP depth = {dd:.1f} mm", flush=True)

os.makedirs(args.out, exist_ok=True)
def shot(name):
    cam.update(dt)
    for _ in range(2):
        sim.render(); cam.update(dt)
    img = cam.data.output["rgb"][0, ..., :3].cpu().numpy()
    path = os.path.join(args.out, f"{args.tag}_{name}.png"); Image.fromarray(img).save(path)
    print(f"[P] saved {path} mean={img.mean():.1f}", flush=True)

# 0) 落ち着かせる → グリッパーを途中まで閉じる
for _ in range(120): step(0)
target[:, fj] = 0.55
for _ in range(150): step(0)
measure_geometry()
q_down = robot.data.body_quat_w[0, ee].clone()
a0 = approach()
print(f"[P] approach dir world = {a0.cpu().numpy().round(3).tolist()}, tcp now = {tcp().cpu().numpy().round(4).tolist()}", flush=True)

# 1) 穴の真上へ移動（TCP = ペグの上端から 5 mm 下。ペグの下端は穴の上面から 20 mm 上）
hole_top = TABLE_H + HOLE_H
tcp_start = torch.tensor([HOLE_XY[0] + args.offset_mm / 1000.0, HOLE_XY[1], hole_top + 0.020 + PEG_LEN - 0.005], device=dev)
def base_for(tcp_pos):
    return tcp_pos - quat_apply(q_down, geo["a_local"]) * geo["depth"]
p0 = robot.data.body_pos_w[0, ee].clone(); p1 = base_for(tcp_start)
for i in range(300):
    s = min(1.0, (i + 1) / 240.0)
    step(1, p0 + (p1 - p0) * s, q_down)
print(f"[P] at pre-insert: tcp = {tcp().cpu().numpy().round(4).tolist()} (target {tcp_start.cpu().numpy().round(4).tolist()})", flush=True)

# 2) ペグを指の間に置いて、つかむ
def peg_pose_at_tcp():
    t = tcp(); pose = torch.zeros(1, 7, device=dev)
    pose[0, :3] = t + torch.tensor([0.0, 0.0, 0.005 - PEG_LEN], device=dev); pose[0, 3] = 1.0
    return pose
state["peg_hold"] = peg_pose_at_tcp()
for _ in range(20): step(2, p1, q_down)
shot("1_peg_placed")
target[:, fj] = 0.80
for _ in range(200): step(2, p1, q_down)
state["peg_hold"] = None
z_before = float(peg.data.root_pos_w[0, 2])
for _ in range(90): step(2, p1, q_down)
z_after = float(peg.data.root_pos_w[0, 2])
print(f"[P] grasp: finger_joint={float(robot.data.joint_pos[0, fj]):.3f} rad, peg slip after release = {(z_before - z_after)*1000:.2f} mm", flush=True)
peg_xy_err = (peg.data.root_pos_w[0, :2] - torch.tensor(HOLE_XY, device=dev)).cpu().numpy() * 1000
print(f"[P] peg bottom above hole top = {(z_after - hole_top)*1000:.1f} mm, xy offset from hole = {peg_xy_err.round(2).tolist()} mm", flush=True)
base_samples = torch.stack([wrench_w() for _ in range(1)])
acc = torch.zeros(3, device=dev)
for _ in range(30):
    step(2, p1, q_down); acc += wrench_w()
state["base"] = acc / 30
bb = state["base"].cpu().numpy().round(2).tolist()
print(f"[P] force baseline (world, N) = {bb}", flush=True)
shot("2_grasped")

# 3) 下降（位置指令）。力が上限を超えたら止める
travel = 0.020 + HOLE_H + 0.003
n = int(travel / args.speed / dt)
stopped = None; mid_done = False
for i in range(n):
    z = tcp_start[2] - args.speed * dt * (i + 1)
    des = base_for(torch.tensor([tcp_start[0], tcp_start[1], z], device=dev))
    step(3, des, q_down)
    fmag = (log["fx"][-1] ** 2 + log["fy"][-1] ** 2 + log["fz"][-1] ** 2) ** 0.5
    if not mid_done and float(peg.data.root_pos_w[0, 2]) < hole_top - 0.008:
        shot("3_inserting"); mid_done = True
    if fmag > args.force_stop:
        stopped = (i, fmag); break
hold = base_for(tcp())
for _ in range(90): step(4, des, q_down)
shot("4_final")

peg_z = float(peg.data.root_pos_w[0, 2]); depth = hole_top - peg_z
fz = np.array(log["fz"]); ph = np.array(log["phase"])
d = ph == 3
print(f"[P] result: inserted depth = {depth*1000:.1f} mm of {HOLE_H*1000:.0f} mm, peg bottom z = {peg_z:.4f}, stopped_by_force = {stopped}", flush=True)
fxy = np.sqrt(np.array(log["fx"])[d] ** 2 + np.array(log["fy"])[d] ** 2).max()
print(f"[P] force during descent (world N): Fz min={fz[d].min():.2f} max={fz[d].max():.2f}; |Fxy| max={fxy:.2f}", flush=True)
print(f"[P] force at hold: Fz mean={fz[ph == 4].mean():.2f}", flush=True)
print(f"[P] SUCCESS={depth > HOLE_H - 0.002}", flush=True)
np.savez(os.path.join(args.out, f"{args.tag}_log.npz"), **{k: np.array(v) for k, v in log.items()})
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array(log["t"]); m = ph >= 3
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(t[m], np.array(log["fx"])[m], label="Fx"); ax[0].plot(t[m], np.array(log["fy"])[m], label="Fy"); ax[0].plot(t[m], fz[m], label="Fz")
    ax[0].set_ylabel("wrist force [N] (baseline removed)"); ax[0].legend(); ax[0].grid(True)
    ax[1].plot(t[m], (np.array(log["peg_z"])[m] - hole_top) * 1000, label="peg bottom - hole top")
    ax[1].axhline(-HOLE_H * 1000, color="gray", ls="--", label="hole bottom")
    ax[1].set_ylabel("height [mm]"); ax[1].set_xlabel("time [s]"); ax[1].legend(); ax[1].grid(True)
    fig.suptitle(f"UR3e + 2F-85 scripted peg insertion (offset {args.offset_mm} mm, position control)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, f"{args.tag}_force.png"), dpi=110)
    print("[P] saved force plot", flush=True)
except Exception as e:
    print("[P] plot failed:", e, flush=True)
app.close()
