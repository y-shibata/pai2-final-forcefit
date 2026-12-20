"""UR3e + Robotiq 2F-85 の組み立てモデルを動かす: 関節の一覧、グリッパーの開閉、手首の力の読み取り、画像の保存。"""
import argparse, os
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--usd", required=True)
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args(); args.enable_cameras = True; args.headless = True
app = AppLauncher(args).app

import torch
from PIL import Image
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import Camera, CameraCfg

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, device=args.device))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=2500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))
cfg = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=args.usd,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1),
    ),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={
        "shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.5708, "elbow_joint": 1.5708,
        "wrist_1_joint": -1.5708, "wrist_2_joint": -1.5708, "wrist_3_joint": 0.0,
        "finger_joint": 0.0, ".*_inner_finger_joint": 0.0, ".*_inner_finger_knuckle_joint": 0.0, ".*_outer_.*_joint": 0.0}),
    actuators={
        "arm": ImplicitActuatorCfg(joint_names_expr=["shoulder_.*", "elbow_joint", "wrist_.*"], stiffness=800.0, damping=60.0),
        "gripper_drive": ImplicitActuatorCfg(joint_names_expr=["finger_joint"], effort_limit_sim=10.0, velocity_limit_sim=1.0, stiffness=11.25, damping=0.1),
        "gripper_finger": ImplicitActuatorCfg(joint_names_expr=[".*_inner_finger_joint"], effort_limit_sim=1.0, velocity_limit_sim=1.0, stiffness=0.2, damping=0.001),
        "gripper_passive": ImplicitActuatorCfg(joint_names_expr=[".*_inner_finger_knuckle_joint", "right_outer_knuckle_joint"], effort_limit_sim=1.0, velocity_limit_sim=1.0, stiffness=0.0, damping=0.0),
    },
)
robot = Articulation(cfg)
cam = Camera(CameraCfg(prim_path="/World/cam", width=1280, height=720, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0)))
sim.reset()
print(f"[T] joints ({robot.num_joints}): {robot.joint_names}", flush=True)
print(f"[T] bodies ({robot.num_bodies}): {robot.body_names}", flush=True)
mass = robot.root_physx_view.get_masses()[0]
w3 = robot.body_names.index("wrist_3_link")
print(f"[T] total mass {float(mass.sum()):.3f} kg, arm(0..w3) {float(mass[: w3 + 1].sum()):.3f} kg, beyond wrist {float(mass[w3 + 1 :].sum()):.3f} kg", flush=True)
fj = robot.joint_names.index("finger_joint")
os.makedirs(args.out, exist_ok=True)
dt = sim.get_physics_dt()
target = robot.data.default_joint_pos.clone()

def shot(name):
    tgt = robot.data.body_pos_w[:, w3].clone()
    eye = tgt + torch.tensor([[0.32, 0.30, 0.16]], device=sim.device)
    cam.set_world_poses_from_view(eye, tgt)
    for _ in range(3):
        sim.step(); robot.update(dt); cam.update(dt)
    img = cam.data.output["rgb"][0, ..., :3].cpu().numpy()
    path = os.path.join(args.out, name)
    Image.fromarray(img).save(path)
    print(f"[T] saved {path} mean={img.mean():.1f}", flush=True)

def report(tag):
    wr = robot.data.body_incoming_joint_wrench_b[0, w3].cpu().numpy().round(2).tolist()
    jp = robot.data.joint_pos[0]
    print(f"[T] {tag}: finger_joint={float(jp[fj]):.3f} rad, wrist_3 wrench(Fx,Fy,Fz,Tx,Ty,Tz)={wr}", flush=True)

for i in range(481):
    if i == 160:
        target[:, fj] = 0.79   # 閉じる
    if i == 320:
        target[:, fj] = 0.0    # 開く
        target[:, 0] += 0.5
    robot.set_joint_position_target(target)
    robot.write_data_to_sim()
    sim.step(); robot.update(dt)
    if i == 150:
        report("open"); shot("ur3e_2f85_1_open.png")
    if i == 310:
        report("closed"); shot("ur3e_2f85_2_closed.png")
    if i == 480:
        report("moved+open"); shot("ur3e_2f85_3_moved.png")
print(f"[T] arm joint pos: {robot.data.joint_pos[0, :6].cpu().numpy().round(3).tolist()}", flush=True)
app.close()
