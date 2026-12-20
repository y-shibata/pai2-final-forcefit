"""UR3e の公式モデルを読み込み、グリッパーの切り替え候補・関節・リンクを調べて画像を保存する。"""
import argparse, os
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--robot", default="ur3e")
p.add_argument("--gripper", default=None)
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
args.headless = True
app = AppLauncher(args).app

import torch
from PIL import Image
from pxr import Usd
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

usd = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/{args.robot}/{args.robot}.usd"
print(f"[INS] usd: {usd}", flush=True)
st = Usd.Stage.Open(usd)
dp = st.GetDefaultPrim()
vs = dp.GetVariantSets()
for n in vs.GetNames():
    print(f"[INS] variant set {n}: {vs.GetVariantSet(n).GetVariantNames()} (now: {vs.GetVariantSet(n).GetVariantSelection()})", flush=True)
if not vs.GetNames():
    print("[INS] variant set: none", flush=True)

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 120, device=args.device))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.9)).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))
spawn = sim_utils.UsdFileCfg(
    usd_path=usd,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
    articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False),
)
if args.gripper:
    spawn.variants = {"Gripper": args.gripper}
cfg = ArticulationCfg(
    prim_path="/World/Robot",
    spawn=spawn,
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.0),
        joint_pos={"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.5708, "elbow_joint": 1.5708,
                   "wrist_1_joint": -1.5708, "wrist_2_joint": -1.5708, "wrist_3_joint": 0.0},
    ),
    actuators={"all": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=400.0, damping=40.0)},
)
robot = Articulation(cfg)
cam = Camera(CameraCfg(prim_path="/World/cam", width=1280, height=720, data_types=["rgb"],
                       spawn=sim_utils.PinholeCameraCfg(focal_length=24.0)))
sim.reset()
eye = torch.tensor([[0.9, 0.9, 0.7]], device=sim.device)
tgt = torch.tensor([[0.0, 0.0, 0.3]], device=sim.device)
cam.set_world_poses_from_view(eye, tgt)
print(f"[INS] joints ({robot.num_joints}): {robot.joint_names}", flush=True)
print(f"[INS] bodies ({robot.num_bodies}): {robot.body_names}", flush=True)
lim = robot.data.soft_joint_pos_limits[0].cpu().numpy().round(2).tolist()
print(f"[INS] joint limits: {lim}", flush=True)
os.makedirs(args.out, exist_ok=True)
tag = args.robot + "_" + (args.gripper or "nogripper")
target = robot.data.default_joint_pos.clone()
for i in range(241):
    if i == 120:
        target[:, 0] += 0.6
        target[:, 2] -= 0.5
    robot.set_joint_position_target(target)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim.get_physics_dt())
    cam.update(sim.get_physics_dt())
    if i in (60, 119, 240):
        img = cam.data.output["rgb"][0, ..., :3].cpu().numpy()
        path = os.path.join(args.out, f"{tag}_step{i:04d}.png")
        Image.fromarray(img).save(path)
        print(f"[INS] saved {path} mean={img.mean():.1f}", flush=True)
ee = robot.data.body_pos_w[0, -1].cpu().numpy().round(3).tolist()
print(f"[INS] last body pos: {ee}", flush=True)
print(f"[INS] joint pos: {robot.data.joint_pos[0].cpu().numpy().round(3).tolist()}", flush=True)
app.close()
