"""UR3e + Robotiq 2F-85 のペグ挿入を、複数の環境で同時に実行する（peg_rollout.py の並列版）。

条件の決め方（乱数の引き方）は peg_rollout.py と同じなので、同じ --seed なら同じ条件になる。

--controller expert : お手本役（力で探す手順）。--record を付けるとデモとして保存する
--controller blind  : 探さずに下ろすだけ（比較用）
--controller remote : 学習したモデル。policy_server.py と TCP でやり取りする

制御と記録は 20 Hz（物理は 120 Hz）。
モデルに渡すもの: 固定カメラと手首カメラの画像、開始位置から見た手先の位置、指の開き、手首の力とトルク。
モデルが返すもの: 開始位置から見た手先の目標位置。
穴の正確な位置は、お手本役にもモデルにも渡さない。
"""
import argparse
import io
import json
import math
import os
import socket
import struct
import sys
import time

from types import SimpleNamespace

from isaaclab.app import add_launcher_args, launch_simulation

p = argparse.ArgumentParser()
p.add_argument("--usd", required=True)
p.add_argument("--out", required=True)
p.add_argument("--controller", choices=["expert", "blind", "remote", "push"], default="expert")
p.add_argument("--port", type=int, default=5555)
p.add_argument("--episodes", type=int, default=5)
p.add_argument("--max_offset_mm", type=float, default=3.0, help="開始時の手先と穴のずれの上限")
p.add_argument("--hole_range_mm", type=float, default=15.0, help="穴の位置を毎回この範囲で動かす")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--speed", type=float, default=0.01)
p.add_argument("--arm_kp", type=float, default=400.0)
p.add_argument("--arm_kd", type=float, default=40.0)
p.add_argument("--grip_kp", type=float, default=60.0)
p.add_argument("--admit", type=float, default=0.0005)
p.add_argument("--force_noise", type=float, default=0.0, help="力の観測に足す雑音の標準偏差 N")
p.add_argument("--f_ema", type=float, default=0.4, help="お手本役が力にかける平滑化の係数（1 = 平滑化なし）")
p.add_argument("--record", action="store_true", help="画像を含めてデモとして保存する")
p.add_argument("--shots", type=int, default=0, help="最初の N 回について報告用の画像とグラフを保存する")
p.add_argument("--pos_iters", type=int, default=192, help="物理計算の反復回数（Factory の既定は 192）")
p.add_argument("--img_w", type=int, default=320)
p.add_argument("--img_h", type=int, default=240)
p.add_argument("--front_eye", type=float, nargs=3, default=[0.47, -0.17, 0.24], help="固定カメラの位置（環境の原点からの xyz、m）")
p.add_argument("--front_look", type=float, nargs=3, default=[0.30, 0.0, 0.15], help="固定カメラが見る点（環境の原点からの xyz、m）")
p.add_argument("--front_focal", type=float, default=24.0, help="固定カメラの焦点距離（Isaac Lab の設定値、cm）")
p.add_argument("--wrist_pos", type=float, nargs=3, default=[0.07, 0.0, 0.03], help="手首カメラの取り付け位置（リンクからの xyz、m）")
p.add_argument("--wrist_rot", type=float, nargs=4, default=[0.9763, 0.0, -0.2164, 0.0], help="リンクから見た手首カメラの向き（ROS、w x y z）")
p.add_argument("--wrist_focal", type=float, default=12.0, help="手首カメラの焦点距離（Isaac Lab の設定値、cm）")
p.add_argument("--vis_log", action="store_true", default=False, help="受け側の上面が見える割合を毎フレーム記録する")
p.add_argument("--vis_tol_mm", type=float, default=3.0, help="上面が隠れているかを判定するときの距離の許容差 mm")
p.add_argument("--f_limit", type=float, default=12.0, help="制御側の力の上限 N（0 = なし）。超えた分だけ、押し返される向きへ手先を逃がす")
p.add_argument("--f_gain", type=float, default=0.006, help="上限を超えた力 1 N あたりの逃げる速さ m/s")
p.add_argument("--f_tau", type=float, default=0.5, help="上限を下回ったとき、逃げた分を戻す時定数 秒")
p.add_argument("--assist", action="store_true", help="制御側の押し切り: 接触した後に手先が止まり、押す力も弱いままなら、制御側が決まった力で一定時間だけ押す")
p.add_argument("--assist_f", type=float, default=10.0, help="押し切りの力の目安 N（力の上限 f_limit より小さくする）")
p.add_argument("--assist_time", type=float, default=1.5, help="1 回の押し切りの長さ 秒。過ぎたら押すのをやめる")
p.add_argument("--assist_wait", type=float, default=1.0, help="止まったと見なすまでの時間 秒（押し切りの後の待ち時間も同じ）")
p.add_argument("--assist_stroke_mm", type=float, default=3.0, help="1 回の押し切りで指令を下げる量の上限 mm")
p.add_argument("--assist_speed", type=float, default=0.002, help="押し切りで指令を下げる速さ m/s")
p.add_argument("--assist_max", type=int, default=3, help="1 回の作業で押し切りを行う回数の上限")
p.add_argument("--socket_usd", default=os.path.expanduser("~/isaac_ws/ur3e_force_vla/assets/snap_socket/snap_socket.usd"))
p.add_argument("--plug_usd", default=os.path.expanduser("~/isaac_ws/ur3e_force_vla/assets/snap_plug.usda"))
p.add_argument("--f_press", type=float, default=10.0, help="お手本役が押し込むときの力の目安 N")
p.add_argument("--video", action="store_true", help="報告用のカメラで 1 回分の動画（mp4）を保存する")
p.add_argument("--shot_env", type=int, default=0, help="報告用の画像と動画を撮る環境の番号")
p.add_argument("--cutaway", action="store_true", help="説明用: 受け側の手前と左右の壁を見えなくして、爪を映す（当たり判定はそのまま）")
p.add_argument("--cam_close", action="store_true", help="説明用: 報告用のカメラを受け側の正面に寄せる")
p.add_argument("--pull_test", action="store_true", help="終わった後に上へ 6 mm 引き、抜けないかを確かめる")
p.add_argument("--no_latch", action="store_true", help="比較用: 爪を開いたまま固定する（はまらない）")
p.add_argument("--sock_dz_mm", type=float, default=0.0, help="受け側の高さを毎回この範囲で低くする mm（部品の高さのばらつき）")
p.add_argument("--latch_k", type=float, default=4000.0, help="爪のばねの強さ N/m")
p.add_argument("--latch_d", type=float, default=10.0, help="爪のばねの減衰 N s/m")
p.add_argument("--latch_pre", type=float, default=0.00075, help="爪のばねの予圧（縮めてある量）m")
p.add_argument("--num_envs", type=int, default=25, help="同時に動かす環境の数")
p.add_argument("--env_spacing", type=float, default=10.0, help="環境の間隔 m（隣がカメラに写らない距離にする）")
p.add_argument("--physics", choices=["ovphysx", "isaacsim_physx"], default="ovphysx")
add_launcher_args(p)
args = p.parse_args()
if args.vis_log and args.cutaway:
    p.error("--vis_log と --cutaway は併用できません。非表示の壁も上面の判定に含まれます")
if not all(math.isfinite(f) and f > 0 for f in (args.front_focal, args.wrist_focal)):
    p.error("--front_focal と --wrist_focal は正の有限値を指定してください")
if not all(math.isfinite(x) for x in args.front_eye + args.front_look + args.wrist_pos):
    p.error("カメラの位置と見る点には有限値を指定してください")
if args.front_eye == args.front_look:
    p.error("--front_eye と --front_look には異なる位置を指定してください")
if not math.isfinite(args.vis_tol_mm) or args.vis_tol_mm < 0:
    p.error("--vis_tol_mm は 0 以上の有限値を指定してください")
wrist_norm = math.hypot(*args.wrist_rot)
if not 1 - 1e-3 <= wrist_norm <= 1 + 1e-3:
    p.error("--wrist_rot の四元数の長さは 1 ± 0.001 の範囲で指定してください")
# 既定の向きは正規化せず、カメラに渡すときだけ成分を並べ替える。
if args.wrist_rot == p.get_default("wrist_rot"):
    wrist_rot = tuple(args.wrist_rot)
else:
    wrist_rot = tuple(x / wrist_norm for x in args.wrist_rot)
args.enable_cameras = True

import numpy as np
import torch
import vis_metric
from PIL import Image
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxCollisionCfg, PhysxRigidBodyCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_ov.renderers import OVRTXRendererCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg, JointWrenchSensorCfg
from isaaclab.sim import RigidBodyMaterialBaseCfg, SimulationCfg
from isaaclab.utils import configclass, instantiate
from isaaclab.utils.math import matrix_from_quat, quat_apply

from lab3_compat import wrench_to_world, wxyz_to_xyzw, xyzw_to_wxyz

N = args.num_envs
HOLE_XY = (0.30, 0.0)
TABLE_H = 0.10
PEG_LEN = 0.050           # 差し込み側の長さ
SOCK_H = 0.020            # 受け側の高さ
BORE = 0.0113             # 穴の一辺（build_snap_parts.py と同じ）
WALL = 0.008              # 受け側の壁の厚さ（build_snap_parts.py と同じ）
BORE_D = 0.0113           # 穴の深さ（底に着いたときの差し込み量）
HOLE_H = BORE_D
HOLE_TOP = TABLE_H + SOCK_H
LATCHED_D = 0.0103        # これより深く入り、爪が戻っていれば「はまった」
GRIP_BELOW_TOP = 0.005
DECIM = 6                 # 120 Hz / 6 = 20 Hz
MAX_T = 24.0              # 1 回の上限 秒
HOLD_FRAMES = 20          # 終わった後に止まったまま記録する数

F_CONTACT = 3.0
F_RELEASE = 1.0
PRESS = 0.0008
SPIRAL_PITCH = 0.0005
SPIRAL_SPEED = 0.004
SPIRAL_RMAX = 0.0045
F_SLOW = 5.0
STALL_S = 4.0
RESEARCH_S = 1.5          # 穴に入っていないのに進まないとき、この秒数で探し直す
DROP = 0.0005             # 探索中に手先がこれだけ下がったら「穴に落ちた」とみなす

NEED_IMAGES = args.record or args.controller == "remote" or args.vis_log

# 両方の PhysX で同じソルバー設定と接触条件を使う。デバイスは起動時に解決する。
physics_options = dict(
    solver_type=1, max_position_iteration_count=args.pos_iters, max_velocity_iteration_count=1,
    bounce_threshold_velocity=0.2, friction_offset_threshold=0.01, friction_correlation_distance=0.00625,
    gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**23, gpu_collision_stack_size=2**28,
    gpu_max_num_partitions=1,
)
sim_cfg = SimulationCfg(
    dt=1 / 120, gravity=(0.0, 0.0, -9.81),
    physics=OvPhysxCfg(**physics_options) if args.physics == "ovphysx" else PhysxCfg(**physics_options),
    physics_material=RigidBodyMaterialBaseCfg(static_friction=1.0, dynamic_friction=1.0),
)


def camera_renderer():
    return OVRTXRendererCfg() if args.physics == "ovphysx" else IsaacRtxRendererCfg()


def spawn_socket(prim_path, cfg, **kwargs):
    """各環境へ複製する前に、受け側の見た目だけを変更する。"""
    socket_prim = sim_utils.spawn_from_usd(prim_path, cfg, **kwargs)
    if args.cutaway:
        stage = socket_prim.GetStage()
        root = str(socket_prim.GetPath())
        for wall in ("wall_yn", "wall_xp", "wall_xn"):
            visual = stage.GetPrimAtPath(f"{root}/{wall}/visuals")
            if visual.IsValid():
                UsdGeom.Imageable(visual).MakeInvisible()
        orange = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.35, 0.0))
        sim_utils.spawn_preview_surface("/World/Looks/latch_orange", orange)
        for latch in ("latch_p", "latch_n"):
            sim_utils.bind_visual_material(f"{root}/{latch}/visuals", "/World/Looks/latch_orange",
                                           stronger_than_descendants=True)
    return socket_prim


_hole_cfg = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/FixedAsset",
    spawn=sim_utils.UsdFileCfg(
        func=spawn_socket, usd_path=args.socket_usd,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0),
        articulation_props=PhysxArticulationCfg(
            enabled_self_collisions=False, solver_position_iteration_count=args.pos_iters, solver_velocity_iteration_count=1),
        collision_props=PhysxCollisionCfg(contact_offset=0.005, rest_offset=0.0)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(HOLE_XY[0], HOLE_XY[1], TABLE_H), joint_pos={"latch_.*": 0.0}),
    actuators={"latch": ImplicitActuatorCfg(joint_names_expr=["latch_.*"], stiffness=args.latch_k, damping=args.latch_d)})
_peg_cfg = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/HeldAsset",
    spawn=sim_utils.UsdFileCfg(
        usd_path=args.plug_usd,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=5.0,
                                                     solver_position_iteration_count=args.pos_iters, solver_velocity_iteration_count=1),
        collision_props=PhysxCollisionCfg(contact_offset=0.005, rest_offset=0.0)),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(HOLE_XY[0] + 0.10, 0.10, TABLE_H + 0.001)))


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/table",
        spawn=sim_utils.CuboidCfg(size=(0.25, 0.25, TABLE_H), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.42))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(HOLE_XY[0], HOLE_XY[1], TABLE_H / 2)))
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=args.usd,
            # 実機の UR は重力を内部で打ち消すので、腕の重力は切る
            rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
            articulation_props=PhysxArticulationCfg(
                enabled_self_collisions=False, solver_position_iteration_count=args.pos_iters, solver_velocity_iteration_count=1),
            collision_props=PhysxCollisionCfg(contact_offset=0.005, rest_offset=0.0)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={
            "shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.5708, "elbow_joint": 1.5708,
            "wrist_1_joint": -1.5708, "wrist_2_joint": -1.5708, "wrist_3_joint": 0.0,
            "finger_joint": 0.0, ".*_inner_finger_joint": 0.0, ".*_inner_finger_knuckle_joint": 0.0, ".*_outer_.*_joint": 0.0}),
        actuators={
            "arm": ImplicitActuatorCfg(joint_names_expr=["shoulder_.*", "elbow_joint", "wrist_.*"], stiffness=args.arm_kp, damping=args.arm_kd),
            "gripper_drive": ImplicitActuatorCfg(joint_names_expr=["finger_joint"], joint_effort_limit=10.0, joint_velocity_limit=1.0, stiffness=args.grip_kp, damping=0.5),
            "gripper_finger": ImplicitActuatorCfg(joint_names_expr=[".*_inner_finger_joint"], joint_effort_limit=1.0, joint_velocity_limit=1.0, stiffness=0.2, damping=0.001),
            "gripper_passive": ImplicitActuatorCfg(joint_names_expr=[".*_inner_finger_knuckle_joint", "right_outer_knuckle_joint"], joint_effort_limit=1.0, joint_velocity_limit=1.0, stiffness=0.0, damping=0.0),
        })
    hole = _hole_cfg
    peg = _peg_cfg
    joint_wrench = JointWrenchSensorCfg(prim_path="{ENV_REGEX_NS}/Robot", convention="incoming_joint_frame")


# 起動時にレンダラーを選び、環境を複製する前にカメラを取り付ける。
scene_cfg = SceneCfg(num_envs=N, env_spacing=args.env_spacing)
if NEED_IMAGES:
    # 可視率を記録するときだけ、RGB に加えて光軸方向の距離を取得する。
    data_types = ["rgb", "distance_to_image_plane"] if args.vis_log else ["rgb"]
    scene_cfg.front = CameraCfg(
        prim_path="{ENV_REGEX_NS}/cam_front", width=args.img_w, height=args.img_h,
        data_types=data_types, renderer_cfg=camera_renderer(),
        spawn=sim_utils.PinholeCameraCfg(focal_length=args.front_focal),
    )
    scene_cfg.wrist = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/ee_link/Robotiq_2F_85/Robotiq_2F_85/base_link/wrist_cam",
        width=args.img_w, height=args.img_h, data_types=data_types, renderer_cfg=camera_renderer(),
        update_latest_camera_pose=True,  # 描画前に手首の動きをカメラの姿勢に反映する。
        spawn=sim_utils.PinholeCameraCfg(focal_length=args.wrist_focal, clipping_range=(0.01, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=tuple(args.wrist_pos), rot=wxyz_to_xyzw(wrist_rot), convention="ros"),
    )
if args.shots > 0:
    scene_cfg.report = CameraCfg(
        prim_path="/World/cam_report", width=1280, height=720, data_types=["rgb"],
        renderer_cfg=camera_renderer(),
        spawn=sim_utils.PinholeCameraCfg(focal_length=60.0 if args.cam_close else 24.0, clipping_range=(0.01, 10.0)),
    )


def wrist_mount(robot, device):
    """静的な USD の関節定義から、手首リンク内の固定点と関節の向きを読む。"""
    for prim in Usd.PrimRange(robot.prim, Usd.TraverseInstanceProxies()):
        if prim.GetName() != "wrist_3_joint" or not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        # USD の body0 と body1 のうち、手首リンク側の取り付けを使う。
        if any(str(path).endswith("/wrist_3_link") for path in joint.GetBody1Rel().GetTargets()):
            pos, q = joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get()
        elif any(str(path).endswith("/wrist_3_link") for path in joint.GetBody0Rel().GetTargets()):
            pos, q = joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get()
        else:
            continue
        # 対象のロボットはリンクの縮尺が 1 で、固定点の単位は m と仮定する。
        anchor = torch.tensor(tuple(pos), dtype=torch.float32, device=device)
        xyzw = torch.tensor((*q.GetImaginary(), q.GetReal()), dtype=torch.float32, device=device)
        return anchor, matrix_from_quat(xyzw)
    raise RuntimeError("wrist_3_joint の wrist_3_link 側の取り付けが USD に見つかりません")


# --video はこのスクリプトが imageio で保存する。Kit の録画機能には渡さない。
launcher_args = argparse.Namespace(**vars(args))
launcher_args.video = False
with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), launcher_args):
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    sim = sim_utils.SimulationContext(sim_cfg)
    if args.physics == "ovphysx":
        # Kit は既定材質を自動で割り当てる。OVPhysX では物理シーンを読み込む前に
        # 同じ材質を結び、個別の材質がない物体にも指定の摩擦係数を適用する。
        physics_prim = sim.stage.GetPrimAtPath(sim_cfg.physics_prim_path)
        material = sim_utils.spawn_rigid_body_material(
            f"{sim_cfg.physics_prim_path}/defaultMaterial", sim_cfg.physics_material
        )
        UsdShade.MaterialBindingAPI.Apply(physics_prim).Bind(
            UsdShade.Material(material), bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            materialPurpose="physics",
        )
    scene = instantiate(scene_cfg)
    robot = scene["robot"]
    hole = scene["hole"]
    peg = scene["peg"]
    wrist_sensor = scene["joint_wrench"]
    cams = {name: scene[name] for name in ("front", "wrist")} if NEED_IMAGES else {}
    report_cam = scene["report"] if args.shots > 0 else None
    if report_cam is not None and (
        args.physics == "ovphysx" or scene_cfg.report.renderer_cfg.enable_scene_partitioning
    ):
        # 環境の外にある報告用カメラには、撮影対象の環境と同じ描画区分を明示する。
        report_prim = sim.stage.GetPrimAtPath(scene_cfg.report.prim_path)
        report_prim.CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token).Set(f"env_{args.shot_env}")
    sim.reset()
    dev = sim.device
    dt = sim.get_physics_dt()
    dtc = dt * DECIM
    org = scene.env_origins.clone()                      # 各環境の原点 [N, 3]
    eye = torch.tensor([[0.47, -0.17, 0.24]], device=dev)
    look = torch.tensor([[HOLE_XY[0], 0.0, TABLE_H + 0.05]], device=dev)
    if "front" in cams:
        # 報告用の eye, look は変更しない。真上・真下に近い場合だけ画像の上を +x に合わせる。
        front_eye = eye if args.front_eye == p.get_default("front_eye") else torch.tensor([args.front_eye], device=dev)
        near_vertical = math.dist(args.front_eye[:2], args.front_look[:2]) < 0.001
        if near_vertical:
            quat = vis_metric.look_at_ros(args.front_eye, args.front_look)
            orientations = torch.tensor(quat, dtype=org.dtype, device=dev).repeat(N, 1)
            cams["front"].set_world_poses(positions=front_eye + org, orientations=wxyz_to_xyzw(orientations), convention="ros")
        else:
            front_look = look if args.front_look == p.get_default("front_look") else torch.tensor([args.front_look], device=dev)
            cams["front"].set_world_poses_from_view(front_eye + org, front_look + org)
        if args.vis_log:
            # 固定カメラは環境ごとに位置だけが異なる。投影用の姿勢は全フレームで使い回す。
            front_pos = (front_eye + org).cpu().numpy()
            if near_vertical:
                front_quat = orientations.cpu().numpy()
            else:
                front_quat = np.broadcast_to(vis_metric.look_at_ros(args.front_eye, args.front_look), (N, 4))
    if report_cam is not None and args.cam_close:
        _e = torch.tensor([[HOLE_XY[0] + 0.015, -0.20, TABLE_H + 0.05]], device=dev)
        _l = torch.tensor([[HOLE_XY[0], 0.0, TABLE_H + 0.022]], device=dev)
        report_cam.set_world_poses_from_view(_e + org[args.shot_env:args.shot_env + 1], _l + org[args.shot_env:args.shot_env + 1])
    elif report_cam is not None:
        report_cam.set_world_poses_from_view(eye + org[args.shot_env:args.shot_env + 1], look + org[args.shot_env:args.shot_env + 1])

    names = robot.body_names
    ee = names.index("base_link_0")
    w3 = names.index("wrist_3_link")
    fj = robot.joint_names.index("finger_joint")
    wrist_id = wrist_sensor.body_names.index("wrist_3_link")
    anchor_b, joint_to_body = wrist_mount(robot, dev)
    # 生の PhysX ヤコビアンは重心基準。固定ベースだけルート行がなく、浮動ベースは先頭に 6 列ある。
    ee_row = ee - 1 if robot.is_fixed_base else ee
    arm_ids = [robot.joint_names.index(name) for name in (
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"
    )]
    arm_cols = [robot.num_base_dofs + j for j in arm_ids]
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    # 環境 0 のロボットだけを測る。インスタンス内の同名プリムで寸法を上書きしない。
    env0_robot = sim.stage.GetPrimAtPath("/World/envs/env_0/Robot")
    corners = {}
    for prim in Usd.PrimRange(env0_robot, Usd.TraverseInstanceProxies()):
        finger_name = prim.GetName()
        if finger_name in ("left_inner_finger", "right_inner_finger") and finger_name not in corners:
            r = bbox.ComputeUntransformedBound(prim).ComputeAlignedRange()
            mn, mx = r.GetMin(), r.GetMax()
            c = [[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])]
            corners[finger_name] = torch.tensor(c, dtype=torch.float32, device=dev)
    assert len(corners) == 2, "finger prims not found: " + str(list(corners))

    ik = DifferentialIKController(DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
                                  num_envs=N, device=dev)
    target = robot.data.default_joint_pos.torch.clone()
    TM = {"phys": 0.0, "img": 0.0, "t0": time.time()}
    S = {"base": torch.zeros(N, 6, device=dev), "peg_hold": None, "a_local": None, "depth": 0.15, "q_down": None,
         "comp": torch.zeros(N, 3, device=dev), "az": torch.zeros(N, 3, device=dev), "ff": torch.zeros(N, 3, device=dev),
         "latch_t": torch.full((N, 2), 0.003 if args.no_latch else -args.latch_pre, device=dev)}


    def approach():
        return quat_apply(robot.data.body_quat_w.torch[:, ee], S["a_local"].expand(N, 3))


    def tcp():
        return robot.data.body_pos_w.torch[:, ee] + approach() * S["depth"]


    def base_for(tcp_pos):
        return tcp_pos - quat_apply(S["q_down"], S["a_local"].expand(N, 3)) * S["depth"]


    def wrench_raw():
        # 親から子への反力と仮定する。押し返されたときの Fz は従来どおり負。
        # 旧記録のトルク基準は手首リンク原点と仮定し、関節の固定点から移す。
        data = wrist_sensor.data
        body_to_world = matrix_from_quat(robot.data.body_quat_w.torch[:, w3])
        return wrench_to_world(data.force.torch[:, wrist_id], data.torque.torch[:, wrist_id],
                               anchor_b, joint_to_body, body_to_world)


    def step(tcp_des=None):
        if tcp_des is not None:
            ik.set_command(torch.cat([base_for(tcp_des), S["q_down"]], dim=1))
            jac = robot.data.body_com_jacobian_w.torch[:, ee_row, :, arm_cols]
            target[:, arm_ids] = ik.compute(
                robot.data.body_pos_w.torch[:, ee], robot.data.body_quat_w.torch[:, ee], jac, robot.data.joint_pos.torch[:, arm_ids]
            )
        if S["peg_hold"] is not None:
            peg.write_root_pose_to_sim_index(root_pose=S["peg_hold"])
            peg.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        robot.actuators.target_command.set_position_index(value=target)
        robot.write_data_to_sim()
        hole.actuators.target_command.set_position_index(value=S["latch_t"])
        hole.write_data_to_sim()
        _t = time.time()
        sim.step(render=False)
        TM["phys"] += time.time() - _t
        robot.update(dt)
        peg.update(dt)
        hole.update(dt)
        wrist_sensor.update(dt)


    def ctrl_step(cmd):
        """指令を 1 制御周期（6 物理ステップ）保持し、その間の力の平均（基準を引いた値）を返す。"""
        acc = torch.zeros(N, 6, device=dev)
        for _ in range(DECIM):
            step(cmd + S["comp"] + S["az"])
            w = wrench_raw()
            acc += w
            if args.f_limit > 0:
                # 力の上限: モデルの指令とは別に、制御側で 120 Hz で働く。外から手先にかかる力が上限を超えたら、その向きへ逃げる
                S["ff"] = 0.3 * (S["base"][:, :3] - w[:, :3]) + 0.7 * S["ff"]
                mag = S["ff"].norm(dim=1, keepdim=True)
                over = torch.clamp(mag - args.f_limit, min=0.0)
                S["comp"] += args.f_gain * over * S["ff"] / mag.clamp(min=1e-6) * dt
                S["comp"] *= torch.where(over > 0, 1.0, 1.0 - dt / args.f_tau)
                S["comp"].clamp_(-0.05, 0.05)
        return acc / DECIM - S["base"]


    def grab_images():
        out = {}
        if not cams:
            return out
        _t = time.time()
        sim.render()
        for k, c in cams.items():
            c.update(dtc, force_recompute=True)
            out[k] = c.data.output["rgb"].torch[..., :3].cpu().numpy().copy()     # [N, H, W, 3]
        TM["img"] += time.time() - _t
        return out


    def log_visibility(points, recs, fin):
        """直前の grab_images と同じフレームで可視率を記録し、確認用の点を返す。"""
        # 次の物理ステップに進む前に、撮影時のグリッパーの姿勢から手首カメラの姿勢を求める。
        poses = {
            "front": (front_pos, front_quat),
            "wrist": vis_metric.compose_camera_pose(
                robot.data.body_pos_w.torch[:, ee].cpu().numpy(), xyzw_to_wxyz(robot.data.body_quat_w.torch[:, ee]).cpu().numpy(),
                args.wrist_pos, wrist_rot,
            ),
        }
        shot_points = {}
        for name, camera in cams.items():
            pos, quat = poses[name]
            data = camera.data
            intrinsics = data.intrinsic_matrices.torch.cpu().numpy()
            depth = data.output["distance_to_image_plane"].torch.cpu().numpy()
            for i in range(N):
                if fin[i]:
                    continue
                u, v, z = vis_metric.project_points(points[i], pos[i], quat[i], intrinsics[i])
                labels = vis_metric.classify_points(u, v, z, depth[i], args.vis_tol_mm / 1000)
                vis, out, occ = vis_metric.visibility_fractions(labels)
                recs[i]["vis_" + name].append(vis)
                recs[i]["out_" + name].append(out)
                recs[i]["occ_" + name].append(occ)
                if i == args.shot_env:
                    shot_points[name] = (u, v, labels)
        return shot_points


    VID = []


    def video_frame():
        sim.render()
        report_cam.update(dtc, force_recompute=True)
        VID.append(report_cam.data.output["rgb"].torch[0, ..., :3].cpu().numpy().copy())


    def report_shot(path):
        for _ in range(3):
            sim.render()
        report_cam.update(dtc, force_recompute=True)
        img = report_cam.data.output["rgb"].torch[0, ..., :3].cpu().numpy()
        Image.fromarray(img).save(path)
        print("[R] saved " + path + " mean=" + str(round(float(img.mean()), 1)), flush=True)


    class Expert:
        """お手本役。入力は手先の位置と手首の力だけ。20 Hz で呼ぶ。"""

        def __init__(self, tcp_z_end, tcp_z_inhole, search):
            self.tcp_z_end = tcp_z_end
            self.tcp_z_inhole = tcp_z_inhole
            self.search = search

        def reset(self, start):
            self.cmd = start.clone()
            self.phase = "descend"
            self.theta = 0.0
            self.center = None
            self.z_contact = 0.0
            self.z_best = 0.0
            self.t_best = 0.0
            self.t = 0.0
            self.n_search = 0
            self.done = None
            self.f = torch.zeros(6, device=start.device)
            self.c_contact = 0
            self.c_release = 0
            self.c_drop = 0

        def start_search(self, cmd, tz):
            # 探索を始める（探し直しのときは、渦巻きの続きから再開する）
            self.phase = "search"
            self.n_search += 1
            if self.center is None:
                self.center = cmd[:2].clone()
                self.theta = 0.0
            self.z_contact = tz
            cmd[2] = tz - PRESS
            self.c_release = 0
            self.c_drop = 0

        def act(self, tcp_pos, wrench):
            self.f = args.f_ema * wrench + (1.0 - args.f_ema) * self.f
            push = -float(self.f[2])         # 押し返される力（上向きが正・平滑化あり）
            push_raw = -float(wrench[2])
            fxy_ext = -self.f[:2]            # 外から手先にかかる横の力
            tz = float(tcp_pos[2])
            cmd = self.cmd
            if self.phase == "descend":
                cmd[2] -= args.speed * dtc
                # 接触は 2 回続けてしきい値を超えたときだけ認める（雑音 1 回では認めない）
                self.c_contact = self.c_contact + 1 if push_raw > F_CONTACT else 0
                if tz < self.tcp_z_inhole:
                    # 接触を検知しないまま穴に入った。以後は挿入の動き（押し返しで減速・底で止まる）に切り替える
                    self.phase = "insert"
                    cmd[2] = max(float(cmd[2]), tz - 0.004)
                    self.z_best = tz
                    self.t_best = self.t
                elif self.c_contact >= 2 and self.search:
                    self.start_search(cmd, tz)
                if cmd[2] < self.tcp_z_end - 0.003:
                    self.done = "end_of_travel"
            elif self.phase == "search":
                rad = SPIRAL_PITCH * self.theta / (2 * math.pi)
                self.theta += SPIRAL_SPEED * dtc / max(rad, 0.0002)
                cmd[0] = self.center[0] + rad * math.cos(self.theta)
                cmd[1] = self.center[1] + rad * math.sin(self.theta)
                # 「穴に落ちた」の判定: 押し返しが 3 回続けて消える、または手先が 2 回続けて下がる
                self.c_release = self.c_release + 1 if push < F_RELEASE else 0
                self.c_drop = self.c_drop + 1 if tz < self.z_contact - DROP else 0
                if self.c_release >= 3 or self.c_drop >= 2:
                    self.phase = "insert"
                    cmd[:2] = tcp_pos[:2].clone()
                    cmd[2] = tz
                    self.z_best = tz
                    self.t_best = self.t
                elif rad > SPIRAL_RMAX:
                    self.done = "search_failed"
            elif self.phase == "insert":
                cmd[:2] += args.admit * fxy_ext * dtc
                cmd[2] -= args.speed * dtc * max(0.0, 1.0 - push / args.f_press)
                cmd[2] = max(float(cmd[2]), tz - 0.004)
                if tz < self.z_best - 0.0003:
                    self.z_best = tz
                    self.t_best = self.t
                if tz < self.tcp_z_end - 0.0003:
                    # 奥まで入った。押すのをやめる
                    self.done = "bottom"
                    cmd[2] = tz + 0.0003
                elif self.search and tz > self.tcp_z_inhole and self.t - self.t_best > RESEARCH_S:
                    # 穴に入っていないのに進まない = 誤判定だった。探索に戻る
                    self.start_search(cmd, tz)
                elif self.t - self.t_best > STALL_S:
                    self.done = "stalled"
            self.t += dtc
            return cmd.clone()


    def send_msg(sock, **arrays):
        bio = io.BytesIO()
        np.savez(bio, **arrays)
        b = bio.getvalue()
        sock.sendall(struct.pack("<I", len(b)) + b)


    def recv_exact(sock, n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("policy server closed the connection")
            buf += chunk
        return buf


    def recv_msg(sock):
        n = struct.unpack("<I", recv_exact(sock, 4))[0]
        with np.load(io.BytesIO(recv_exact(sock, n)), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


    def save_plot(path, rec, info):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            n = len(rec["peg_z"])
            tt = np.arange(n) * dtc
            wr = np.array(rec["wrench"])
            tr = np.array(rec["tcp_rel"]) * 1000
            fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
            ax[0].plot(tt, wr[:, 0], label="Fx")
            ax[0].plot(tt, wr[:, 1], label="Fy")
            ax[0].plot(tt, wr[:, 2], label="Fz")
            ph = np.array(rec["phase"])
            lo = float(min(-12.0, wr[:, :3].min()))
            ax[0].fill_between(tt, lo, 3, where=ph == 1, color="orange", alpha=0.15, label="searching")
            ax[0].fill_between(tt, lo, 3, where=ph == 2, color="green", alpha=0.10, label="inserting")
            ax[0].set_xlabel("time [s]")
            ax[0].set_ylabel("wrist force [N]")
            ax[0].legend()
            ax[0].grid(True)
            ax[1].plot(tt, (np.array(rec["peg_z"]) - HOLE_TOP + info.get("sock_dz_mm", 0.0) / 1000) * 1000)
            ax[1].axhline(-HOLE_H * 1000, color="gray", ls="--")
            ax[1].set_xlabel("time [s]")
            ax[1].set_ylabel("peg bottom - hole top [mm]")
            ax[1].grid(True)
            if len(rec.get("latch", [])):
                a2 = ax[1].twinx()
                a2.plot(tt, np.array(rec["latch"]).max(axis=1) * 1000, color="tab:red", lw=0.9)
                a2.set_ylabel("latch opening [mm]", color="tab:red")
            ax[2].plot(tr[:, 0], tr[:, 1], lw=0.8)
            ax[2].plot([0], [0], "go", label="start")
            ax[2].plot([-info["off_x_mm"]], [-info["off_y_mm"]], "r+", ms=14, label="hole center")
            ax[2].set_xlabel("x from start [mm]")
            ax[2].set_ylabel("y from start [mm]")
            ax[2].set_aspect("equal")
            ax[2].legend()
            ax[2].grid(True)
            title = "UR3e snap-fit insertion, controller=" + args.controller + ", start offset " + str(round(info["off_mm"], 2))
            title += " mm, force noise " + str(args.force_noise) + " N, success=" + str(info["success"])
            fig.suptitle(title)
            fig.tight_layout()
            fig.savefig(path, dpi=110)
            print("[R] saved " + path, flush=True)
        except Exception as ex:  # noqa: BLE001
            print("[R] plot failed: " + str(ex), flush=True)


    os.makedirs(args.out, exist_ok=True)

    # --- 初期化: 落ち着かせ、指を途中まで閉じ、手先の寸法を測る ---
    for _ in range(120):
        step()
    target[:, fj] = 0.55
    for _ in range(150):
        step()
    bq = robot.data.body_quat_w.torch[0, ee]
    best = None
    for k in range(3):
        for s in (1.0, -1.0):
            e = torch.zeros(3, device=dev)
            e[k] = s
            z = float(quat_apply(bq, e)[2])
            if best is None or z < best[0]:
                best = (z, e)
    S["a_local"] = best[1]
    bp = robot.data.body_pos_w.torch[0, ee]
    dmax = 0.0
    for n, c in corners.items():
        i = names.index(n)
        w = robot.data.body_pos_w.torch[0, i] + quat_apply(robot.data.body_quat_w.torch[0, i].repeat(8, 1), c)
        dmax = max(dmax, float(((w - bp) @ approach()[0]).max()))
    S["depth"] = dmax - 0.012
    S["q_down"] = robot.data.body_quat_w.torch[:, ee].clone()

    TCP_Z0 = HOLE_TOP + 0.020 + PEG_LEN - GRIP_BELOW_TOP        # 開始時の TCP の高さ（ペグ下端が穴の上面 +20 mm）
    TCP_Z_END = HOLE_TOP - BORE_D + PEG_LEN - GRIP_BELOW_TOP + 0.0005     # 底に着く高さ（+0.5 mm）
    TCP_Z_INHOLE = HOLE_TOP - 0.003 + PEG_LEN - GRIP_BELOW_TOP  # ペグの下端が穴に 3 mm 入った高さ
    nominal = torch.tensor([HOLE_XY[0], HOLE_XY[1], TCP_Z0], device=dev).unsqueeze(0) + org
    p0 = tcp().clone()
    for i in range(300):
        s = min(1.0, (i + 1) / 240.0)
        step(p0 + (nominal - p0) * s)
    home_joint_pos = robot.data.joint_pos.torch.clone()
    hole_default = hole.data.default_root_pose.torch.clone()
    hole_default[:, :3] += org
    print("[R] ready: controller=" + args.controller + " num_envs=" + str(N) + " ctrl=" + str(round(1 / dtc)) + "Hz images=" + str(list(cams))
          + " noise=" + str(args.force_noise) + " hole_range_mm=" + str(args.hole_range_mm) + " depth=" + str(round(S["depth"], 4)), flush=True)

    sock = None
    if args.controller == "remote":
        sock = socket.create_connection(("127.0.0.1", args.port), timeout=120)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    experts = [Expert(TCP_Z_END, TCP_Z_INHOLE, search=args.controller != "blind") for _ in range(N)]
    summary = []
    MAX_N = int(MAX_T / dtc)
    n_rounds = (args.episodes + N - 1) // N
    for rd in range(n_rounds):
        t_rd = time.time()
        ids = [rd * N + i for i in range(N)]
        act = [e < args.episodes for e in ids]          # この回に本当に使う環境
        # --- この回の条件（peg_rollout.py と同じ順で乱数を引く） ---
        cond = []
        dzs = [0.0] * N
        for i in range(N):
            if act[i]:
                rr = args.max_offset_mm / 1000.0 * math.sqrt(rng.random())
                th = 2 * math.pi * rng.random()
                hr = args.hole_range_mm / 1000.0
                hx = HOLE_XY[0] + float(rng.uniform(-hr, hr))
                hy = HOLE_XY[1] + float(rng.uniform(-hr, hr))
                dzs[i] = float(rng.uniform(0.0, args.sock_dz_mm / 1000.0)) if args.sock_dz_mm > 0 else 0.0
            else:
                rr, th, hx, hy = 0.0, 0.0, HOLE_XY[0], HOLE_XY[1]
            cond.append((rr, th, hx, hy))
        off = torch.tensor([[c[0] * math.cos(c[1]), c[0] * math.sin(c[1]), 0.0] for c in cond], dtype=torch.float32, device=dev)
        hxy = torch.tensor([[c[2], c[3]] for c in cond], dtype=torch.float32, device=dev)
        start = torch.cat([hxy, torch.full((N, 1), TCP_Z0, device=dev)], dim=1) + org + off
        # --- リセット ---
        S["peg_hold"] = None
        S["base"] = torch.zeros(N, 6, device=dev)
        robot.write_joint_position_to_sim_index(position=home_joint_pos)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(home_joint_pos))
        target[:] = home_joint_pos
        target[:, fj] = 0.55
        hp = hole_default.clone()
        hp[:, 0] = org[:, 0] + hxy[:, 0]
        hp[:, 1] = org[:, 1] + hxy[:, 1]
        hp[:, 2] -= torch.tensor(dzs, dtype=torch.float32, device=dev)
        hole.write_root_pose_to_sim_index(root_pose=hp)
        hole.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        hole.write_joint_position_to_sim_index(position=torch.zeros(N, 2, device=dev))
        hole.write_joint_velocity_to_sim_index(velocity=torch.zeros(N, 2, device=dev))
        park = torch.zeros(N, 7, device=dev)
        park[:, :3] = torch.tensor([HOLE_XY[0] + 0.10, 0.10, TABLE_H + 0.03], device=dev).unsqueeze(0) + org
        park[:, 6] = 1.0  # xyzw の単位四元数
        peg.write_root_pose_to_sim_index(root_pose=park)
        peg.write_root_velocity_to_sim_index(root_velocity=torch.zeros(N, 6, device=dev))
        for i in range(110):
            s = min(1.0, (i + 1) / 70.0)
            step(nominal + (start - nominal) * s)
        # --- つかむ ---
        pose = torch.zeros(N, 7, device=dev)
        pose[:, :3] = tcp() + torch.tensor([0.0, 0.0, GRIP_BELOW_TOP - PEG_LEN], device=dev)
        pose[:, 6] = 1.0
        S["peg_hold"] = pose
        target[:, fj] = 0.80
        for _ in range(140):
            step(start)
        S["peg_hold"] = None
        for _ in range(40):
            step(start)
        acc = torch.zeros(N, 6, device=dev)
        for _ in range(30):
            step(start)
            acc += wrench_raw()
        S["base"] = acc / 30
        S["comp"].zero_()
        S["az"].zero_()
        S["ff"].zero_()
        tcp_start = tcp().clone()
        hole_now = (hole.data.root_pos_w.torch[:, :2] - org[:, :2]).cpu().numpy()

        # --- 実行と記録 ---
        start_c = start.cpu()
        for i in range(N):
            experts[i].tcp_z_end = TCP_Z_END - dzs[i]
            experts[i].tcp_z_inhole = TCP_Z_INHOLE - dzs[i]
            experts[i].reset(start_c[i])
        cmd = start.clone()
        if sock is not None:
            send_msg(sock, kind=np.array(0))
            recv_msg(sock)
        ep_dirs = []
        for i in range(N):
            d = os.path.join(args.out, "ep_" + str(ids[i]).zfill(4))
            ep_dirs.append(d)
            if act[i]:
                os.makedirs(d, exist_ok=True)
        keys = ["tcp", "tcp_rel", "wrench", "finger", "action", "action_rel", "phase", "peg_z", "comp", "latch", "az"]
        if args.vis_log:
            keys.extend(["vis_front", "vis_wrist", "out_front", "out_wrist", "occ_front", "occ_wrist"])
            # 受け側は固定。穴の xy と下げ量 dzs を反映した実際の底面位置から、この回の上面を求める。
            bases = hole.data.root_pos_w.torch.cpu().numpy()
            top_points = [vis_metric.socket_top_points(base + [0, 0, SOCK_H], BORE, BORE + 2 * WALL) for base in bases]
        recs = [{k: [] for k in keys} for _ in range(N)]
        wrench = torch.zeros(N, 6, device=dev)
        outcome = [None] * N
        hold = [0] * N
        relax = [0] * N
        fin = [not a for a in act]                      # 使わない環境は最初から終了扱い
        nfr = [0] * N
        do_shot = report_cam is not None and rd == 0
        contact_shot = False
        if do_shot:
            report_shot(os.path.join(args.out, "shot_ep0_1_start.png"))
        n = 0
        as_mode = [0] * N; as_seen = [False] * N; as_still = [0] * N; as_cool = [0] * N; as_t = [0] * N; as_n = [0] * N; as_az0 = [0.0] * N
        as_hist = []
        AS_WAIT = int(round(args.assist_wait / dtc)); AS_TIME = int(round(args.assist_time / dtc))
        while n < MAX_N and not all(fin):
            tcp_pos = tcp().clone()
            if args.assist and sock is not None:
                # 制御側の押し切り。使うのは手先の位置と力だけ（爪の状態や深さは見ない）
                zc = tcp_pos.cpu().numpy(); pw = -wrench[:, 2].cpu().numpy(); cz = (cmd[:, 2] + S["comp"][:, 2]).cpu().numpy()
                # 止まったかどうかは、直近 assist_wait 秒の手先の動きの幅で見る（指令の細かい揺れは 0.3 mm 未満なら止まったと見なす）
                as_hist = (as_hist + [zc])[-(AS_WAIT + 1):]
                as_rng = np.ptp(np.array(as_hist), axis=0).max(axis=1) if len(as_hist) > AS_WAIT else np.full(N, 1.0)
                for i in range(N):
                    if fin[i] or outcome[i] is not None:
                        continue
                    if pw[i] > F_CONTACT:
                        as_seen[i] = True
                    if as_mode[i] == 0:
                        as_cool[i] -= 1
                        as_still[i] = as_still[i] + 1 if (as_seen[i] and pw[i] < 5.0) else 0
                        if as_still[i] >= AS_WAIT and as_rng[i] < 3e-4 and as_cool[i] <= 0 and as_n[i] < args.assist_max:
                            as_mode[i] = 1; as_t[i] = 0; as_n[i] += 1; as_az0[i] = float(S["az"][i, 2])
                    else:
                        as_t[i] += 1
                        if pw[i] < args.assist_f:
                            S["az"][i, 2] = max(float(S["az"][i, 2]) - args.assist_speed * dtc, as_az0[i] - args.assist_stroke_mm / 1000.0)
                        if as_t[i] >= AS_TIME:
                            # 押すのをやめる: 指令を今の手先の高さに合わせる
                            S["az"][i, 2] = min(0.0, float(zc[i, 2]) - float(cz[i]))
                            as_mode[i] = 0; as_cool[i] = AS_WAIT; as_still[i] = 0
            obs_w = wrench.clone()
            if args.force_noise > 0:
                obs_w[:, :3] += torch.randn(N, 3, generator=gen).to(dev) * args.force_noise
                obs_w[:, 3:] += torch.randn(N, 3, generator=gen).to(dev) * args.force_noise * 0.05
            finger = robot.data.joint_pos.torch[:, fj].cpu().numpy()
            peg_z = peg.data.root_pos_w.torch[:, 2].cpu().numpy()
            latch_np = hole.data.joint_pos.torch.cpu().numpy()
            imgs = grab_images()
            tcp_c = tcp_pos.cpu()
            if args.vis_log:
                shot_points = log_visibility(top_points, recs, fin)
            obs_c = obs_w.cpu()
            tcp_local = (tcp_pos - org).cpu().numpy()
            tcp_rel = (tcp_pos - tcp_start).cpu().numpy()
            phase_id = [-1] * N
            if args.controller == "push":
                # 調べるための動き: 一定の速さでまっすぐ押し下げるだけ
                for i in range(N):
                    if fin[i]:
                        continue
                    if outcome[i] is None:
                        phase_id[i] = 0
                        cmd[i, 2] = max(float(cmd[i, 2]) - args.speed * dtc, TCP_Z_END - 0.004)
                        if n * dtc > 7.0:
                            outcome[i] = "end"
                    else:
                        hold[i] += 1
            elif sock is None:
                for i in range(N):
                    if fin[i]:
                        continue
                    if outcome[i] is None:
                        phase_id[i] = {"descend": 0, "search": 1, "insert": 2}[experts[i].phase]
                        cmd[i] = experts[i].act(tcp_c[i], obs_c[i]).to(dev)
                        outcome[i] = experts[i].done
                    else:
                        hold[i] += 1
            else:
                state = np.concatenate([tcp_rel, finger[:, None]], axis=1).astype(np.float32)
                send_msg(sock, kind=np.array(1), front=imgs["front"], wrist=imgs["wrist"], state=state,
                         wrench=obs_c.numpy().astype(np.float32))
                a = torch.tensor(recv_msg(sock)["action"], dtype=torch.float32, device=dev).reshape(N, 3)
                new = tcp_start + a
                # 動かしてよい範囲に収める（開始位置から横 12 mm、上 5 mm、下は底まで）
                new[:, 0] = torch.maximum(torch.minimum(new[:, 0], tcp_start[:, 0] + 0.012), tcp_start[:, 0] - 0.012)
                new[:, 1] = torch.maximum(torch.minimum(new[:, 1], tcp_start[:, 1] + 0.012), tcp_start[:, 1] - 0.012)
                new[:, 2] = torch.maximum(torch.minimum(new[:, 2], tcp_start[:, 2] + 0.005), torch.full((N,), TCP_Z_END - 0.003 - args.sock_dz_mm / 1000.0, device=dev))
                for i in range(N):
                    if fin[i]:
                        continue
                    if outcome[i] is None:
                        cmd[i] = new[i]
                        # はまって、かつ押すのをやめた状態が 0.5 秒続いたら終わり
                        ok_now = HOLE_TOP - dzs[i] - float(peg_z[i]) > LATCHED_D and float(latch_np[i].max()) < 0.0004 and -float(obs_c[i, 2]) < 3.0
                        relax[i] = relax[i] + 1 if ok_now else 0
                        if relax[i] >= 10:
                            outcome[i] = "clicked"
                    else:
                        hold[i] += 1
            cmd_local = (cmd - org).cpu().numpy()
            cmd_rel = (cmd - tcp_start).cpu().numpy()
            obs_np = obs_c.numpy()
            comp_np = S["comp"].cpu().numpy()
            for i in range(N):
                if fin[i]:
                    continue
                if args.record:
                    for k, im in imgs.items():
                        Image.fromarray(im[i]).save(os.path.join(ep_dirs[i], k + "_" + str(nfr[i]).zfill(4) + ".jpg"), quality=92)
                r = recs[i]
                r["tcp"].append(tcp_local[i])
                r["tcp_rel"].append(tcp_rel[i])
                r["wrench"].append(obs_np[i])
                r["finger"].append(float(finger[i]))
                r["action"].append(cmd_local[i])
                r["action_rel"].append(cmd_rel[i])
                r["phase"].append(phase_id[i])
                r["peg_z"].append(float(peg_z[i]))
                r["comp"].append(comp_np[i].copy())
                r["latch"].append(latch_np[i].copy())
                r["az"].append(float(S["az"][i, 2]))
                nfr[i] += 1
                if hold[i] >= HOLD_FRAMES:
                    fin[i] = True
            # 報告用と確認用で最初の接触の判定を共有する。
            contact_now = (
                (do_shot or args.vis_log) and not contact_shot
                and -float(obs_np[args.shot_env, 2]) > F_CONTACT and n > 5
            )
            if contact_now:
                contact_shot = True
                if do_shot:
                    report_shot(os.path.join(args.out, "shot_ep0_2_contact.png"))
            if args.vis_log and shot_points:
                # この環境の記録終了と、時間切れのどちらでも最後のフレームを残す。
                i = args.shot_env
                if n == 0 or contact_now or fin[i] or n + 1 == MAX_N:
                    for name, (u, v, labels) in shot_points.items():
                        overlay = vis_metric.overlay_points(imgs[name][i], u, v, labels)
                        Image.fromarray(overlay).save(os.path.join(ep_dirs[i], f"vis_{name}_{n:04d}.png"))
            if do_shot and args.video and (not fin[args.shot_env] or args.pull_test):
                video_frame()
            wrench = ctrl_step(cmd)
            n += 1
        pull_n = np.zeros(N)
        if args.pull_test:
            # 抜けないことの確認: 上へ 6 mm、1.5 秒かけて引き、1 秒保つ
            for k in range(50):
                if k < 30:
                    cmd[:, 2] += 0.006 / 30
                if do_shot and args.video:
                    video_frame()
                w_ = ctrl_step(cmd)
                pull_n = np.maximum(pull_n, w_[:, 2].cpu().numpy())
        for _ in range(12):
            step(cmd + S["comp"] + S["az"])
        depth_all = HOLE_TOP - np.array(dzs) - peg.data.root_pos_w.torch[:, 2].cpu().numpy()
        latch_end = hole.data.joint_pos.torch.cpu().numpy()
        if rd == 0:
            print("[D] plug-root xyz mm", ((peg.data.root_pos_w.torch[0] - hole.data.root_pos_w.torch[0]) * 1000).cpu().numpy().round(2), "plug quat", xyzw_to_wxyz(peg.data.root_quat_w.torch[0]).cpu().numpy().round(4), flush=True)
            for bi, bn in enumerate(hole.body_names):
                print("[D] body", bn, ((hole.data.body_pos_w.torch[0, bi] - hole.data.root_pos_w.torch[0]) * 1000).cpu().numpy().round(2), xyzw_to_wxyz(hole.data.body_quat_w.torch[0, bi]).cpu().numpy().round(3), flush=True)
            print("[D] tcp-root xy mm", ((tcp()[0] - hole.data.root_pos_w.torch[0]) * 1000).cpu().numpy().round(2), flush=True)
        if do_shot:
            report_shot(os.path.join(args.out, "shot_ep0_3_end.png"))
            if args.video and VID:
                import imageio
                vp = os.path.join(args.out, "video_env" + str(args.shot_env) + ".mp4")
                imageio.mimsave(vp, VID, fps=int(round(1 / dtc)), quality=8, macro_block_size=16)
                print("[R] saved " + vp + " frames=" + str(len(VID)), flush=True)
        n_ok_rd = 0
        for i in range(N):
            if not act[i]:
                continue
            rr, th, hx, hy = cond[i]
            depth = float(depth_all[i])
            latched = bool(depth > LATCHED_D and float(latch_end[i].max()) < 0.0004)
            # 成功: はまっていること。モデルが動かすとき（remote）は、さらに「押すのをやめた」ことまで求める
            success = bool(latched and (args.controller != "remote" or outcome[i] == "clicked"))
            n_ok_rd += int(success)
            wr = np.array(recs[i]["wrench"])
            info = {"ep": ids[i], "off_mm": rr * 1000, "off_x_mm": rr * math.cos(th) * 1000, "off_y_mm": rr * math.sin(th) * 1000,
                    "hole_xy_cmd": [hx, hy], "hole_xy_sim": [float(hole_now[i, 0]), float(hole_now[i, 1])], "success": success,
                    "depth_mm": depth * 1000, "outcome": outcome[i] or "timeout", "frames": nfr[i], "time_s": nfr[i] * dtc,
                    "n_search": experts[i].n_search, "max_push_N": float(-wr[:, 2].min()) if nfr[i] else 0.0,
                    "max_side_N": float(np.abs(wr[:, :2]).max()) if nfr[i] else 0.0,
                    "latched": latched, "sock_dz_mm": dzs[i] * 1000, "pull_N": float(pull_n[i]), "latch_end_mm": float(latch_end[i].max() * 1000), "final_push_N": float(-wr[-5:, 2].mean()) if nfr[i] else 0.0,
                    "max_comp_mm": float(np.abs(np.array(recs[i]["comp"])).max() * 1000) if nfr[i] else 0.0, "assists": as_n[i]}
            np.savez(os.path.join(ep_dirs[i], "data.npz"), **{k: np.array(v, dtype=np.float32) for k, v in recs[i].items()})
            with open(os.path.join(ep_dirs[i], "info.json"), "w") as fh:
                json.dump(info, fh)
            summary.append(info)
            print("[R] ep " + str(ids[i]).zfill(3) + " off=" + str(round(info["off_mm"], 2)) + "mm hole=(" + str(round(info["hole_xy_sim"][0], 4))
                  + "," + str(round(info["hole_xy_sim"][1], 4)) + ") success=" + str(success) + " depth=" + str(round(info["depth_mm"], 1))
                  + "mm outcome=" + info["outcome"] + " frames=" + str(nfr[i]) + " searches=" + str(experts[i].n_search)
                  + " max_push=" + str(round(info["max_push_N"], 1)) + "N" + (" assists=" + str(as_n[i]) if args.assist else ""), flush=True)
            if report_cam is not None and (ids[i] < args.shots or ids[i] == args.shot_env):
                save_plot(os.path.join(args.out, "shot_ep" + str(ids[i]) + "_plot.png"), recs[i], info)
        print("[R] round " + str(rd) + " success=" + str(n_ok_rd) + "/" + str(sum(act)) + " frames=" + str(n) + " wall=" + str(round(time.time() - t_rd)) + "s", flush=True)

    if sock is not None:
        send_msg(sock, kind=np.array(2))
        sock.close()
    n_ok = sum(r["success"] for r in summary)
    meta = {"fps": 1 / dtc, "controller": args.controller, "episodes": len(summary), "success": n_ok, "image_keys": list(cams),
            "physics": args.physics,
            "front_eye": args.front_eye, "front_look": args.front_look, "front_focal": args.front_focal,
            "wrist_pos": args.wrist_pos, "wrist_rot": args.wrist_rot, "wrist_focal": args.wrist_focal,
            "wrist_rot_used": wrist_rot,
            "vis_log": args.vis_log, "vis_tol_mm": args.vis_tol_mm,
            "img_wh": [args.img_w, args.img_h], "state": "tcp xyz relative to episode start [m], finger joint [rad]",
            "wrench": "Fx,Fy,Fz [N], Tx,Ty,Tz [Nm] at wrist, world frame, tared at episode start (pushed up = negative Fz)",
            "action": "commanded tcp xyz relative to episode start [m]", "force_noise": args.force_noise, "f_limit": args.f_limit, "f_gain": args.f_gain, "f_tau": args.f_tau, "latch_k": args.latch_k, "latch_d": args.latch_d, "latch_pre": args.latch_pre, "sock_dz_mm": args.sock_dz_mm,
            "hole_range_mm": args.hole_range_mm, "max_offset_mm": args.max_offset_mm, "hole_top_z": HOLE_TOP,
            "arm_kp": args.arm_kp, "grip_kp": args.grip_kp, "f_ema": args.f_ema, "pos_iters": args.pos_iters, "seed": args.seed,
            "num_envs": N, "env_spacing": args.env_spacing, "episodes_info": summary}
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("[R] SUMMARY controller=" + args.controller + " episodes=" + str(len(summary)) + " success=" + str(n_ok)
          + " rate=" + str(round(n_ok / max(1, len(summary)), 2))
          + " mean_frames=" + str(round(float(np.mean([r["frames"] for r in summary]))))
          + " max_push=" + str(round(max(r["max_push_N"] for r in summary), 1)) + "N"
          + " mean_max_push=" + str(round(float(np.mean([r["max_push_N"] for r in summary])), 1)) + "N", flush=True)
    print("[R] TIME total=" + str(round(time.time() - TM["t0"])) + "s physics=" + str(round(TM["phys"])) + "s images=" + str(round(TM["img"])) + "s", flush=True)
    print("[R] DONE", flush=True)
    # 記録を閉じてログを送り切ったら、シミュレーターの後始末を待たずに終了する。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
