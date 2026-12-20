"""UR3e + Robotiq 2F-85 のペグ挿入を 1 回ずつ実行する（デモの収集と、学習したモデルの評価の両方に使う）。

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
import time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--usd", required=True)
p.add_argument("--out", required=True)
p.add_argument("--controller", choices=["expert", "blind", "remote"], default="expert")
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
GRIP_BELOW_TOP = 0.005
DECIM = 6                 # 120 Hz / 6 = 20 Hz
MAX_T = 24.0              # 1 回の上限 秒
HOLD_FRAMES = 10          # 終わった後に止まったまま記録する数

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

NEED_IMAGES = args.record or args.controller == "remote"

sim = sim_utils.SimulationContext(SimulationCfg(
    dt=1 / 120, device=args.device, gravity=(0.0, 0.0, -9.81),
    physx=PhysxCfg(solver_type=1, max_position_iteration_count=args.pos_iters, max_velocity_iteration_count=1,
                   bounce_threshold_velocity=0.2, friction_offset_threshold=0.01, friction_correlation_distance=0.00625,
                   gpu_max_rigid_contact_count=2**20, gpu_max_rigid_patch_count=2**20, gpu_collision_stack_size=2**26,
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
            enabled_self_collisions=False, solver_position_iteration_count=args.pos_iters, solver_velocity_iteration_count=1),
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
peg_cfg.init_state.pos = (HOLE_XY[0] + 0.10, 0.10, TABLE_H + 0.001)
peg = Articulation(peg_cfg)

cams = {}
if NEED_IMAGES:
    cams["front"] = Camera(CameraCfg(prim_path="/World/cam_front", width=args.img_w, height=args.img_h, data_types=["rgb"],
                                     spawn=sim_utils.PinholeCameraCfg(focal_length=24.0)))
    # 手首カメラ: グリッパーの付け根の横 7 cm に付け、指先のほうへ約 25 度内向きに傾ける
    cams["wrist"] = Camera(CameraCfg(
        prim_path="/World/Robot/ee_link/Robotiq_2F_85/Robotiq_2F_85/base_link/wrist_cam",
        width=args.img_w, height=args.img_h, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, clipping_range=(0.01, 10.0)),
        offset=CameraCfg.OffsetCfg(pos=(0.07, 0.0, 0.03), rot=(0.9763, 0.0, -0.2164, 0.0), convention="ros")))
report_cam = None
if args.shots > 0:
    report_cam = Camera(CameraCfg(prim_path="/World/cam_report", width=1280, height=720, data_types=["rgb"],
                                  spawn=sim_utils.PinholeCameraCfg(focal_length=24.0)))
sim.reset()
dev = sim.device
dt = sim.get_physics_dt()
dtc = dt * DECIM
eye = torch.tensor([[0.47, -0.17, 0.24]], device=dev)
look = torch.tensor([[HOLE_XY[0], 0.0, TABLE_H + 0.05]], device=dev)
if "front" in cams:
    cams["front"].set_world_poses_from_view(eye, look)
if report_cam is not None:
    report_cam.set_world_poses_from_view(eye, look)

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
TM = {"phys": 0.0, "img": 0.0, "t0": time.time()}
S = {"base": torch.zeros(6, device=dev), "peg_hold": None, "a_local": None, "depth": 0.15, "q_down": None}


def approach():
    return quat_apply(robot.data.body_quat_w[0, ee], S["a_local"])


def tcp():
    return robot.data.body_pos_w[0, ee] + approach() * S["depth"]


def base_for(tcp_pos):
    return tcp_pos - quat_apply(S["q_down"], S["a_local"]) * S["depth"]


def wrench_raw():
    w = robot.data.body_incoming_joint_wrench_b[0, w3]
    q = robot.data.body_quat_w[0, w3]
    return torch.cat([quat_apply(q, w[:3]), quat_apply(q, w[3:])])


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
    _t = time.time()
    sim.step(render=False)
    TM["phys"] += time.time() - _t
    robot.update(dt)
    peg.update(dt)
    hole.update(dt)


def ctrl_step(cmd):
    """指令を 1 制御周期（6 物理ステップ）保持し、その間の力の平均（基準を引いた値）を返す。"""
    acc = torch.zeros(6, device=dev)
    for _ in range(DECIM):
        step(cmd)
        acc += wrench_raw()
    return acc / DECIM - S["base"]


def grab_images():
    out = {}
    if not cams:
        return out
    _t = time.time()
    sim.render()
    for k, c in cams.items():
        c.update(dtc, force_recompute=True)
        out[k] = c.data.output["rgb"][0, ..., :3].cpu().numpy().copy()
    TM["img"] += time.time() - _t
    return out


def report_shot(path):
    for _ in range(3):
        sim.render()
    report_cam.update(dtc, force_recompute=True)
    img = report_cam.data.output["rgb"][0, ..., :3].cpu().numpy()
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
                cmd[2] = max(float(cmd[2]), tz - 0.0015)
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
            cmd[2] -= args.speed * dtc * max(0.0, 1.0 - push / F_SLOW)
            cmd[2] = max(float(cmd[2]), tz - 0.0015)
            if tz < self.z_best - 0.0003:
                self.z_best = tz
                self.t_best = self.t
            if tz < self.tcp_z_end + 0.0015:
                self.done = "bottom"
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
        ax[1].plot(tt, (np.array(rec["peg_z"]) - HOLE_TOP) * 1000)
        ax[1].axhline(-HOLE_H * 1000, color="gray", ls="--")
        ax[1].set_xlabel("time [s]")
        ax[1].set_ylabel("peg bottom - hole top [mm]")
        ax[1].grid(True)
        ax[2].plot(tr[:, 0], tr[:, 1], lw=0.8)
        ax[2].plot([0], [0], "go", label="start")
        ax[2].plot([-info["off_x_mm"]], [-info["off_y_mm"]], "r+", ms=14, label="hole center")
        ax[2].set_xlabel("x from start [mm]")
        ax[2].set_ylabel("y from start [mm]")
        ax[2].set_aspect("equal")
        ax[2].legend()
        ax[2].grid(True)
        title = "UR3e peg insertion, controller=" + args.controller + ", start offset " + str(round(info["off_mm"], 2))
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
TCP_Z_INHOLE = HOLE_TOP - 0.003 + PEG_LEN - GRIP_BELOW_TOP  # ペグの下端が穴に 3 mm 入った高さ
nominal = torch.tensor([HOLE_XY[0], HOLE_XY[1], TCP_Z0], device=dev)
p0 = tcp().clone()
for i in range(300):
    s = min(1.0, (i + 1) / 240.0)
    step(p0 + (nominal - p0) * s)
home_joint_pos = robot.data.joint_pos.clone()
hole_default = hole.data.default_root_state[:, :7].clone()
print("[R] ready: controller=" + args.controller + " ctrl=" + str(round(1 / dtc)) + "Hz images=" + str(list(cams))
      + " noise=" + str(args.force_noise) + " hole_range_mm=" + str(args.hole_range_mm), flush=True)

sock = None
if args.controller == "remote":
    sock = socket.create_connection(("127.0.0.1", args.port), timeout=120)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

rng = np.random.default_rng(args.seed)
gen = torch.Generator(device="cpu").manual_seed(args.seed)
expert = Expert(TCP_Z_END, TCP_Z_INHOLE, search=args.controller != "blind")
summary = []
for ep in range(args.episodes):
    do_shot = report_cam is not None and ep < args.shots
    t_ep = time.time()
    # --- この回の条件 ---
    rr = args.max_offset_mm / 1000.0 * math.sqrt(rng.random())
    th = 2 * math.pi * rng.random()
    hr = args.hole_range_mm / 1000.0
    hx = HOLE_XY[0] + float(rng.uniform(-hr, hr))
    hy = HOLE_XY[1] + float(rng.uniform(-hr, hr))
    off = torch.tensor([rr * math.cos(th), rr * math.sin(th), 0.0], device=dev)
    start = torch.tensor([hx, hy, TCP_Z0], device=dev) + off
    # --- リセット ---
    S["peg_hold"] = None
    S["base"] = torch.zeros(6, device=dev)
    robot.write_joint_state_to_sim(home_joint_pos, torch.zeros_like(home_joint_pos))
    target[:] = home_joint_pos
    target[:, fj] = 0.55
    hp = hole_default.clone()
    hp[0, 0] = hx
    hp[0, 1] = hy
    hole.write_root_pose_to_sim(hp)
    hole.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    park = torch.zeros(1, 7, device=dev)
    park[0, :3] = torch.tensor([HOLE_XY[0] + 0.10, 0.10, TABLE_H + 0.03], device=dev)
    park[0, 3] = 1.0
    peg.write_root_pose_to_sim(park)
    peg.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    for i in range(110):
        s = min(1.0, (i + 1) / 70.0)
        step(nominal + (start - nominal) * s)
    # --- つかむ ---
    pose = torch.zeros(1, 7, device=dev)
    pose[0, :3] = tcp() + torch.tensor([0.0, 0.0, GRIP_BELOW_TOP - PEG_LEN], device=dev)
    pose[0, 3] = 1.0
    S["peg_hold"] = pose
    target[:, fj] = 0.80
    for _ in range(140):
        step(start)
    S["peg_hold"] = None
    for _ in range(40):
        step(start)
    acc = torch.zeros(6, device=dev)
    for _ in range(30):
        step(start)
        acc += wrench_raw()
    S["base"] = acc / 30
    tcp_start = tcp().clone()
    hole_now = hole.data.root_pos_w[0, :2].cpu().numpy()

    # --- 実行と記録 ---
    expert.reset(start)
    cmd = start.clone()
    if sock is not None:
        send_msg(sock, kind=np.array(0))
        recv_msg(sock)
    ep_dir = os.path.join(args.out, "ep_" + str(ep).zfill(4))
    os.makedirs(ep_dir, exist_ok=True)
    rec = {"tcp": [], "tcp_rel": [], "wrench": [], "finger": [], "action": [], "action_rel": [], "phase": [], "peg_z": []}
    wrench = torch.zeros(6, device=dev)
    n = 0
    outcome = None
    hold = 0
    contact_shot = False
    if do_shot:
        report_shot(os.path.join(args.out, "shot_ep" + str(ep) + "_1_start.png"))
    while n < int(MAX_T / dtc):
        tcp_pos = tcp().clone()
        obs_w = wrench.clone()
        if args.force_noise > 0:
            obs_w[:3] += torch.randn(3, generator=gen).to(dev) * args.force_noise
            obs_w[3:] += torch.randn(3, generator=gen).to(dev) * args.force_noise * 0.05
        finger = float(robot.data.joint_pos[0, fj])
        imgs = grab_images()
        phase_id = -1
        if outcome is None:
            if sock is None:
                phase_id = {"descend": 0, "search": 1, "insert": 2}[expert.phase]
                cmd = expert.act(tcp_pos, obs_w)
                outcome = expert.done
            else:
                state = np.concatenate([(tcp_pos - tcp_start).cpu().numpy(), [finger]]).astype(np.float32)
                send_msg(sock, kind=np.array(1), front=imgs["front"], wrist=imgs["wrist"], state=state,
                         wrench=obs_w.cpu().numpy().astype(np.float32))
                a = torch.tensor(recv_msg(sock)["action"], dtype=torch.float32, device=dev).reshape(3)
                cmd = tcp_start + a
                # 動かしてよい範囲に収める（開始位置から横 12 mm、上 5 mm、下は底まで）
                cmd[0] = torch.clamp(cmd[0], tcp_start[0] - 0.012, tcp_start[0] + 0.012)
                cmd[1] = torch.clamp(cmd[1], tcp_start[1] - 0.012, tcp_start[1] + 0.012)
                cmd[2] = torch.clamp(cmd[2], TCP_Z_END - 0.003, float(tcp_start[2]) + 0.005)
                if HOLE_TOP - float(peg.data.root_pos_w[0, 2]) > HOLE_H - 0.002:
                    outcome = "bottom"
        else:
            hold += 1
        if args.record:
            for k, im in imgs.items():
                Image.fromarray(im).save(os.path.join(ep_dir, k + "_" + str(n).zfill(4) + ".jpg"), quality=92)
        rec["tcp"].append(tcp_pos.cpu().numpy())
        rec["tcp_rel"].append((tcp_pos - tcp_start).cpu().numpy())
        rec["wrench"].append(obs_w.cpu().numpy())
        rec["finger"].append(finger)
        rec["action"].append(cmd.cpu().numpy())
        rec["action_rel"].append((cmd - tcp_start).cpu().numpy())
        rec["phase"].append(phase_id)
        rec["peg_z"].append(float(peg.data.root_pos_w[0, 2]))
        if do_shot and not contact_shot and -float(obs_w[2]) > F_CONTACT and n > 5:
            contact_shot = True
            report_shot(os.path.join(args.out, "shot_ep" + str(ep) + "_2_contact.png"))
        wrench = ctrl_step(cmd)
        n += 1
        if hold >= HOLD_FRAMES:
            break
    for _ in range(12):
        step(cmd)
    depth = HOLE_TOP - float(peg.data.root_pos_w[0, 2])
    success = bool(depth > HOLE_H - 0.002)
    wr = np.array(rec["wrench"])
    info = {"ep": ep, "off_mm": rr * 1000, "off_x_mm": float(off[0]) * 1000, "off_y_mm": float(off[1]) * 1000,
            "hole_xy_cmd": [hx, hy], "hole_xy_sim": [float(hole_now[0]), float(hole_now[1])], "success": success,
            "depth_mm": depth * 1000, "outcome": outcome or "timeout", "frames": n, "time_s": n * dtc,
            "n_search": expert.n_search, "max_push_N": float(-wr[:, 2].min()) if n else 0.0,
            "max_side_N": float(np.abs(wr[:, :2]).max()) if n else 0.0}
    np.savez(os.path.join(ep_dir, "data.npz"), **{k: np.array(v, dtype=np.float32) for k, v in rec.items()})
    with open(os.path.join(ep_dir, "info.json"), "w") as fh:
        json.dump(info, fh)
    summary.append(info)
    print("[R] ep " + str(ep).zfill(3) + " off=" + str(round(info["off_mm"], 2)) + "mm hole=(" + str(round(info["hole_xy_sim"][0], 4))
          + "," + str(round(info["hole_xy_sim"][1], 4)) + ") success=" + str(success) + " depth=" + str(round(info["depth_mm"], 1))
          + "mm outcome=" + info["outcome"] + " frames=" + str(n) + " searches=" + str(expert.n_search)
          + " max_push=" + str(round(info["max_push_N"], 1)) + "N wall=" + str(round(time.time() - t_ep)) + "s", flush=True)
    if do_shot:
        report_shot(os.path.join(args.out, "shot_ep" + str(ep) + "_3_end.png"))
        save_plot(os.path.join(args.out, "shot_ep" + str(ep) + "_plot.png"), rec, info)

if sock is not None:
    send_msg(sock, kind=np.array(2))
    sock.close()
n_ok = sum(r["success"] for r in summary)
meta = {"fps": 1 / dtc, "controller": args.controller, "episodes": len(summary), "success": n_ok, "image_keys": list(cams),
        "img_wh": [args.img_w, args.img_h], "state": "tcp xyz relative to episode start [m], finger joint [rad]",
        "wrench": "Fx,Fy,Fz [N], Tx,Ty,Tz [Nm] at wrist, world frame, tared at episode start (pushed up = negative Fz)",
        "action": "commanded tcp xyz relative to episode start [m]", "force_noise": args.force_noise,
        "hole_range_mm": args.hole_range_mm, "max_offset_mm": args.max_offset_mm, "hole_top_z": HOLE_TOP,
        "arm_kp": args.arm_kp, "grip_kp": args.grip_kp, "f_ema": args.f_ema, "pos_iters": args.pos_iters, "seed": args.seed, "episodes_info": summary}
with open(os.path.join(args.out, "meta.json"), "w") as fh:
    json.dump(meta, fh, indent=1)
print("[R] SUMMARY controller=" + args.controller + " episodes=" + str(len(summary)) + " success=" + str(n_ok)
      + " rate=" + str(round(n_ok / max(1, len(summary)), 2))
      + " mean_frames=" + str(round(float(np.mean([r["frames"] for r in summary]))))
      + " max_push=" + str(round(max(r["max_push_N"] for r in summary), 1)) + "N", flush=True)
print("[R] TIME total=" + str(round(time.time() - TM["t0"])) + "s physics=" + str(round(TM["phys"])) + "s images=" + str(round(TM["img"])) + "s", flush=True)
print("[R] DONE", flush=True)
os._exit(0)
