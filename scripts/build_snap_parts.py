"""カチッとはまるコネクタ（はめ込み式）の部品を作る。

受け側: 四角い穴（11.3 mm 角・深さ 11.3 mm）の左右に、ばねで内側へ押される爪が 1 つずつある。
  爪は実物のはめ込みと同じ形: 入口側は斜面（押すと開く）、奥側は水平の掛かり面（引いても開かない）。
差し込み側: 直径 8 mm・長さ 50 mm の軸の先端に、直径 11 mm・高さ 3 mm の段（頭）がある。
頭が斜面を押して爪を開き、通り過ぎた瞬間に爪が戻って頭の上に掛かる（カチッとはまる）。
爪は硬い部品とばね付きの直動関節で作る（FORGE と同じ考え方）。

使い方: ./isaaclab.sh -p build_snap_parts.py --out <assets の場所>
"""
import argparse
import os

from isaaclab.app import AppLauncher

from plug_hood import hood_box

BORE_D = 0.0113        # 穴の深さ
SHAFT_R, SHAFT_L = 0.004, 0.050

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--hood_w", type=float, default=0.0, help="正方形の胴の一辺（m）。0 なら胴を付けない")
p.add_argument("--hood_z0", type=float, default=0.015, help="差し込み側の先端から胴の下面までの高さ（m）")
p.add_argument("--hood_t", type=float, default=0.006, help="胴の厚さ（m）")
p.add_argument("--plug_name", default="snap_plug.usda",
               help="--out に保存する差し込み側のファイル名（.usda）。胴を付けるときは snap_plug.usda 以外を指定")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
try:
    hood = hood_box(args.hood_w, args.hood_z0, args.hood_t, args.plug_name, SHAFT_R, SHAFT_L, BORE_D)
except ValueError as error:
    p.error(str(error))
args.headless = True
app = AppLauncher(args).app

from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

BORE = 0.0113          # 穴の一辺
SOCK_H = 0.020         # 受け側の高さ
WALL = 0.008           # 壁の厚さ
CATCH_DEPTH = 0.008    # 爪の掛かり面の深さ（上面から）
LATCH_P = 0.0015       # 爪が穴の中へ出ている量
LATCH_H = 0.004        # 斜面の高さ
LATCH_T = 0.005        # 爪の胴（壁の中に隠れる部分）の奥行き
LATCH_W = 0.004        # 爪の幅
HEAD_R, HEAD_H = 0.0055, 0.003
LEAD_R, LEAD_H = 0.0045, 0.001   # 先端の導入の斜面（先端の半径と高さ）。実物のコネクタの先端の面取りに当たる

half = BORE / 2
outer = BORE + 2 * WALL
zc = SOCK_H - BORE_D / 2
floor_h = SOCK_H - BORE_D
lz = SOCK_H - CATCH_DEPTH
os.makedirs(args.out, exist_ok=True)

# 爪の形（くさび）。原点は壁の面・掛かり面の高さ。-x が穴の内側、+z が入口側
w = LATCH_W / 2
vs = [(-LATCH_P, -w, 0), (0, -w, LATCH_H), (LATCH_T, -w, LATCH_H), (LATCH_T, -w, 0),
      (-LATCH_P, w, 0), (0, w, LATCH_H), (LATCH_T, w, LATCH_H), (LATCH_T, w, 0)]
fs = [(1, 2, 3), (1, 3, 4), (5, 7, 6), (5, 8, 7), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 8), (3, 8, 4), (4, 8, 5), (4, 5, 1)]
with open(os.path.join(args.out, "snap_latch.obj"), "w") as fh:
    for v in vs:
        fh.write("v %g %g %g\n" % v)
    for f in fs:
        fh.write("f %d %d %d\n" % f)

INERT = '<inertial><mass value="0.05"/><origin xyz="0 0 0"/><inertia ixx="1e-5" iyy="1e-5" izz="1e-5" ixy="0" ixz="0" iyz="0"/></inertial>'


def part(name, size, xyz):
    # 壁と床は 1 枚ずつ別の部品にする（1 つの部品にまとめると、穴がふさがった塊として扱われる）
    g = '<origin xyz="0 0 0" rpy="0 0 0"/><geometry><box size="%g %g %g"/></geometry>' % size
    return ('<link name="%s">%s<visual>%s<material name="m_%s"><color rgba="0.55 0.57 0.60 1"/></material></visual><collision>%s</collision></link>'
            '<joint name="%s_fix" type="fixed"><parent link="base"/><child link="%s"/><origin xyz="%g %g %g" rpy="0 0 0"/></joint>'
            ) % (name, INERT, g, name, g, name, name, xyz[0], xyz[1], xyz[2])


def latch(name, sx, yaw):
    g = '<geometry><mesh filename="snap_latch.obj"/></geometry>'
    return ('<link name="%s"><inertial><mass value="0.01"/><origin xyz="0 0 0"/>'
            '<inertia ixx="1e-7" iyy="1e-7" izz="1e-7" ixy="0" ixz="0" iyz="0"/></inertial>'
            '<visual>%s<material name="m_%s"><color rgba="0.95 0.35 0.05 1"/></material></visual><collision>%s</collision></link>'
            '<joint name="%s_joint" type="prismatic"><parent link="base"/><child link="%s"/>'
            '<origin xyz="%g 0 %g" rpy="0 0 %g"/><axis xyz="1 0 0"/>'
            '<limit lower="0" upper="0.003" effort="200" velocity="2"/></joint>') % (name, g, name, g, name, name, sx * half, lz, yaw)


urdf = '<?xml version="1.0"?><robot name="snap_socket"><link name="base">' + INERT + "</link>"
urdf += part("floor", (outer, outer, floor_h), (0, 0, floor_h / 2))
urdf += part("wall_xp", (WALL, outer, BORE_D), (half + WALL / 2, 0, zc))
urdf += part("wall_xn", (WALL, outer, BORE_D), (-half - WALL / 2, 0, zc))
urdf += part("wall_yp", (BORE, WALL, BORE_D), (0, half + WALL / 2, zc))
urdf += part("wall_yn", (BORE, WALL, BORE_D), (0, -half - WALL / 2, zc))
urdf += latch("latch_p", 1.0, 0.0) + latch("latch_n", -1.0, 3.14159265) + "</robot>"
urdf_path = os.path.join(args.out, "snap_socket.urdf")
with open(urdf_path, "w") as fh:
    fh.write(urdf)
conv = UrdfConverter(UrdfConverterCfg(
    asset_path=urdf_path, usd_dir=os.path.join(args.out, "snap_socket"), usd_file_name="snap_socket.usd", fix_base=True,
    merge_fixed_joints=False, force_usd_conversion=True, make_instanceable=False,
    joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=4000.0, damping=10.0))))
print("[B] socket usd: " + conv.usd_path, flush=True)

# 爪だけ摩擦を小さくする（相手との組み合わせは小さいほうを使う）
stage = Usd.Stage.Open(conv.usd_path)
root = stage.GetDefaultPrim()
mat = UsdShade.Material.Define(stage, root.GetPath().AppendChild("latch_material"))
pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
pm.CreateStaticFrictionAttr(0.1)
pm.CreateDynamicFrictionAttr(0.1)
pm.CreateRestitutionAttr(0.0)
px = PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
px.CreateFrictionCombineModeAttr("min")
for prim in stage.Traverse():
    if prim.GetName() in ("latch_p", "latch_n") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
        print("[B]  bound low friction: " + str(prim.GetPath()), flush=True)
stage.GetRootLayer().Save()

# 差し込み側（硬い物体 1 つ。原点は先端の中心）
plug_path = os.path.join(args.out, args.plug_name)
st = Usd.Stage.CreateNew(plug_path)
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
body = UsdGeom.Xform.Define(st, "/plug")
st.SetDefaultPrim(body.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.02)
import math

c = UsdGeom.Cylinder.Define(st, "/plug/shaft")
c.CreateRadiusAttr(SHAFT_R)
c.CreateHeightAttr(SHAFT_L)
c.CreateAxisAttr("Z")
c.CreateExtentAttr([(-SHAFT_R, -SHAFT_R, -SHAFT_L / 2), (SHAFT_R, SHAFT_R, SHAFT_L / 2)])
c.AddTranslateOp().Set(Gf.Vec3d(0, 0, SHAFT_L / 2))
c.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.85, 0.1)])
UsdPhysics.CollisionAPI.Apply(c.GetPrim())
# 頭: 先端 1 mm は斜面、その上 2 mm は円筒。凸形なので 1 つの凸包で表せる（頂点は 60 個 = GPU の上限 64 以内）
SEG = 20
rings = [(LEAD_R, 0.0), (HEAD_R, LEAD_H), (HEAD_R, HEAD_H)]
pts = [Gf.Vec3f(r * math.cos(2 * math.pi * k / SEG), r * math.sin(2 * math.pi * k / SEG), z) for r, z in rings for k in range(SEG)]
counts, idx = [], []
counts.append(SEG); idx += list(range(SEG - 1, -1, -1))
for j in range(2):
    for k in range(SEG):
        k2 = (k + 1) % SEG
        counts.append(4); idx += [j * SEG + k, j * SEG + k2, (j + 1) * SEG + k2, (j + 1) * SEG + k]
counts.append(SEG); idx += list(range(2 * SEG, 3 * SEG))
m = UsdGeom.Mesh.Define(st, "/plug/head")
m.CreatePointsAttr(pts)
m.CreateFaceVertexCountsAttr(counts)
m.CreateFaceVertexIndicesAttr(idx)
m.CreateSubdivisionSchemeAttr("none")
m.CreateExtentAttr([(-HEAD_R, -HEAD_R, 0), (HEAD_R, HEAD_R, HEAD_H)])
m.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.45, 0.9)])
UsdPhysics.CollisionAPI.Apply(m.GetPrim())
UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")
if hood is not None:
    # 一辺 1 m の立方体を中心に配置し、各軸の倍率で胴の寸法に合わせる。
    size, center = hood
    box = UsdGeom.Cube.Define(st, "/plug/hood")
    box.CreateSizeAttr(1.0)
    box.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
    box.AddTranslateOp().Set(Gf.Vec3d(*center))
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    box.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.75, 0.35)])
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
st.GetRootLayer().Save()
print("[B] plug usd: " + plug_path, flush=True)
print("[B] DONE", flush=True)
os._exit(0)
