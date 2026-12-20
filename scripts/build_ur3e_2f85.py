"""UR3e の公式モデルに Robotiq 2F-85 を固定の継ぎ手でつないだ USD を作る（UR10e の公式構成と同じつなぎ方）。"""
import argparse, os
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args(); args.headless = True
app = AppLauncher(args).app
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

UR = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur3e/ur3e.usd"
GR = f"{ISAAC_NUCLEUS_DIR}/Robots/Robotiq/2F-85/Robotiq_2F_85_edit.usd"
if os.path.exists(args.out):
    os.remove(args.out)
st = Usd.Stage.CreateNew(args.out)
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
root = st.DefinePrim("/ur3e", "Xform")
st.SetDefaultPrim(root)
root.GetReferences().AddReference(UR)

# 手首の先（wrist_3_link）の位置と向きに合わせてグリッパーを置く
w3 = st.GetPrimAtPath("/ur3e/wrist_3_link")
m_w3 = UsdGeom.Xformable(w3).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
# UR10e の公式構成: 継ぎ手の body1 側の回転 lr1 = (w=0.7071, z=0.7071) → グリッパー基部 = 手首 × inverse(lr1)
q1 = Gf.Quatd(0.70710677, Gf.Vec3d(0, 0, 0.70710677))
m_j1 = Gf.Matrix4d().SetRotate(Gf.Rotation(q1))
m_g = m_j1.GetInverse() * m_w3
ee = UsdGeom.Xform.Define(st, "/ur3e/ee_link")
ee.AddTransformOp().Set(m_g)
g = st.DefinePrim("/ur3e/ee_link/Robotiq_2F_85", "Xform")
g.GetReferences().AddReference(GR)

# グリッパー側の「世界に固定する継ぎ手」と多関節の根の指定を外す（腕と 1 つの多関節にするため）
removed = []
for prim in Usd.PrimRange(g):
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        prim.RemoveAPI(UsdPhysics.ArticulationRootAPI); removed.append(f"ArticulationRootAPI@{prim.GetPath()}")
    for api in ("PhysxArticulationAPI",):
        if api in prim.GetAppliedSchemas():
            prim.RemoveAppliedSchema(api); removed.append(f"{api}@{prim.GetPath()}")
    if prim.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(prim)
        if not j.GetBody0Rel().GetTargets() or not j.GetBody1Rel().GetTargets():
            prim.SetActive(False); removed.append(f"joint-off@{prim.GetPath()}")
print("[BLD] removed:", removed, flush=True)

base = None
for prim in Usd.PrimRange(g):
    if prim.GetName() == "base_link" and prim.HasAPI(UsdPhysics.RigidBodyAPI):
        base = prim; break
print("[BLD] gripper base:", base.GetPath() if base else None, flush=True)
fj = UsdPhysics.FixedJoint.Define(st, "/ur3e/joints/ee_joint")
fj.CreateBody0Rel().SetTargets([w3.GetPath()])
fj.CreateBody1Rel().SetTargets([base.GetPath()])
fj.CreateLocalPos0Attr().Set(Gf.Vec3f(0, 0, 0)); fj.CreateLocalRot0Attr().Set(Gf.Quatf(1, 0, 0, 0))
fj.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0)); fj.CreateLocalRot1Attr().Set(Gf.Quatf(0.70710677, 0, 0, 0.70710677))
st.GetRootLayer().Save()
n_body = sum(1 for x in st.Traverse() if x.HasAPI(UsdPhysics.RigidBodyAPI))
n_joint = sum(1 for x in st.Traverse() if x.IsA(UsdPhysics.Joint) and x.IsActive())
roots = [str(x.GetPath()) for x in st.Traverse() if x.HasAPI(UsdPhysics.ArticulationRootAPI)]
print(f"[BLD] saved {args.out} bodies={n_body} joints={n_joint} articulation roots={roots}", flush=True)
app.close()
