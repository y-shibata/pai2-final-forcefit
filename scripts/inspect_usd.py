"""UR10e の公式モデルで、Robotiq 2F-85 がどう取り付けられているかを調べる。"""
import argparse
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("--robot", default="ur10e")
p.add_argument("--gripper", default="Robotiq_2f_85")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args(); args.headless = True
app = AppLauncher(args).app
from pxr import Usd, UsdPhysics, UsdGeom
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
usd = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/{args.robot}/{args.robot}.usd"
st = Usd.Stage.Open(usd)
dp = st.GetDefaultPrim()
print("[U] default prim", dp.GetPath(), flush=True)
vs = dp.GetVariantSets()
for n in vs.GetNames():
    print(f"[U] variant {n}: {vs.GetVariantSet(n).GetVariantNames()} now={vs.GetVariantSet(n).GetVariantSelection()}", flush=True)
if args.gripper and "Gripper" in vs.GetNames():
    vs.GetVariantSet("Gripper").SetVariantSelection(args.gripper)
print("[U] layers:", flush=True)
for l in st.GetUsedLayers():
    print("   ", l.identifier[-110:], flush=True)
print("[U] top-level children:", [c.GetName() for c in dp.GetChildren()], flush=True)
for prim in st.Traverse():
    if prim.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(prim)
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        extra = ""
        if prim.IsA(UsdPhysics.FixedJoint) or "flange" in str(b0) + str(b1) or "wrist_3" in str(b0) + str(b1):
            extra = f" lp0={j.GetLocalPos0Attr().Get()} lr0={j.GetLocalRot0Attr().Get()} lp1={j.GetLocalPos1Attr().Get()} lr1={j.GetLocalRot1Attr().Get()}"
        print(f"[J] {prim.GetTypeName()} {prim.GetPath()} b0={b0} b1={b1}{extra}", flush=True)
for prim in st.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        x = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
        print(f"[B] {prim.GetPath()} world={tuple(round(v,4) for v in x)}", flush=True)
app.close()
