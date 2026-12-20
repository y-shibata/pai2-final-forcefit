"""Isaac Lab を起動せず、評価スクリプトの構文とカメラの設定を検査する。"""

import ast
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "scripts" / "snap_rollout_batch.py"
SOURCE = SCRIPT.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SCRIPT))
DEFAULTS = {
    "--front_eye": [0.47, -0.17, 0.24],
    "--front_look": [0.30, 0.0, 0.15],
    "--front_focal": 24.0,
    "--wrist_pos": [0.07, 0.0, 0.03],
    "--wrist_rot": [0.9763, 0.0, -0.2164, 0.0],
    "--wrist_focal": 12.0,
    "--vis_log": False,
    "--vis_tol_mm": 3.0,
}


def test_camera_arguments():
    options = {}
    for node in ast.walk(TREE):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "p.add_argument":
            options[ast.literal_eval(node.args[0])] = {kw.arg: kw.value for kw in node.keywords}
    for flag, default in DEFAULTS.items():
        kwargs = options[flag]
        assert ast.literal_eval(kwargs["default"]) == default, flag
        if flag == "--vis_log":
            assert ast.literal_eval(kwargs["action"]) == "store_true"
        else:
            assert ast.unparse(kwargs["type"]) == "float"
        if isinstance(default, list):
            assert ast.literal_eval(kwargs["nargs"]) == len(default)


def test_visibility_calls_and_camera_poses():
    calls = [node for node in ast.walk(TREE) if isinstance(node, ast.Call)]
    names = {ast.unparse(node.func) for node in calls}
    assert {"vis_metric.socket_top_points", "vis_metric.project_points", "vis_metric.classify_points",
            "vis_metric.visibility_fractions", "vis_metric.look_at_ros", "vis_metric.overlay_points",
            "vis_metric.compose_camera_pose"} <= names
    # 姿勢はスクリプトで求め、センサーには通常どおり画像と内部行列を任せる。
    for unused in ("update_latest_camera_pose", "data.pos_w", "quat_w_ros", "check_wrist_motion",
                   "first_poses", "last_poses"):
        assert unused not in SOURCE
    cameras = [node for node in calls if ast.unparse(node.func) == "CameraCfg"]
    assert sum(kw.arg == "data_types" and ast.unparse(kw.value) == "data_types"
               for node in cameras for kw in node.keywords) == 2


def test_visibility_is_optional():
    assignments = {ast.unparse(node.targets[0]): node.value for node in ast.walk(TREE)
                   if isinstance(node, ast.Assign)}
    need_images = assignments["NEED_IMAGES"]
    assert isinstance(need_images.op, ast.Or)
    assert "args.vis_log" in [ast.unparse(value) for value in need_images.values]
    types = assignments["data_types"]
    assert ast.unparse(types.test) == "args.vis_log"
    assert ast.literal_eval(types.body) == ["rgb", "distance_to_image_plane"]
    assert ast.literal_eval(types.orelse) == ["rgb"]
    # 記録を始める処理と毎フレームの追記は、どちらもフラグの内側にある。
    guarded = {ast.unparse(call.func) for node in ast.walk(TREE)
               if isinstance(node, ast.If) and ast.unparse(node.test) == "args.vis_log"
               for stmt in node.body for call in ast.walk(stmt) if isinstance(call, ast.Call)}
    assert {"vis_metric.socket_top_points", "log_visibility"} <= guarded


def test_camera_metadata():
    meta = next(node.value for node in TREE.body
                if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "meta")
    fields = {ast.literal_eval(key): ast.unparse(value) for key, value in zip(meta.keys, meta.values)}
    for flag in DEFAULTS:
        key = flag[2:]
        assert fields[key] == "args." + key
    assert fields["wrist_rot_used"] == "wrist_rot"


def test_default_wrist_rotation_is_preserved():
    # 同じ 4 成分を明示したときも、既定値なら正規化を通らない。
    branch = next(node for node in TREE.body if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "args.wrist_rot == p.get_default('wrist_rot')")
    assert ast.unparse(branch.body[0]) == "wrist_rot = tuple(args.wrist_rot)"
    assert "x / wrist_norm for x in args.wrist_rot" in ast.unparse(branch.orelse[0])
    offset = next(node for node in ast.walk(TREE) if isinstance(node, ast.Call)
                  and ast.unparse(node.func) == "CameraCfg.OffsetCfg")
    assert {kw.arg: ast.unparse(kw.value) for kw in offset.keywords}["rot"] == "wrist_rot"


def test_visibility_uses_current_link_pose():
    log = next(node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name == "log_visibility")
    compose = next(node for node in ast.walk(log) if isinstance(node, ast.Call)
                   and ast.unparse(node.func) == "vis_metric.compose_camera_pose")
    assert [ast.unparse(arg) for arg in compose.args] == [
        "robot.data.body_pos_w[:, ee].cpu().numpy()", "robot.data.body_quat_w[:, ee].cpu().numpy()",
        "args.wrist_pos", "wrist_rot",
    ]
    assert "data.intrinsic_matrices" in ast.unparse(log)
    # 制御ループ内で撮影してから次の物理ステップに進むまでに投影する。
    loop = next(node for node in ast.walk(TREE) if isinstance(node, ast.While) and "MAX_N" in ast.unparse(node.test))
    lines = {ast.unparse(node.func): node.lineno for node in ast.walk(loop) if isinstance(node, ast.Call)}
    assert lines["grab_images"] < lines["log_visibility"] < lines["ctrl_step"]


def test_visibility_rejects_cutaway_before_launch():
    branch = next(node for node in TREE.body if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "args.vis_log and args.cutaway")
    assert any(isinstance(node, ast.Call) and ast.unparse(node.func) == "p.error" for node in ast.walk(branch))
    launcher = next(node for node in ast.walk(TREE) if isinstance(node, ast.Call)
                    and ast.unparse(node.func) == "AppLauncher")
    assert branch.lineno < launcher.lineno


def test_overlay_frames_and_destination():
    # 報告用の撮影を有効にしていなくても、同じ条件で初回接触を記録する。
    contact = next(node.value for node in ast.walk(TREE) if isinstance(node, ast.Assign)
                   and ast.unparse(node.targets[0]) == "contact_now")
    # 括弧の出力形式に依存しないよう、各条件と論理演算子を別々に確認する。
    assert isinstance(contact.op, ast.And)
    assert [ast.unparse(value) for value in contact.values] == [
        "do_shot or args.vis_log", "not contact_shot", "-float(obs_np[args.shot_env, 2]) > F_CONTACT", "n > 5",
    ]
    save = next(node for node in ast.walk(TREE) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "args.vis_log and shot_points")
    code = ast.unparse(save)
    assert "i = args.shot_env" in code
    frames = next(node.test for node in save.body if isinstance(node, ast.If))
    assert isinstance(frames.op, ast.Or)
    assert [ast.unparse(value) for value in frames.values] == ["n == 0", "contact_now", "fin[i]", "n + 1 == MAX_N"]
    assert "vis_metric.overlay_points(imgs[name][i], u, v, labels)" in code
    assert "ep_dirs[i]" in code and "vis_{name}_{n:04d}.png" in code
