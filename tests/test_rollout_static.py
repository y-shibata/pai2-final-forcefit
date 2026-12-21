"""Isaac Lab を起動せず、評価・収集スクリプトの API とカメラの設定を検査する。"""

import ast
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "snap_rollout_batch.py"
SOURCE = SCRIPT.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SCRIPT))
ADM = SCRIPT.with_name("snap_adm.py")
ADM_TREE = ast.parse(ADM.read_text(encoding="utf-8"), filename=str(ADM))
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


def arguments(tree):
    options = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "p.add_argument":
            options[ast.literal_eval(node.args[0])] = {kw.arg: kw.value for kw in node.keywords}
    return options


@pytest.fixture(params=[TREE, ADM_TREE], ids=[SCRIPT.name, ADM.name])
def script(request):
    return request.param


@pytest.fixture
def launch(script):
    return next(node for node in script.body if isinstance(node, ast.With)
                and isinstance(node.items[0].context_expr, ast.Call)
                and ast.unparse(node.items[0].context_expr.func) == "launch_simulation")


def test_lab3_launch_and_physics(script, launch):
    code = ast.unparse(script)
    for removed in ("AppLauncher", "root_physx_view", "body_incoming_joint_wrench_b", "headless",
                    "write_joint_state_to_sim", "set_joint_position_target", "default_root_state"):
        assert removed not in code
    calls = {ast.unparse(node.func) for node in ast.walk(script) if isinstance(node, ast.Call)}
    assert {"add_launcher_args", "JointWrenchSensorCfg", "OvPhysxCfg", "PhysxCfg",
            "OVRTXRendererCfg", "IsaacRtxRendererCfg"} <= calls
    assert "sim_utils.SimulationContext(sim_cfg)" in ast.unparse(launch)
    assert "instantiate(scene_cfg)" in ast.unparse(launch)
    options = arguments(script)
    assert ast.literal_eval(options["--physics"]["choices"]) == ["ovphysx", "isaacsim_physx"]
    assert ast.literal_eval(options["--physics"]["default"]) == "ovphysx"
    # 収集側では取り付け角が固定で、もともと引数がない。
    if script is TREE:
        default = options["--wrist_rot"]["default"]
    else:
        assert "--wrist_rot" not in options
        default = next(node.value for node in ast.walk(script) if isinstance(node, ast.Assign)
                       and ast.unparse(node.targets[0]) == "wrist_rot")
    assert list(ast.literal_eval(default)) == DEFAULTS["--wrist_rot"]


def test_physics_metadata_and_exit_after_done(script, launch):
    meta = next(node for node in launch.body if isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "meta")
    fields = {ast.literal_eval(key): ast.unparse(value) for key, value in zip(meta.value.keys, meta.value.values)}
    assert fields["physics"] == "args.physics"
    save = next(node for node in launch.body if isinstance(node, ast.With)
                and ast.unparse(node.items[0].context_expr) == "open(os.path.join(args.out, 'meta.json'), 'w')")
    assert meta.lineno < save.lineno
    assert "json.dump(meta, fh" in ast.unparse(save)

    # 収集が 0 件の分岐でも、ファイルを閉じた後に同じ順序で終了する。
    endings = [launch.body]
    if script is ADM_TREE:
        empty = next(node for node in launch.body if isinstance(node, ast.If)
                     and ast.unparse(node.test) == "not summary")
        endings.append(empty.body)
    for body in endings:
        assert save.end_lineno < body[-4].lineno
        assert [ast.unparse(stmt) for stmt in body[-4:]] == [
            "print('[R] DONE', flush=True)", "sys.stdout.flush()", "sys.stderr.flush()", "os._exit(0)",
        ]


def test_finger_corners_keep_first_match_in_environment_zero(launch):
    loop = next(node for node in launch.body if isinstance(node, ast.For) and "corners[" in ast.unparse(node))
    assert 'env0_robot = sim.stage.GetPrimAtPath(\'/World/envs/env_0/Robot\')' in ast.unparse(launch)
    assert ast.unparse(loop.iter) == "Usd.PrimRange(env0_robot, Usd.TraverseInstanceProxies())"
    name, guard = loop.body
    assert ast.unparse(name) == "finger_name = prim.GetName()"
    assert isinstance(guard.test.op, ast.And)
    assert [ast.unparse(value) for value in guard.test.values] == [
        "finger_name in ('left_inner_finger', 'right_inner_finger')", "finger_name not in corners",
    ]
    # corners への書き込みは、未登録の名前を見つけた分岐だけにある。
    writes = [node for node in ast.walk(launch) if isinstance(node, ast.Subscript)
              and isinstance(node.ctx, ast.Store) and ast.unparse(node.value) == "corners"]
    assert writes == [guard.body[-1].targets[0]]
    assert ast.unparse(writes[0]) == "corners[finger_name]"


def test_physics_settings_for_both_backends(script):
    # 起動時の経路選択でソルバー設定や GPU の容量が既定値に戻らないようにする。
    settings = next(node.value for node in script.body if isinstance(node, ast.Assign)
                    and ast.unparse(node.targets[0]) == "physics_options")
    assert {kw.arg: ast.unparse(kw.value) for kw in settings.keywords} == {
        "solver_type": "1", "max_position_iteration_count": "args.pos_iters",
        "max_velocity_iteration_count": "1", "bounce_threshold_velocity": "0.2",
        "friction_offset_threshold": "0.01", "friction_correlation_distance": "0.00625",
        "gpu_max_rigid_contact_count": "2 ** 23", "gpu_max_rigid_patch_count": "2 ** 23",
        "gpu_collision_stack_size": "2 ** 28", "gpu_max_num_partitions": "1",
    }
    sim = next(node for node in ast.walk(script) if isinstance(node, ast.Call)
               and ast.unparse(node.func) == "SimulationCfg")
    physics = next(kw.value for kw in sim.keywords if kw.arg == "physics")
    renderer = next(node.body[0].value for node in script.body if isinstance(node, ast.FunctionDef)
                    and node.name == "camera_renderer")
    assert ast.unparse(physics.test) == ast.unparse(renderer.test) == "args.physics == 'ovphysx'"
    assert ast.unparse(physics.body) == "OvPhysxCfg(**physics_options)"
    assert ast.unparse(physics.orelse) == "PhysxCfg(**physics_options)"
    assert ast.unparse(renderer.body) == "OVRTXRendererCfg()"
    assert ast.unparse(renderer.orelse) == "IsaacRtxRendererCfg()"


def test_pose_boundaries(script):
    code = ast.unparse(script)
    # 7 成分の姿勢は xyz と xyzw。退避時と把持時の w は末尾にある。
    assert "park[:, 6] = 1.0" in code
    assert "pose[:, 6] = 1.0" in code
    assert "hole.data.default_root_pose.torch.clone()" in code
    assert "xyzw_to_wxyz(peg.data.root_quat_w.torch[0])" in code
    assert "xyzw_to_wxyz(hole.data.body_quat_w.torch[0, bi])" in code
    if script is ADM_TREE:
        assert "identity = torch.tensor([0.0, 0.0, 0.0, 1.0]" in code
        assert "hp[i, 3:7] = torch.tensor(wxyz_to_xyzw(q_t)" in code


def test_sensor_and_ik_updates(script):
    functions = {node.name: node for node in ast.walk(script) if isinstance(node, ast.FunctionDef)}
    step = ast.unparse(functions["step"])
    assert "robot.data.body_com_jacobian_w.torch[:, ee_row, :, arm_cols]" in step
    assert "ee_row = ee - 1 if robot.is_fixed_base else ee" in ast.unparse(script)
    assert step.index("sim.step(") < step.index("wrist_sensor.update(dt)")
    for asset in ("robot", "hole"):
        assert f"{asset}.actuators.target_command.set_position_index(value=" in step
    raw = ast.unparse(functions["wrench_raw"])
    assert "wrench_to_world(" in raw
    assert "data.force.torch[:, wrist_id]" in raw
    assert "data.torque.torch[:, wrist_id]" in raw
    assert "robot.data.body_quat_w.torch[:, w3]" in raw


def test_lab3_camera_boundary(script):
    calls = [node for node in ast.walk(script) if isinstance(node, ast.Call)]
    cameras = [node for node in calls if ast.unparse(node.func) == "CameraCfg"]
    assert len(cameras) == 3
    for camera in cameras:
        assert any(kw.arg == "renderer_cfg" and ast.unparse(kw.value) == "camera_renderer()"
                   for kw in camera.keywords)
    offset = next(node for node in calls if ast.unparse(node.func) == "CameraCfg.OffsetCfg")
    assert {kw.arg: ast.unparse(kw.value) for kw in offset.keywords}["rot"] == "wxyz_to_xyzw(wrist_rot)"
    assert "c.data.output['rgb'].torch[..., :3]" in ast.unparse(script)


def test_only_wrist_camera_updates_pose(script):
    # 代入先で手首カメラを特定し、ほかのカメラでは引数の指定自体がないことを確かめる。
    wrist = next(node.value for node in ast.walk(script) if isinstance(node, ast.Assign)
                 and ast.unparse(node.targets[0]) == "scene_cfg.wrist")
    updates = [(node, ast.unparse(kw.value)) for node in ast.walk(script)
               if isinstance(node, ast.Call) and ast.unparse(node.func) == "CameraCfg"
               for kw in node.keywords if kw.arg == "update_latest_camera_pose"]
    assert updates == [(wrist, "True")]


def test_camera_arguments():
    options = arguments(TREE)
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
    for unused in ("data.pos_w", "quat_w_ros", "check_wrist_motion",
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
    meta = next(node.value for node in ast.walk(TREE)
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
    assert "orientations=wxyz_to_xyzw(orientations)" in ast.unparse(TREE)


def test_visibility_uses_current_link_pose():
    log = next(node for node in ast.walk(TREE) if isinstance(node, ast.FunctionDef) and node.name == "log_visibility")
    compose = next(node for node in ast.walk(log) if isinstance(node, ast.Call)
                   and ast.unparse(node.func) == "vis_metric.compose_camera_pose")
    assert [ast.unparse(arg) for arg in compose.args] == [
        "robot.data.body_pos_w.torch[:, ee].cpu().numpy()",
        "xyzw_to_wxyz(robot.data.body_quat_w.torch[:, ee]).cpu().numpy()",
        "args.wrist_pos", "wrist_rot",
    ]
    assert "data.intrinsic_matrices.torch" in ast.unparse(log)
    assert "data.output['distance_to_image_plane'].torch" in ast.unparse(log)
    # 制御ループ内で撮影してから次の物理ステップに進むまでに投影する。
    loop = next(node for node in ast.walk(TREE) if isinstance(node, ast.While) and "MAX_N" in ast.unparse(node.test))
    lines = {ast.unparse(node.func): node.lineno for node in ast.walk(loop) if isinstance(node, ast.Call)}
    assert lines["grab_images"] < lines["log_visibility"] < lines["ctrl_step"]


def test_visibility_rejects_cutaway_before_launch():
    branch = next(node for node in TREE.body if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "args.vis_log and args.cutaway")
    assert any(isinstance(node, ast.Call) and ast.unparse(node.func) == "p.error" for node in ast.walk(branch))
    launcher = next(node for node in ast.walk(TREE) if isinstance(node, ast.Call)
                    and ast.unparse(node.func) == "launch_simulation")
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
