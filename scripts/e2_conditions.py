"""E2 の評価条件を列挙し、学習データに記録されたカメラの指定と照合する。"""

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path
from typing import NamedTuple


class Layout(NamedTuple):
    label: str
    cam: str
    train_blank: tuple
    eval_blank: tuple
    eval_only: bool = False
    plug_usd: str = ""
    training: str = ""
    latch_k: int = 0


# 胴つきの配置では、学習データが違っても同じ部品とカメラを使う。
HOOD_LAYOUT = Layout("hoodwrist", "top", (), (), plug_usd="assets/hood/snap_plug_hood.usda",
                     training="hood_topwrist")

# cut では同じ重みを使い、評価時だけ片方のカメラを黒くする。
GROUPS = {
    "top": (Layout("top", "top", ("wrist",), ("wrist",)),),
    "topwrist": (Layout("topwrist", "top", (), ()),),
    "base": (Layout("base", "base", (), ()),),
    "cut": (
        Layout("cut_front", "base", (), ("front",), eval_only=True),
        Layout("cut_wrist", "base", (), ("wrist",), eval_only=True),
    ),
    "hood": (HOOD_LAYOUT,),
    "hood_more": (HOOD_LAYOUT,),
    "hood_latch": (
        HOOD_LAYOUT._replace(label="hoodk2000", latch_k=2000),
        HOOD_LAYOUT._replace(label="hoodk6000", latch_k=6000),
    ),
    # 3 通りの強さを混ぜて学習した重みを使う。評価時は 4000 も明示して記録する。
    "hood_mix": tuple(
        HOOD_LAYOUT._replace(label=f"hoodmixk{k}", training="hoodmix_topwrist", latch_k=k)
        for k in (2000, 4000, 6000)
    ),
}
SERVER_ARGS = {"act": "--ensemble 0.01", "smolvla": "--n_action_steps 10"}
CAM_ARGS = {
    "base": "",
    "top": "--front_eye 0.30 0.0 0.92 --front_look 0.30 0.0 0.12 --front_focal 48",
}


class Condition(NamedTuple):
    name: str
    ckpt: str
    port: int
    episodes: int
    seed: int
    cam: str
    eval_blank: tuple
    train_blank: tuple
    data: str
    server_args: str
    rollout_cam_args: str
    dataset_name: str
    policy: str
    plug_usd: str = ""
    latch_k: int = 0  # 爪のばねの強さ（N/m）。0 のときはシミュレーターの既定値を使う。

    def tsv(self):
        """シェルで列がずれないよう、空のカメラ一覧は - で表す。"""
        fields = self._asdict()
        # 重みの照合と部品・爪の指定は Python 側で扱い、一覧は従来の 11 列を保つ。
        del fields["dataset_name"], fields["policy"], fields["plug_usd"], fields["latch_k"]
        for key in ("eval_blank", "train_blank"):
            fields[key] = ",".join(camera_names(fields[key])) or "-"
        return "\t".join(map(str, fields.values()))


def camera_names(names):
    """カメラ名の列または TSV の 1 項目を、サーバーの記録順にそろえる。"""
    if isinstance(names, str):
        names = () if names in ("", "-") else names.split(",")
    ordered = tuple(camera for camera in ("front", "wrist") if camera in names)
    if len(ordered) != len(names):
        raise ValueError(f"カメラ名に重複または未知の名前があります {names!r}")
    return ordered


def check_blank(train_blank, eval_blank, eval_only):
    """学習時と評価時のカメラ名の集合を照合する。"""
    train = camera_names(train_blank)
    evaluation = camera_names(eval_blank)
    if eval_only:
        if train or not evaluation:
            raise ValueError("評価時だけ黒くする条件では、学習時は指定なし、評価時は指定ありにしてください")
    elif train != evaluation:
        raise ValueError("学習時と評価時で黒くするカメラが異なります")


def conditions():
    """グループを選ぶ前に全条件にポートを割り当てる。"""
    groups = {}
    port = 5701
    for group, layouts in GROUPS.items():
        groups[group] = []
        policies = ("smolvla",) if group in ("cut", "hood_more", "hood_latch", "hood_mix") else SERVER_ARGS
        seeds = (303, 304) if group == "hood_more" else (301, 302)
        # 配置が複数ある場合は、同じ方策・種・力覚の中で定義順に評価する。
        for policy, seed, force, layout in product(policies, seeds, ("force", "noforce"), layouts):
            check_blank(layout.train_blank, layout.eval_blank, layout.eval_only)
            model = f"{policy}_{force}"
            if layout.cam == "top":
                training = layout.training or f"e2_{layout.label}"
                dataset_name = f"{training}_{force}"
                data = f"data/{dataset_name}"
                ckpt = f"train_runpod/{model}_{training}/checkpoints/020000/pretrained_model"
            else:
                dataset_name = f"ur3e_snap1_{force}"
                data = f"@PROTO@/data/{dataset_name}"
                ckpt = f"@PROTO@/train_runpod/{model}_snap1/checkpoints/last/pretrained_model"
            groups[group].append(Condition(
                f"e2_{layout.label}_{model}_s{seed}", ckpt, port, 50, seed, layout.cam,
                layout.eval_blank, layout.train_blank, data, SERVER_ARGS[policy], CAM_ARGS[layout.cam],
                dataset_name, policy, layout.plug_usd, layout.latch_k,
            ))
            port += 1
    return groups


def find_condition(name):
    for rows in conditions().values():
        for row in rows:
            if row.name == name:
                return row
    raise ValueError(f"不明な条件です {name!r}")


def image_maxima(values):
    """チャンネルごとの最大値を、入れ子の深さによらず順に取り出す。"""
    if not isinstance(values, list) or not values:
        raise ValueError("画像の max が空か、リストではありません")
    for value in values:
        if isinstance(value, list):
            yield from image_maxima(value)
        elif type(value) is int or (type(value) is float and math.isfinite(value)):
            yield value
        else:
            raise ValueError("画像の max に数値以外または非有限値があります")


def check_dataset(row, path):
    """変換時の指定が残っていないデータでも、画像の統計は必ず照合する。"""
    stats = json.loads((path.parent / "meta/stats.json").read_text(encoding="utf-8"))
    blank = []
    for camera in ("front", "wrist"):
        maxima = list(image_maxima(stats[f"observation.images.{camera}"]["max"]))
        if all(value == 0 for value in maxima):
            blank.append(camera)
    expected = list(row.train_blank)
    if blank != expected:
        raise ValueError(f"{row.name} の学習時の指定 {expected} と stats.json が一致しません")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        if row.cam == "base" and not path.is_symlink():
            return "stats.json"
        raise
    if not isinstance(saved, dict) or saved.get("blank_cams") != expected:
        raise ValueError(f"{row.name} の学習時の指定 {expected} と blank_cams.json が一致しません")
    return "blank_cams.json+stats.json"


def read_result_json(path):
    """壊れた記録を見つけたときは、どのファイルか分かるようにする。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        label = f"{path.parent.name}/{path.name}" if path.name == "info.json" else path.name
        raise ValueError(f"{label} を読み取れません") from exc


def expected_state_dim(name):
    """条件名の末尾にある力覚の指定を、起動時と完了記録の確認で共用する。"""
    force = name.rsplit("_", 2)[1]
    return {"force": 10, "noforce": 4}[force]


def is_checkpoint_step(step):
    # 先頭の 0 もディレクトリ名の一部なので、数値に変換しない。
    return isinstance(step, str) and step.isascii() and step.isdecimal()


def check_done(path, name, episodes):
    """再実行と集計で、同じ条件の完了記録だけを受け付ける。"""
    done = read_result_json(path)
    if not isinstance(done, dict) or done.get("name") != name:
        raise ValueError("done.json の name が条件名と一致しません")
    if type(done.get("episodes")) is not int or done["episodes"] != episodes:
        raise ValueError("done.json の episodes が条件の回数と一致しません")
    dim = done.get("server_state_dim")
    expected = expected_state_dim(name)
    if type(dim) is not int or dim != expected:
        raise ValueError(f"done.json の server_state_dim は整数の {expected} が必要です")


CHECKPOINT_FIELDS = ("ckpt_step", "ckpt_dataset_name", "ckpt_policy_type")


def read_results(run, *, row=None, require_done=True):
    """完了の記録前、再開時、集計時に同じ基準で全回を確認する。"""
    try:
        expected = find_condition(run.name)
    except ValueError as exc:
        raise ValueError("条件名の形式が不正です（条件表の name と一致しません）") from exc
    if require_done and not (run / "done.json").is_file():
        raise ValueError("done.json がなく未完了です")
    condition = read_result_json(run / "condition.json")
    if not isinstance(condition, dict) or condition.get("name") != run.name:
        raise ValueError("condition.json の name が出力先と一致しません")
    if expected.plug_usd:
        if condition.get("plug_usd") != expected.plug_usd:
            raise ValueError("condition.json の plug_usd が条件表と一致しません")
    elif "plug_usd" in condition:
        # 既定の部品を使った記録には、空文字や null でもこの項目は存在しない。
        raise ValueError("既定の部品を使う条件の condition.json に plug_usd があります")
    if expected.latch_k:
        latch_k = condition.get("latch_k")
        if type(latch_k) is not int or latch_k != expected.latch_k:
            raise ValueError(f"condition.json の latch_k は整数の {expected.latch_k} が必要です")
    elif "latch_k" in condition:
        raise ValueError("爪の強さが既定の条件の condition.json に latch_k があります")
    count = condition.get("episodes")
    if type(count) is not int or count < 1:
        raise ValueError("condition.json の episodes が正の整数ではありません")
    if type(condition.get("seed")) is not int:
        raise ValueError("condition.json の seed が整数ではありません")
    if not is_checkpoint_step(condition.get("ckpt_step")):
        raise ValueError("condition.json の ckpt_step が数字だけの文字列ではありません")
    # JSON では、黒くするカメラがない場合も空の配列を記録する。欠落は認めない。
    for field, value in (
        ("ckpt_policy_type", expected.policy),
        ("ckpt_dataset_name", expected.dataset_name),
        ("train_blank", list(expected.train_blank)),
        ("eval_blank", list(expected.eval_blank)),
    ):
        if condition.get(field) != value:
            raise ValueError(f"condition.json の {field} が条件表と一致しません")
    if condition.get("train_blank_verified") is not True:
        raise ValueError("condition.json の train_blank_verified が true ではありません")
    if row is not None and (run.name, count, condition["seed"]) != (row.name, row.episodes, row.seed):
        raise ValueError("condition.json の条件名、回数または種が指定と一致しません")
    if require_done:
        check_done(run / "done.json", run.name, count)

    # 件数だけでは、抜けた回の代わりに範囲外の回がある場合を見抜けない。
    files = {path.parent.name: path for path in run.glob("ep_*/info.json") if path.is_file()}
    if len(files) != count or set(files) != {f"ep_{i:04d}" for i in range(count)}:
        raise ValueError(f"回の番号が 0〜{count - 1} と一致しません")
    episodes = {}
    for directory, path in files.items():
        number = int(directory[3:])
        info = read_result_json(path)
        if not isinstance(info, dict) or type(info.get("ep")) is not int or info["ep"] != number:
            raise ValueError(f"{directory}/info.json の ep がディレクトリの番号と一致しません")
        for field in ("success", "latched"):
            if type(info.get(field)) is not bool:
                raise ValueError(f"{directory}/info.json の {field} が真偽値ではありません")
        if info["success"] and not info["latched"]:
            raise ValueError(f"{directory}/info.json で success が true なのに latched が false です")
        episodes[number] = info["success"], info["latched"]
    return condition, episodes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("--groups", nargs="+", choices=GROUPS, default=list(GROUPS))
    check = commands.add_parser("check")
    check.add_argument("name")
    check.add_argument("--dataset_blank_json", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            table = conditions()
            for group in dict.fromkeys(args.groups):
                for row in table[group]:
                    print(row.tsv())
        else:
            check_dataset(find_condition(args.name), args.dataset_blank_json)
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
