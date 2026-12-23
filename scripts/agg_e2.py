"""完了した E2 の評価から成功率を集計し、力覚の有無で成功が分かれた回を比較する。"""

import argparse
import csv
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

if __package__:
    from .e2_conditions import CHECKPOINT_FIELDS, conditions, read_results
else:
    from e2_conditions import CHECKPOINT_FIELDS, conditions, read_results


SUMMARY_HEADER = ("group", "policy", "force", "episodes", "success", "success_rate", "latched", "seeds")
PAIR_HEADER = ("group", "policy", "pairs", "force_only", "noforce_only", "p_exact")


class ConflictingResults(ValueError):
    """複数の出力先が矛盾し、どちらを使うか決められない。"""


class DuplicateCondition(ConflictingResults):
    """同じ種の評価が複数あり、集計する出力先を一意に選べない。"""


def check_checkpoint(first, other):
    """同じ重みを使うはずの条件で、学習段階と学習元を照合する。"""
    for field in CHECKPOINT_FIELDS:
        if first[field] != other[field]:
            raise ConflictingResults(f"{first['name']} と {other['name']} で {field} が異なります")


def load_results(root):
    """配置・方策・力覚ごとに、種と回の番号をキーにして結果を保存する。"""
    # ディレクトリ作成直後に中断し、まだ condition.json がない場合も未完了と知らせる。
    runs = sorted(path for path in root.glob("*") if path.is_dir()
                  and (path.name.startswith("e2_") or (path / "condition.json").is_file()))
    if not runs:
        raise ValueError("条件の出力先がありません")
    selected = {}
    # 条件表の重みのパスで照合すれば、同じ重みを使う配置が一部だけでも比較できる。
    ckpt_by_name = {row.name: row.ckpt for rows in conditions().values() for row in rows}
    checkpoints = {}
    for run in runs:
        try:
            condition, episodes = read_results(run)
        except (OSError, ValueError) as exc:
            print(f"{run.name} を集計から除きます。{exc}", file=sys.stderr)
            continue

        # read_results で条件表にある名前と確認済み。cut_front などは途中で区切らない。
        layout, policy, force, seed_tag = run.name.rsplit("_", 3)
        seed = condition["seed"]
        group = layout[3:]
        key = (group, policy, force, seed)
        if key in selected:
            other = selected[key][0]
            raise DuplicateCondition(f"{other.name} と {run.name} でグループ・方策・力覚・種が重複しています")
        first = checkpoints.setdefault(ckpt_by_name[run.name], condition)
        check_checkpoint(first, condition)
        selected[key] = run, seed_tag, episodes

    # 種は condition.json の値で重複を調べてから、名前の末尾とも照合する。
    results = defaultdict(dict)
    for (group, policy, force, seed), (run, seed_tag, episodes) in selected.items():
        if seed_tag != f"s{seed}":
            raise ValueError(f"{run.name} の種が不正です")
        for number, outcome in episodes.items():
            results[group, policy, force][seed, number] = outcome
    return results


def summary_rows(results):
    for key, episodes in sorted(results.items()):
        count = len(episodes)
        success = sum(ok for ok, _ in episodes.values())
        latched = sum(latch for _, latch in episodes.values())
        seeds = sorted({seed for seed, _ in episodes})
        yield (*key, count, success, success / count if count else "", latched, "+".join(map(str, seeds)))


def mcnemar_exact(force_only, noforce_only):
    """不一致の回に限り、二項分布の小さい側の累積確率を 2 倍する。"""
    n = force_only + noforce_only
    k = min(force_only, noforce_only)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


def pair_rows(results):
    for group, policy in sorted({(group, policy) for group, policy, _ in results}):
        force = results.get((group, policy, "force"), {})
        noforce = results.get((group, policy, "noforce"), {})
        # 片方だけにある回は成功率には含め、対の比較からは除く。
        pairs = force.keys() & noforce.keys()
        force_only = sum(force[key][0] and not noforce[key][0] for key in pairs)
        noforce_only = sum(noforce[key][0] and not force[key][0] for key in pairs)
        p = mcnemar_exact(force_only, noforce_only) if pairs else ""
        yield (group, policy, len(pairs), force_only, noforce_only, p)


def write_csv(stream, header, rows):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pair_out", type=Path)
    args = parser.parse_args(argv)
    try:
        # 未作成のパスも比較し、既存ファイルは別名で同じ実体を指す場合も検出する。
        if args.pair_out and (args.out.resolve() == args.pair_out.resolve() or
                              (args.out.exists() and args.pair_out.exists() and args.out.samefile(args.pair_out))):
            raise ValueError("--out と --pair_out には別のファイルを指定してください")
        results = load_results(args.root)
        with args.out.open("w", encoding="utf-8", newline="") as stream:
            write_csv(stream, SUMMARY_HEADER, summary_rows(results))
        pairs = list(pair_rows(results))
        if args.pair_out:
            with args.pair_out.open("w", encoding="utf-8", newline="") as stream:
                write_csv(stream, PAIR_HEADER, pairs)
        write_csv(sys.stdout, PAIR_HEADER, pairs)
    except ConflictingResults as exc:
        print(exc, file=sys.stderr)
        return 3
    except (OSError, KeyError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
