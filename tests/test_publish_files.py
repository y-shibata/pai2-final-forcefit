"""公開する文書と E2 の集計表を、シミュレーターを起動せずに検査する。"""

import csv
import math
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]

# 部品ごとに配置と方策を明記し、表の取り違えや両方の表からの行の欠落を検出する。
EXPECTED = {
    "nohood": {
        ("base", "act"),
        ("base", "smolvla"),
        ("cut_front", "smolvla"),
        ("cut_wrist", "smolvla"),
        ("top", "act"),
        ("top", "smolvla"),
        ("topwrist", "act"),
        ("topwrist", "smolvla"),
    },
    "hood": {
        ("hoodwrist", "act"),
        ("hoodwrist", "smolvla"),
        ("hoodk2000", "smolvla"),
        ("hoodk6000", "smolvla"),
        ("hoodmixk2000", "smolvla"),
        ("hoodmixk4000", "smolvla"),
        ("hoodmixk6000", "smolvla"),
    },
}

MIT_LICENSE = """MIT License

Copyright (c) 2026 The pai2-final-forcefit authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def test_license():
    assert (ROOT / "LICENSE").read_text(encoding="utf-8") == MIT_LICENSE


def read_rows(filename, header, key_columns):
    """列の順番と数を調べ、同じキーの行を上書きする前に重複を検出する。"""
    rows = {}
    with (ROOT / filename).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == header.split(",")
        for row in reader:
            assert None not in row and None not in row.values(), (filename, reader.line_num)
            key = tuple(row[column] for column in key_columns)
            assert key not in rows, (filename, key)
            rows[key] = row
    return rows


def read_summary(part):
    return read_rows(
        f"results/e2_{part}.csv",
        "group,policy,force,episodes,success,success_rate,latched,seeds",
        ("group", "policy", "force"),
    )


def read_pairs(part):
    return read_rows(
        f"results/e2_{part}_pairs.csv",
        "group,policy,pairs,force_only,noforce_only,p_exact",
        ("group", "policy"),
    )


@pytest.mark.parametrize("part", EXPECTED)
def test_summary(part):
    rows = read_summary(part)
    assert set(rows) == {
        (group, policy, force)
        for group, policy in EXPECTED[part]
        for force in ("force", "noforce")
    }
    for key, row in rows.items():
        episodes = int(row["episodes"])
        success = int(row["success"])
        latched = int(row["latched"])
        assert episodes > 0, key
        assert 0 <= success <= latched <= episodes, key
        assert float(row["success_rate"]) == success / episodes, key


@pytest.mark.parametrize("part", EXPECTED)
def test_pairs(part):
    summary = read_summary(part)
    rows = read_pairs(part)
    assert set(rows) == EXPECTED[part]
    assert set(rows) == {(group, policy) for group, policy, _ in summary}
    for (group, policy), row in rows.items():
        force = summary[group, policy, "force"]
        noforce = summary[group, policy, "noforce"]
        pairs = int(row["pairs"])
        force_only = int(row["force_only"])
        noforce_only = int(row["noforce_only"])
        assert pairs == int(force["episodes"]) == int(noforce["episodes"]), row
        assert force_only >= 0 and noforce_only >= 0, row
        assert force_only + noforce_only <= pairs, row
        # 両方で成功した組は差を取ると相殺される。
        assert int(force["success"]) - int(noforce["success"]) == force_only - noforce_only, row
        both = int(force["success"]) - force_only
        assert 0 <= both <= pairs - force_only - noforce_only, row

        if row["p_exact"] == "":
            assert pairs == 0, row
            continue
        # 成否が分かれた n 組のうち、少ない側が k 組以下になる確率を 2 倍する。
        n = force_only + noforce_only
        k = min(force_only, noforce_only)
        ways = sum(math.comb(n, i) for i in range(k + 1))
        expected_p = min(1.0, 2 * ways / 2**n)
        assert math.isclose(float(row["p_exact"]), expected_p, rel_tol=1e-9), row


def read_smolvla_table(readme):
    """指定の節にある表を 1 つだけ読み、列の意味と順番も確認する。"""
    heading = "\n### SmolVLA の結果\n"
    assert readme.count(heading) == 1
    section = readme.split(heading)[1].split("\n#", 1)[0]
    # 表の途中に空行が入って分断された場合も見逃さない。
    blocks = [block for block in section.split("\n\n") if "|" in block]
    assert len(blocks) == 1
    table = []
    for line in blocks[0].splitlines():
        assert line.startswith("|") and line.endswith("|")
        table.append(tuple(cell.strip() for cell in line[1:-1].split("|")))

    assert len(table) >= 2
    assert table[0] == ("`group`", "力覚あり", "力覚なし", "ありのみ", "なしのみ", "`p_exact`")
    assert len(table[1]) == 6 and all(re.fullmatch(r":?-+:?", cell) for cell in table[1])
    return table[2:]


def test_readme_smolvla_results():
    expected = []
    for part in EXPECTED:
        summary = read_summary(part)
        for (group, policy), row in read_pairs(part).items():
            if policy != "smolvla":
                continue
            force = summary[group, policy, "force"]
            noforce = summary[group, policy, "noforce"]
            expected.append((
                f"`{group}`",
                f"{force['success']}/{force['episodes']}",
                f"{noforce['success']}/{noforce['episodes']}",
                row["force_only"], row["noforce_only"], row["p_exact"],
            ))

    # 行順だけを無視し、重複や p 値の丸めも検出する。
    actual = read_smolvla_table((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(expected) == 11
    assert sorted(actual) == sorted(expected)


def test_readme_lists_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for part in EXPECTED:
        assert f"](results/e2_{part}.csv)" in readme
        assert f"](results/e2_{part}_pairs.csv)" in readme


def test_no_home_paths():
    # 今後 results/ に追加する CSV も含め、作業場所を示すパスを探す。
    local_path = re.compile(r"/(?:Users|home|root|workspace|mnt)/|[A-Za-z]:\\Users\\")
    for path in (ROOT / "README.md", ROOT / "LICENSE", *ROOT.glob("results/*.csv")):
        content = path.read_text(encoding="utf-8")
        assert not local_path.search(content), path.name
