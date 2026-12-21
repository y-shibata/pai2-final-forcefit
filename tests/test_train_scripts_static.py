"""環境構築や学習を実行せず、LeRobot の版と Trackio の設定を調べる。"""

import re
import shlex
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).parents[1] / "scripts"


def test_lerobot_versions():
    # 拡張子を問わず、追加依存のない指定や範囲指定、URL 指定も拾う。
    requirement = re.compile(rb"""\blerobot\s*(?:\[|==|>=|~=|<|@)[^\s"']*""")
    found = {}
    for path in SCRIPTS.rglob("*"):
        if not path.is_file() or path == SCRIPTS / "sim_cloud_setup.sh":
            continue
        specs = []
        for line in path.read_bytes().splitlines():
            if not line.lstrip().startswith(b"#"):
                specs.extend(requirement.findall(line))
        for spec in specs:
            assert re.fullmatch(rb"lerobot\s*(?:\[[^\]]+\])?==0\.7\.1", spec), (path, spec)
        found[path.relative_to(SCRIPTS)] = sorted(specs)

    # リストで比べて、指定の削除と重複の両方を検出する。
    assert found[Path("setup_train_env.sh")] == [b"lerobot[training]==0.7.1"]
    assert found[Path("cloud_train.sh")] == [
        b"lerobot[training,smolvla]==0.7.1",
        b"lerobot[training,xvla]==0.7.1",
    ]


def shell_lines(name):
    """行継続をつなぎ、コメントを除いて、引数とシェルの演算子に分ける。"""
    source = (SCRIPTS / name).read_text(encoding="utf-8")
    for line in source.replace("\\\n", "").splitlines():
        lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|<>")
        lexer.whitespace_split = True
        yield list(lexer)


def test_cloud_train_checks_lerobot_version():
    source = "\n".join(" ".join(words) for words in shell_lines("cloud_train.sh"))
    setup = source.index("scripts/setup_train_env.sh")
    lookup = source.index("lerobot_version=$(.venv-lerobot/bin/python -c ")
    package = source.index('version("lerobot")')
    check = source.index("if [ $lerobot_version != 0.7.1 ]")
    stop = source.index("\nexit 2\n")
    gpu = source.index("torch.cuda.is_available()")
    first_train = source.index("scripts/train_")
    assert setup < lookup < package < check < stop < gpu < first_train


@pytest.mark.parametrize("name", [
    "train_act.sh", "train_smolvla.sh", "train_diffusion.sh", "train_xvla.sh", "train_pi05.sh",
])
def test_trackio_disabled_in_train_command(name):
    calls = [words for words in shell_lines(name) if any("lerobot-train" in word for word in words)]
    assert len(calls) == 1
    call = calls[0]
    assert sum(word.count("lerobot-train") for word in call) == 1
    assert call[:3] == ["setsid", "nohup", ".venv-lerobot/bin/lerobot-train"]
    assert "&" in call

    # 2>&1 の >& と背景起動の & は別の演算子。リダイレクト先の後にも引数を置ける。
    args = iter(call[3:call.index("&")])
    flags = []
    for word in args:
        assert word not in {";", "&&", "|", "||", "|&"}
        if word in {">", ">>", "<", ">&", "<&", "<>", ">|", "&>", "&>>", "<<<"}:
            next(args)
        elif word.startswith("--trackio"):
            flags.append(word)
    assert flags == ["--trackio.enable=false"]
