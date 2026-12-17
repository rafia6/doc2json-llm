"""The Colab notebook must stay in sync with the CLI."""

import json
import shlex
from pathlib import Path

import pytest

from doc2json.cli import build_parser

NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "train_colab.ipynb"


def notebook_commands() -> list[list[str]]:
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    commands = []
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]).replace("\\\n", " ")
        for line in source.splitlines():
            if line.startswith("!doc2json"):
                commands.append(shlex.split(line)[1:])
    return commands


def test_notebook_is_valid_json_with_gpu_runtime():
    notebook = json.loads(NOTEBOOK.read_text())
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"


def test_notebook_runs_every_step():
    names = [
        cmd[0] if cmd and cmd[0] != "data" else " ".join(cmd[:2]) for cmd in notebook_commands()
    ]
    for step in ["data build", "predict", "evaluate", "train"]:
        assert step in names


@pytest.mark.parametrize("args", [c for c in notebook_commands() if c != ["--help"]])
def test_notebook_commands_match_cli(args):
    parsed = build_parser().parse_args(args)
    assert callable(parsed.func)
