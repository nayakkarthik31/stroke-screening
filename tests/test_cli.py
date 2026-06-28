"""Smoke tests for the CLI parser."""

from __future__ import annotations

import pytest

from stroke.cli import build_parser


def test_parser_help_does_not_raise() -> None:
    p = build_parser()
    assert p.prog == "stroke"


@pytest.mark.parametrize(
    "argv",
    [
        ["download", "--years", "2022"],
        ["ingest"],
        ["cohort"],
        ["train", "--tier", "lowcost", "--strategy", "class_weight_balanced"],
        ["evaluate"],
        ["report"],
    ],
)
def test_parser_accepts_valid_commands(argv: list[str]) -> None:
    args = build_parser().parse_args(argv)
    assert args.command == argv[0]


def test_train_rejects_unknown_tier() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--tier", "bogus"])
