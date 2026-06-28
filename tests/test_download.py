"""Unit tests for stroke.data.download."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stroke.data import download


def test_brfss_url_pattern() -> None:
    assert download.brfss_url(2023) == (
        "https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip"
    )
    assert download.brfss_url(2021).endswith("/LLCP2021XPT.zip")


@pytest.mark.parametrize(
    "cycle,name,expected_substring",
    [
        ("L", "DEMO", "/2021/DataFiles/DEMO_L.XPT"),
        ("L", "MCQ", "/2021/DataFiles/MCQ_L.XPT"),
        ("P", "P_DEMO", "/Nhanes/2017-2020/P_DEMO.XPT"),
        ("P", "P_MCQ", "/Nhanes/2017-2020/P_MCQ.XPT"),
    ],
)
def test_nhanes_url_pattern(cycle: str, name: str, expected_substring: str) -> None:
    url = download.nhanes_url(cycle, name)
    assert url.startswith("https://wwwn.cdc.gov/")
    assert url.endswith(expected_substring)


def test_nhanes_url_rejects_unknown_file() -> None:
    with pytest.raises(ValueError):
        download.nhanes_url("L", "NOPE")


def test_nhanes_cycles_cover_required_components() -> None:
    required_l = {"DEMO", "BMX", "MCQ", "BPQ", "TCHOL", "HDL", "GHB", "BIOPRO"}
    assert required_l.issubset(set(download.NHANES_CYCLES["L"]["files"]))


def test_load_manifest_returns_empty_when_absent(tmp_path: Path) -> None:
    m = download._load_manifest(tmp_path)
    assert m == {"version": 1, "files": {}}


def test_save_then_load_manifest_round_trips(tmp_path: Path) -> None:
    m = {"version": 1, "files": {"brfss/x.zip": {"sha256": "abc", "size": 1, "url": "u"}}}
    download._save_manifest(tmp_path, m)
    assert json.loads((tmp_path / "MANIFEST.json").read_text()) == m
    assert download._load_manifest(tmp_path) == m


def test_sha256_is_deterministic(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"hello world")
    expected = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    assert download._sha256(p) == expected
