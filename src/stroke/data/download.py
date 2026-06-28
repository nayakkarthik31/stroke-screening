"""Download BRFSS and NHANES public files from CDC.

BRFSS annual XPT zips: https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip
NHANES cycle L (2021-2023):    https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/{NAME}_L.XPT
NHANES pre-pandemic 2017-2020: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/Pre-Pandemic/2017-2020/DataFiles/P_{NAME}.XPT

The downloader is idempotent: a `MANIFEST.json` sidecar records sha256 / size / URL / timestamp
per file, and existing files whose hash matches the manifest are skipped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

log = logging.getLogger(__name__)

BRFSS_URL_TEMPLATE = "https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip"

NHANES_CYCLES: dict[str, dict] = {
    "L": {
        "base_url": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles",
        "suffix": "_L.XPT",
        "files": (
            "DEMO", "BMX", "BPXO", "SMQ", "ALQ", "PAQ", "MCQ",
            "DIQ", "BPQ", "TCHOL", "HDL", "GHB", "BIOPRO", "INQ",
        ),
        "label": "NHANES 2021-2023 (cycle L)",
    },
    "P": {
        "base_url": "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2020",
        "suffix": ".XPT",
        "files": (
            "P_DEMO", "P_BMX", "P_BPXO", "P_SMQ", "P_ALQ", "P_PAQ", "P_MCQ",
            "P_DIQ", "P_BPQ", "P_TCHOL", "P_HDL", "P_GHB", "P_BIOPRO", "P_INQ",
        ),
        "label": "NHANES Pre-Pandemic 2017-Mar 2020",
    },
}

USER_AGENT = "stroke-screening-research/0.1 (academic; +https://example.org)"
TIMEOUT_S = 300
MAX_RETRIES = 3
RETRY_BACKOFF_S = 5


# --- URL builders -------------------------------------------------------------


def brfss_url(year: int) -> str:
    return BRFSS_URL_TEMPLATE.format(year=year)


def nhanes_url(cycle: str, name: str) -> str:
    cfg = NHANES_CYCLES[cycle]
    if name not in cfg["files"]:
        raise ValueError(f"{name!r} is not a recognized file in NHANES cycle {cycle!r}")
    return f"{cfg['base_url']}/{name}{cfg['suffix']}"


# --- Manifest -----------------------------------------------------------------


def _manifest_path(raw_dir: Path) -> Path:
    return raw_dir / "MANIFEST.json"


def _load_manifest(raw_dir: Path) -> dict:
    p = _manifest_path(raw_dir)
    if p.exists():
        return json.loads(p.read_text())
    return {"version": 1, "files": {}}


def _save_manifest(raw_dir: Path, manifest: dict) -> None:
    _manifest_path(raw_dir).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- Download with retry + cache ----------------------------------------------


def _download_file(url: str, dest: Path, manifest: dict, raw_dir: Path) -> bool:
    """Download ``url`` to ``dest``; return True if a fetch happened, False on cache hit."""
    key = str(dest.relative_to(raw_dir))
    existing = manifest["files"].get(key)

    if dest.exists() and existing and existing.get("sha256") == _sha256(dest):
        log.info("cache hit: %s", key)
        return False

    if dest.exists():
        log.warning("hash mismatch or first-time hash record: %s — re-downloading", key)

    dest.parent.mkdir(parents=True, exist_ok=True)

    last_err: Exception | None = None
    server_etag: str | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with requests.get(
                url, stream=True, timeout=TIMEOUT_S,
                headers={"User-Agent": USER_AGENT},
            ) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                server_etag = r.headers.get("etag")
                with dest.open("wb") as f, tqdm(
                    total=total, unit="B", unit_scale=True, desc=key,
                    disable=total == 0,
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        if not chunk:
                            continue
                        f.write(chunk)
                        bar.update(len(chunk))
            break
        except (requests.RequestException, OSError) as e:
            last_err = e
            log.warning("attempt %d/%d failed for %s: %s", attempt, MAX_RETRIES, key, e)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_S * attempt)
    else:
        raise RuntimeError(f"download failed after {MAX_RETRIES} attempts: {url}") from last_err

    # Sanity check: CDC sometimes returns 200 with an HTML "Page Not Found" body
    # for missing files instead of a real 404. Validate XPT magic bytes.
    if dest.suffix.upper() == ".XPT":
        with dest.open("rb") as f:
            head = f.read(80)
        if b"HEADER RECORD" not in head:
            dest.unlink()
            raise RuntimeError(
                f"server returned non-XPT content for {url} "
                "(likely a CDC 'Page Not Found' HTML page); aborting"
            )

    manifest["files"][key] = {
        "sha256": _sha256(dest),
        "size": dest.stat().st_size,
        "url": url,
        "server_etag": server_etag,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    return True


def _unzip_if_needed(zip_path: Path) -> None:
    """Extract a zip in place. Idempotent: existing extracted files are skipped."""
    if zip_path.suffix.lower() != ".zip":
        return
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            target = zip_path.parent / name
            if target.exists():
                continue
            log.info("unzip: %s -> %s", name, zip_path.parent)
            zf.extract(name, zip_path.parent)


# --- Orchestration ------------------------------------------------------------


def download_brfss(years: list[int], raw_dir: Path, manifest: dict) -> int:
    out_dir = raw_dir / "brfss"
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for year in years:
        dest = out_dir / f"LLCP{year}XPT.zip"
        if _download_file(brfss_url(year), dest, manifest, raw_dir):
            fetched += 1
        _unzip_if_needed(dest)
    return fetched


def download_nhanes(
    raw_dir: Path,
    manifest: dict,
    cycles: list[str] | None = None,
) -> int:
    out_dir = raw_dir / "nhanes"
    out_dir.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for cycle in (cycles or list(NHANES_CYCLES.keys())):
        cfg = NHANES_CYCLES[cycle]
        log.info("downloading %s", cfg["label"])
        for name in cfg["files"]:
            dest = out_dir / f"{name}{cfg['suffix']}"
            if _download_file(nhanes_url(cycle, name), dest, manifest, raw_dir):
                fetched += 1
    return fetched


def run(
    years: list[int],
    output_dir: Path,
    nhanes_cycles: list[str] | None = None,
    skip_nhanes: bool = False,
    skip_brfss: bool = False,
) -> dict:
    """Download BRFSS + NHANES files into ``output_dir``; return the updated manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(output_dir)
    brfss_fetched = nhanes_fetched = 0
    try:
        if not skip_brfss:
            brfss_fetched = download_brfss(years, output_dir, manifest)
        if not skip_nhanes:
            nhanes_fetched = download_nhanes(output_dir, manifest, cycles=nhanes_cycles)
    finally:
        _save_manifest(output_dir, manifest)
    log.info(
        "manifest: %d files total (BRFSS fetched this run: %d, NHANES fetched this run: %d)",
        len(manifest["files"]), brfss_fetched, nhanes_fetched,
    )
    return manifest
