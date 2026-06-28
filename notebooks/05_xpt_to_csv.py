"""Convert every .XPT file under data/raw/ to a CSV next to the source.

Each XPT is converted in a separate subprocess so memory is fully released
between files. Within each subprocess we stream the XPT through in chunks to
keep peak RSS bounded.

Skips files whose CSV already exists. Run once after `make download`.
"""

from __future__ import annotations

import gc
import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("xpt2csv")

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
CHUNKSIZE = 20000


def _csv_path_for(xpt: Path) -> Path:
    stem = xpt.stem.strip()
    return xpt.parent / f"{stem}.csv"


def convert_one(xpt_arg: str) -> None:
    """Subprocess body: convert one XPT to CSV streaming in chunks."""
    import pandas as pd

    xpt = Path(xpt_arg)
    out = _csv_path_for(xpt)
    log.info("read+write %s → %s ...", xpt.name, out.name)
    t0 = time.time()
    first = True
    rows = 0
    reader = pd.read_sas(str(xpt), format="xport", chunksize=CHUNKSIZE)
    with open(out, "w", newline="") as fh:
        for chunk in reader:
            chunk.to_csv(fh, index=False, header=first, mode="a")
            first = False
            rows += len(chunk)
            del chunk
            gc.collect()
    elapsed = time.time() - t0
    size_mb = out.stat().st_size / (1024 * 1024)
    log.info("done  %s  %d rows  %.1f MB  %.1fs", out.name, rows, size_mb, elapsed)


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        convert_one(sys.argv[2])
        return

    xpt_files = [p for p in sorted(RAW_DIR.rglob("*.XPT*"))
                 if p.is_file() and p.name.strip().upper().endswith(".XPT")]
    log.info("found %d XPT files under %s", len(xpt_files), RAW_DIR)
    for p in xpt_files:
        out = _csv_path_for(p)
        if out.exists() and out.stat().st_size > 0:
            log.info("skip (exists): %s", out.name)
            continue
        # Subprocess per file so memory is fully released after each one.
        try:
            subprocess.run(
                [sys.executable, str(Path(__file__)), "--one", str(p)],
                check=True,
            )
        except subprocess.CalledProcessError as e:
            log.error("FAIL %s (exit %d)", p.name, e.returncode)


if __name__ == "__main__":
    main()
