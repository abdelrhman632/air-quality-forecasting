"""Download raw EPA AirData hourly files (PM2.5 and ozone) for the study years.

The national zip files are large, so they are downloaded in parallel and kept
in data/raw/epa/.  Filtering to California happens in the next pipeline step.
"""
from __future__ import annotations

import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "epa"

POLLUTANTS = {"88101": "PM2.5", "44201": "Ozone"}
YEARS = [2022, 2023, 2024, 2025]
BASE_URL = "https://aqs.epa.gov/aqsweb/airdata/hourly_{param}_{year}.zip"
ANNUAL_URL = "https://aqs.epa.gov/aqsweb/airdata/annual_conc_by_monitor_{year}.zip"


def download_one(url: str, dest: Path, retries: int = 3) -> str:
    if dest.exists() and zipfile.is_zipfile(dest) and dest.stat().st_size > 1_000_000:
        return f"skip   {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)"

    tmp = dest.with_suffix(".zip.part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
            if not zipfile.is_zipfile(tmp):
                raise RuntimeError("downloaded file is not a valid zip")
            tmp.replace(dest)
            return (
                f"ok     {dest.name} ({dest.stat().st_size / 1e6:.1f} MB "
                f"in {time.time() - t0:.0f}s)"
            )
        except Exception as exc:  # noqa: BLE001 - retry any network error
            last_err = exc
            time.sleep(5 * attempt)
    raise RuntimeError(f"failed to download {url}: {last_err}")


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for param in POLLUTANTS:
        for year in YEARS:
            jobs.append(
                (BASE_URL.format(param=param, year=year), RAW_DIR / f"hourly_{param}_{year}.zip")
            )
    for year in YEARS:
        # small annual monitor summaries: site names, cities, coordinates
        jobs.append((ANNUAL_URL.format(year=year), RAW_DIR / f"annual_conc_by_monitor_{year}.zip"))
    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download_one, url, dest): dest.name for url, dest in jobs}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                print(fut.result(), flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR  {name}: {exc}", flush=True)
                failures.append(name)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
