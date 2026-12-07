import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://aqs.epa.gov/aqsweb/airdata"
PARAMETER = "88101"
YEARS = range(2018, 2026)
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def download_year(year: int) -> Path:
    name = f"daily_{PARAMETER}_{year}.zip"
    target = RAW_DIR / name
    if target.exists():
        print(f"skip {name}")
        return target
    partial = target.with_suffix(".zip.part")
    urllib.request.urlretrieve(f"{BASE_URL}/{name}", partial)
    partial.rename(target)
    print(f"got  {name} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    years = [int(y) for y in sys.argv[1:]] or YEARS
    for year in years:
        download_year(year)


if __name__ == "__main__":
    main()
