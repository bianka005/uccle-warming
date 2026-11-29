"""Download the raw GHCN-Daily record for Uccle (station BE000006447).

Source : NOAA National Centers for Environmental Information (NCEI),
         Global Historical Climatology Network - Daily (GHCN-Daily), v3
         doi:10.7289/V5D21VHZ
Output : data/raw/ghcnd_BE000006447_raw.csv

Note: the raw file is ALSO committed to the repository, so this script is only
needed if you want to re-download a fresh copy. A newer download will contain
more recent days than the snapshot of 29 Nov 2026 used in the analysis, so
numbers would differ slightly.
"""
from pathlib import Path
import requests

URL = (
    "https://www.ncei.noaa.gov/access/services/data/v1"
    "?dataset=daily-summaries&stations=BE000006447"
    "&startDate=1833-01-01&endDate=2026-11-01"
    "&dataTypes=TAVG,TMAX,TMIN&format=csv&units=metric"
)
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "ghcnd_BE000006447_raw.csv"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    OUT.write_bytes(r.content)
    print(f"Saved {len(r.content):,} bytes to {OUT}")


if __name__ == "__main__":
    main()
