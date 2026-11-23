"""Compare the published rows with the packaged SKAB excerpts."""
import argparse
import csv
from io import StringIO
from pathlib import Path
from urllib.request import urlopen, Request

ROOT = "https://raw.githubusercontent.com/waico/SKAB/master/data/"
def check(data):
    for fp in sorted(data.rglob("*.csv")):
        rel=fp.relative_to(data).as_posix()
        req=Request(ROOT+rel,headers={"User-Agent":"SKAB-reproducibility-check"})
        with urlopen(req,timeout=60) as resp:
            records=csv.reader(StringIO(resp.read().decode("utf-8-sig")),delimiter=";")
            with fp.open(encoding="utf-8-sig",newline="") as local:
                expected=list(csv.reader(local,delimiter=";"))
            got=[next(records) for _ in expected]
            if expected!=got:raise ValueError(f"Source mismatch in {rel}")
            print(f"{rel}: verified {len(got)-1} observations")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path(__file__).parent/"data"/"skab")
    check(p.parse_args().data)

