"""Separate advertised pay from regression features. Only net monthly offers are usable."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re


def net_offer(text):
    text = " ".join(text.lower().split()).replace("ё", "е")
    # Avito's default period for unlabeled standard offers is assumed monthly.
    match = re.fullmatch(
        r"(?:(от|до) )?(\d{1,3}(?: \d{3})+|\d+)(?:\s*₽?\s*[-–—]\s*(\d{1,3}(?: \d{3})+|\d+))?"
        r"\s*₽\s*((?:в|за) месяц )?на руки", text)
    if not match:
        return None
    bound, low, high, period = match.groups()
    amounts = [int(x.replace(" ", "")) for x in (low, high) if x]
    if min(amounts) <= 0 or amounts != sorted(amounts) or (bound and high):
        return None
    return dict(amounts=amounts, bound=bound, assumed_month=not period)


@lru_cache(maxsize=1)
def offers():
    with gzip.open(Path(__file__).with_name("offers.json.gz"), "rt", encoding="utf8") as f:
        return json.load(f)


if __name__ == "__main__":
    import csv
    import hashlib
    import sys
    source = Path(sys.argv[1])
    if hashlib.sha256(source.read_bytes()).hexdigest() != "a56e81b2b7f524da57ca93ce4c6fe984dae950d67ec98b9f37429e5fde76983e":
        raise ValueError("Unexpected snapshot")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        index = {r["id"]: item for r in csv.DictReader(stream)
                 if (item := net_offer(r["salary_raw"]))}
    print(len(index))
    Path(__file__).with_name("offers.json.gz").write_bytes(
        gzip.compress(json.dumps(index, ensure_ascii=False).encode(), mtime=0))
