"""Verify the ten published files without model weights or gold data."""
import argparse
from pathlib import Path

from src.artifacts import FIELDS, check_sources, index, require, sha

OFFICIAL = "36e60ad4bc8e9a75b88d2337b8af9e2c19edb6f97f17cb1decfeeb6353739160"
FILES = {"summary.csv", "dev.csv", "sources.csv", "class_counts.csv", "paired_counts.csv",
         "README.md", "figures/01_pairs.png", "figures/02_hate.png",
         "figures/03_toxicity.png", "figures/04_disagreement.png"}


def verify(root, source_sha=OFFICIAL):
    seen = set()
    for line in (root / "SHA256SUMS.txt").read_text("utf-8-sig").splitlines():
        digest, name = line.split(maxsplit=1)
        require(name in FILES and name not in seen, f"Unexpected or duplicate entry: {name}")
        p = root / name
        require(p.resolve().is_relative_to(root.resolve()) and sha(p) == digest, f"Hash mismatch: {name}")
        seen.add(name)
    require(seen == FILES, "Incomplete published manifest")
    check_sources(root / "sources.csv", source_sha)
    for split, name in [("dev", "dev.csv"), ("test", "summary.csv")]:
        for row in index(root / name, [split]).values():
            metric = "span_macro_f1" if row["dataset"] == "vihos" else "macro_f1"
            require(list(row) == FIELDS and row["primary_metric"] == metric
                    and float(row["primary_score"]) == float(row[metric])
                    and 0 <= float(row[metric]) <= 1, "Wrong score schema")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    verify(parser.parse_args().results)
    print("PASS: 10 files, 12 pairs, 24 sources")
