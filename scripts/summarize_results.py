"""Rebuild S11R tables from verified archived runs, or summarize new sealed runs."""
import argparse
import csv
from pathlib import Path

from scripts.verify_results import OFFICIAL
from src.artifacts import FIELDS, PAIRS, check_selection, check_sources, require, sha, verify_lock
from src.data.io_utils import read_json, read_jsonl


def collect(root, sources=None):
    tables = {"dev": [], "test": []}
    for ds, model in PAIRS:
        run = root / ds / model / "seed_42"
        cfg, best = check_selection(run)
        require((cfg["dataset"], cfg["model"]) == (ds, model), "Misplaced run")
        span = ds == "vihos"
        criterion = cfg["primary_metric"]
        require(cfg["optimizer"] == ("adamw_fused" if span else "adamw_torch_fused"), "Wrong optimizer")
        if sources is None:
            verify_lock(run)
        for split, suffix in [("dev", "_dev"), ("test", "")]:
            metrics = run / f"metrics{suffix}.json"
            pred = run / f"predictions{suffix}.jsonl"
            if sources is not None:
                row = sources[ds, model, split]
                for field, p in [("config", run / "resolved_config.json"), ("selection", run / "selection.json"),
                                 ("metrics", metrics), ("prediction", pred)]:
                    require(sha(p) == row[field + "_sha256"], f"Wrong source: {p}")
            records = read_jsonl(pred)
            n = len(records)
            require(n and len({r["sample_id"] for r in records}) == n, "Duplicate or empty predictions")
            scores = read_json(metrics)
            support = scores["sample_count"] if span else sum(i["support"] for i in scores["per_class"])
            require(n == support, "Wrong support")
            values = {k: scores[k] for k in ("accuracy", "weighted_f1", "macro_f1")}
            if span:
                values.update({k: scores[k] for k in ("span_macro_f1", "span_f1_positive", "positive_count")})
            require(all(0 <= v <= (n if k == "positive_count" else 1) for k, v in values.items()),
                    "Out-of-range score")
            tables[split].append(dict(dataset=ds, model=model, seed=42, split=split, n=n,
                                      epoch=best["epoch"], step=best["step"], primary_metric=criterion,
                                      primary_score=scores[criterion], primary_unit="comment",
                                      classification_unit="BIO_character" if span else "comment", **values))
    return tables


def summarize(root, out, sources=None):
    if out.exists():
        raise FileExistsError(out)
    tables = collect(root, sources)
    out.mkdir(parents=True)
    for split, filename in [("test", "summary.csv"), ("dev", "dev.csv")]:
        with (out / filename).open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(tables[split])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="outputs directory")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sources", type=Path, help="S11R sources.csv")
    mode.add_argument("--new-runs", action="store_true", help="Require new dev locks")
    args = parser.parse_args()
    summarize(args.runs, args.out, check_sources(args.sources, OFFICIAL) if args.sources else None)
    print("Wrote 12 dev and 12 test rows")
