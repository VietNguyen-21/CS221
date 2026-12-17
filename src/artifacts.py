"""Read-only scoring evidence and immutable pre-test receipts."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from src.data.io_utils import read_json

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("uit-vsmec", "uit-vihsd", "sa-vlsp2016", "vispamreviews", "vihos", "uit-victsd")
MODELS = ("visobert", "bamibert")
PAIRS = [(d, m) for d in DATASETS for m in MODELS]
LOCK = "dev_lock.sha256.json"
BASE = ("resolved_config.json", "selection.json", "metrics_dev.json", "predictions_dev.jsonl")
FIELDS = "dataset model seed split n epoch step primary_metric primary_score primary_unit classification_unit accuracy weighted_f1 macro_f1 span_macro_f1 span_f1_positive positive_count".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index(path, splits):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    mapping = {(i["dataset"], i["model"], i["split"]): i for i in entries}
    expected = {(d, m, s) for d, m in PAIRS for s in splits}
    require(len(entries) == len(expected) and set(mapping) == expected
            and all(i["seed"] == "42" for i in entries), f"Wrong keys or seed: {path}")
    return mapping


def check_selection(run):
    cfg = read_json(run / "resolved_config.json")
    sel = read_json(run / "selection.json")
    ds, model = cfg["dataset"], cfg["model"]
    require((ds, model) in PAIRS and cfg["seed"] == 42 and not cfg.get("pilot"), "Invalid official run")
    metric = "span_macro_f1" if ds == "vihos" else "macro_f1"
    require(cfg["primary_metric"] == sel["criterion"] == metric, "Unexpected criterion")
    history = sel["epochs"]
    require([i["epoch"] for i in history] == list(range(1, 11))
            and all(0 <= i[metric] <= 1 for i in history), "Bad dev history")
    best = max(history, key=lambda item: item[metric])
    require(all(sel["selected_" + k] == best[k] for k in ("epoch", "step", metric)), "Wrong best epoch")
    actual = read_json(run / "metrics_dev.json")[metric]
    require(math.isclose(actual, best[metric], abs_tol=1e-6, rel_tol=0), "Dev mismatch")
    return cfg, best


def receipt(run):
    cfg, best = check_selection(run)
    folder = run / "checkpoint"
    required = {"model.safetensors", "config.json", "tokenizer.json",
                "tokenizer_config.json", "special_tokens_map.json"}
    if cfg["model"] == "visobert":
        required.add("sentencepiece.bpe.model")
    require(not folder.is_symlink() and folder.resolve().parent == run.resolve(), "Linked checkpoint")
    paths = list(folder.iterdir())
    require(required <= {p.name for p in paths}, "Incomplete checkpoint")
    paths.extend(run / name for name in BASE)
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_size for p in paths),
            "Invalid checkpoint or dev file")
    return {"dataset": cfg["dataset"], "model": cfg["model"], "step": best["step"],
            "sha256": {p.relative_to(run).as_posix(): sha(p) for p in paths}}


def seal(run):
    require(not any((run / f).exists() for f in ("metrics.json", "predictions.jsonl",
                                                 "diagnostics.json", "trace.jsonl")),
            "Refusing to create pre-test lock after test")
    record = receipt(run)
    with (run / LOCK).open("x", encoding="utf-8") as stream:
        json.dump(record, stream, sort_keys=True, indent=2)


def verify_lock(run):
    require(read_json(run / LOCK) == receipt(run), f"Lock mismatch: {run}")


def check_sources(path, expected_sha):
    require(re.fullmatch("[0-9a-f]{64}", expected_sha) and sha(path) == expected_sha,
            "Untrusted sources.csv")
    sources = index(path, ("dev", "test"))
    for (ds, model, split), row in sources.items():
        for field in ("prediction", "metrics", "selection", "config", "zip"):
            require(re.fullmatch("[0-9a-f]{64}", row[field + "_sha256"]), f"Bad hash: {field}")
        require(re.fullmatch("[0-9a-f]{64}", row["gold_fingerprint"]), "Bad gold fingerprint")
        other = sources[ds, model, "dev"]
        require(all(row[k] == other[k] for k in ("config_sha256", "selection_sha256", "zip_sha256")),
                "Mixed sources")
    return sources
