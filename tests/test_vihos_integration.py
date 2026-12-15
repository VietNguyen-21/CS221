"""Opt-in tokenizer checks on dev only. See docs/vihos.md for setup."""

import os
import warnings
from collections import Counter

import pytest
from transformers import AutoTokenizer

from src.data.io_utils import load_yaml, read_json, write_json, write_jsonl
from src.evaluation.span import comment_f1, decode, evaluate_spans, positions
from src.vihos import ROOT, TRACE_IDS, load_records, prepare


pytestmark = pytest.mark.skipif(
    os.getenv("VIHOS_INTEGRATION") != "1", reason="requires ViHOS dev and both tokenizer revisions",
)


@pytest.mark.parametrize("encoder", ["visobert", "bamibert"])
def test_dev_tokenizer(encoder):
    manifest = read_json(ROOT / "data/manifests/vihos.json")
    dev = manifest["splits"]["dev"]
    rows = load_records({"dev_file": dev["path"], "split_fingerprints": {"dev": dev["fingerprint"]}}, "dev")
    # Only the pretrained tokenizer name and immutable revision come from the pilot.
    source = load_yaml(ROOT / f"configs/experiments/{encoder}/uit-vsmec-pilot.yaml")
    tokenizer = AutoTokenizer.from_pretrained(source["pretrained"], revision=source["revision"], use_fast=True)
    examples, stats = prepare(tokenizer, rows, 128, "dev", supervision=True)
    actual, empty, projected, traces = [], [], [], []
    counts = Counter(extra=0, missing=0)
    for ex in examples:
        row = ex.row
        key = row["sample_id"]
        actual.append({"sample_id": key, "predicted_char_spans": row["char_spans"]})
        empty.append({"sample_id": key, "predicted_char_spans": []})
        spans = decode(row["text"], ex.groups, ex.labels, counts)
        projected.append({"sample_id": key, "predicted_char_spans": spans})
        truth, guess = set(row["index_spans"]), positions(spans)
        counts["extra"] += len(guess - truth)
        counts["missing"] += len(truth - guess)
        if truth != guess or key in TRACE_IDS:
            traces.append({
                "sample_id": key, "offsets": ex.offsets, "input_ids": ex.inputs["input_ids"],
                "groups": [vars(g) for g in ex.groups], "target_ids": ex.labels,
                "gold": row["char_spans"], "projected": spans, "f1": comment_f1(truth, guess),
            })
    scores = evaluate_spans(rows, projected)
    report = {**stats, **counts, "roundtrip_f1": scores["span_macro_f1"], "revision": source["revision"]}
    directory = ROOT / "outputs/vihos-audit" / encoder
    write_json(directory / "alignment.json", report)
    write_jsonl(directory / "cases.jsonl", traces)
    print(encoder, report)
    assert len(rows) == 1106 and scores["positive_count"] == 537
    assert evaluate_spans(rows, actual)["span_macro_f1"] == 1
    baseline = evaluate_spans(rows, empty)
    assert baseline["span_macro_f1"] == pytest.approx(569 / 1106)
    assert baseline["span_f1_positive"] == 0
    assert TRACE_IDS <= {r["sample_id"] for r in traces}
    assert scores == evaluate_spans(rows, projected[::-1])
    # Reference values use Transformers 4.57.3. Review differences on 4.57.6 by ID.
    reference = {
        "visobert": (2, 114, 11, 6, 5, 130),
        "bamibert": (2, 132, 0, 6, 6, 148),
    }
    current = tuple(report[k] for k in ("truncated_comments", "gold_lost_to_truncation",
                                        "gold_marks_added", "partial_gold_groups", "extra", "missing"))
    if current != reference[encoder]:
        warnings.warn(f"{encoder}: {current} vs {reference[encoder]}. Inspect {directory / 'cases.jsonl'}")
