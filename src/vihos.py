"""Shared ViHOS input preparation, grouped logits and checkpoint evaluation."""

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from src.data.hashing import compute_split_fingerprint
from src.data.io_utils import read_json, read_jsonl, write_json, write_jsonl
from src.evaluation.span import (
    BIO, Group, align, content_offsets, coverage, decode, evaluate_spans,
    group_targets, positions, validate_gold,
)


ROOT = Path(__file__).resolve().parents[1]
LABELS = {name: i for i, name in enumerate(BIO)}
TRACE_IDS = {f"vihos_dev_{n:06d}" for n in (34, 35, 275, 430, 436, 473, 516, 875, 1000, 1103)}


def load_records(config, split):
    file = config.get(f"{split}_file")
    if not file:
        raise ValueError(f"No {split} split configured")
    records = read_jsonl(ROOT / file)
    validate_gold(records, split)
    actual = compute_split_fingerprint(records, label_field="index_spans")
    expected = config["split_fingerprints"][split]
    if actual != expected:
        raise ValueError(f"{split}: expected fingerprint {expected}, got {actual}")
    return records


@dataclass
class Example:
    row: dict
    inputs: dict
    groups: list[Group]
    offsets: list
    labels: list[int] | None


def _parts(text, encoding):
    if len(encoding["input_ids"]) != len(encoding["offset_mapping"]):
        raise ValueError("Token and offset counts differ")
    return content_offsets(text, encoding["offset_mapping"], encoding["special_tokens_mask"],
                           encoding["attention_mask"])


def encode_example(tokenizer, row, max_length, supervision, stats):
    text = row["text"]
    kwargs = dict(return_offsets_mapping=True, return_attention_mask=True,
                  return_special_tokens_mask=True)
    full = tokenizer(text, truncation=False, **kwargs)
    cut = len(full["input_ids"]) > max_length
    enc = tokenizer(text, truncation=True, max_length=max_length, **kwargs) if cut else full
    parts = _parts(text, enc)
    raw = coverage(parts)
    before_cut = coverage(_parts(text, full)) if cut else raw
    groups = align(text, parts, before_cut, stats)
    covered = positions((g.start, g.end) for g in groups)

    # These gold-dependent diagnostics and targets never enter the decoder.
    gold = {i for i in row["index_spans"] if not text[i].isspace()}
    multiplicities = Counter(i for a, b, _ in parts for i in range(a, b) if not text[i].isspace())
    overlap = {i for i, count in multiplicities.items() if count > 1}
    stats["overlap_comments"] += int(bool(overlap))
    stats["overlap_gold_comments"] += int(bool(overlap & gold))
    stats["whitespace_comments"] += int(any(text[a:b].isspace() for a, b in enc["offset_mapping"]))
    stats["truncated_comments"] += int(cut)
    stats["gold_lost_to_truncation"] += len((gold & before_cut) - raw)
    stats["gold_uncovered_before_cut"] += len(gold - before_cut)
    stats["gold_marks_added"] += len((covered - raw) & gold)
    stats["other_marks_added"] += len(covered - raw - gold)
    stats["gold_missing_after_alignment"] += len(gold - covered)
    stats["gold_uncovered_excluding_truncation"] += len(gold - before_cut - covered)
    stats["empty_comments"] += int(not groups)
    stats["groups"] += len(groups)
    targets = group_targets(text, groups, row["char_spans"], stats)
    inputs = {k: enc[k] for k in ("input_ids", "attention_mask")}
    return Example(row, inputs, groups, enc["offset_mapping"], targets if supervision else None)


def prepare(tokenizer, records, max_length, split, supervision=False):
    if not tokenizer.is_fast:
        raise ValueError("ViHOS needs a fast tokenizer with character offsets")
    tokenizer.truncation_side = tokenizer.padding_side = "right"
    stats = Counter(samples=len(records), gold_ties=0, multi_gold_groups=0, partial_overlap_groups=0)
    examples = []
    for row in records:
        try:
            examples.append(encode_example(tokenizer, row, max_length, supervision, stats))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{split} {row['sample_id']}: {exc}") from exc
    return examples, stats


def pool_logits(logits, groups_by_row):
    """One differentiable float32 mean per group, in row-major order."""
    if logits.ndim != 3 or logits.size(0) != len(groups_by_row) or logits.size(2) != len(BIO):
        raise ValueError(f"Unexpected logit shape: {tuple(logits.shape)}")
    width = logits.size(1)
    indices, owners, counts = [], [], []
    for row, groups in enumerate(groups_by_row):
        for group in groups:
            if not group.members or min(group.members) < 0 or max(group.members) >= width:
                raise ValueError(f"Bad token indices in row {row}: {group.members}")
            indices.extend(row * width + j for j in group.members)
            owners.extend([len(counts)] * len(group.members))
            counts.append(len(group.members))
    flat = logits.reshape(-1, len(BIO)).float()
    if not counts:
        return flat[:0]
    selected = flat.index_select(0, torch.tensor(indices, device=flat.device))
    sums = flat.new_zeros((len(counts), len(BIO)))
    sums.index_add_(0, torch.tensor(owners, device=flat.device), selected)
    return sums / flat.new_tensor(counts).unsqueeze(1)


def forward_groups(model, tokenizer, batch, device, fp16):
    inputs = tokenizer.pad([ex.inputs for ex in batch], padding=True, return_tensors="pt")
    inputs = inputs.to(device)
    with torch.autocast(device_type=device.type, enabled=fp16, dtype=torch.float16):
        logits = model(**inputs).logits
    if logits.shape[:2] != inputs["input_ids"].shape:
        raise ValueError("Token/logit dimensions differ")
    return pool_logits(logits, [ex.groups for ex in batch])


@torch.no_grad()
def predict(model, tokenizer, examples, config, device, split):
    model.eval()
    predictions, traces = [], []
    stats = Counter(joined_spaces=0, bio_repairs=0)
    size = config["micro_batch_size"]
    for start in range(0, len(examples), size):
        batch = examples[start:start + size]
        logits = forward_groups(model, tokenizer, batch, device, config["fp16"])
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"{split}: non-finite logits at row {start}")
        tags = logits.argmax(dim=-1).tolist()
        cursor = 0
        for ex in batch:
            key = ex.row["sample_id"]
            labels = tags[cursor:cursor + len(ex.groups)]
            cursor += len(ex.groups)
            spans = decode(ex.row["text"], ex.groups, labels, stats)
            prediction = {"sample_id": key, "predicted_char_spans": spans}
            predictions.append(prediction)
            if key in TRACE_IDS:
                traces.append({
                    **prediction, "offsets": ex.offsets, "input_ids": ex.inputs["input_ids"],
                    "groups": [vars(g) for g in ex.groups],
                    "predicted_bio": [BIO[i] for i in labels],
                })
    scores = evaluate_spans([ex.row for ex in examples], predictions, split)
    return scores, predictions, stats, traces


def evaluate_run(run_dir, config, split, predictions_file=None):
    records = load_records(config, split)
    if predictions_file is not None:
        return evaluate_spans(records, read_jsonl(predictions_file), split)

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config["fp16"] and device.type != "cuda":
        raise RuntimeError("CUDA required for fp16. Use --predictions for CPU rescoring.")
    checkpoint = run_dir / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint, local_files_only=True)
    if model.config.label2id != LABELS or config["label2id"] != LABELS:
        raise ValueError("Wrong BIO mapping")
    examples, alignment = prepare(tokenizer, records, config["max_length"], split)
    scores, predictions, decoding, traces = predict(model.to(device), tokenizer, examples, config, device, split)
    if split == "dev":
        expected = read_json(run_dir / "selection.json")["selected_span_macro_f1"]
        if not math.isclose(scores["span_macro_f1"], expected, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"Reloaded dev F1 {scores['span_macro_f1']} differs from {expected}")
    suffix = "_dev" if split == "dev" else ""
    write_jsonl(run_dir / f"predictions{suffix}.jsonl", predictions)
    write_json(run_dir / f"metrics{suffix}.json", scores)
    write_json(run_dir / f"diagnostics{suffix}.json", {**alignment, **decoding})
    if traces:
        write_jsonl(run_dir / f"trace{suffix}.jsonl", traces)
    return scores
