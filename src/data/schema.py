from collections import Counter
from typing import Any, Mapping, Sequence

SCHEMA_VERSION: str = "1.0.0"
CLASSIFICATION_FIELDS: tuple[str, ...] = ("sample_id", "text", "label")
SPAN_FIELDS: tuple[str, ...] = ("sample_id", "text", "index_spans", "char_spans")


def validate_label_mapping(
    label2id: Mapping[str, int],
    id2label: Mapping[int, str],
) -> None:
    """Verify that label2id and id2label form a contiguous bijection over 0..N-1."""
    if not label2id:
        raise ValueError("label2id cannot be empty")
    expected_ids = set(range(len(label2id)))
    actual_ids = {int(idx) for idx in label2id.values()}
    if actual_ids != expected_ids:
        raise ValueError(f"label2id IDs must be 0..{len(label2id) - 1}, got {actual_ids}")
    normalized_id2label = {int(k): str(v) for k, v in id2label.items()}
    if set(normalized_id2label.keys()) != expected_ids:
        raise ValueError("id2label keys do not match label2id IDs")
    for label_name, label_id in label2id.items():
        if normalized_id2label.get(int(label_id)) != label_name:
            raise ValueError(f"Bijection mismatch for {label_name} <-> {label_id}")


def validate_classification_records(
    records: Sequence[Mapping[str, Any]],
    label2id: Mapping[str, int],
) -> None:
    """Validate classification schema fields, non-empty values, valid labels, and unique sample_ids."""
    expected_keys = set(CLASSIFICATION_FIELDS)
    seen_ids: set[str] = set()
    for idx, record in enumerate(records):
        if set(record.keys()) != expected_keys:
            raise ValueError(f"Record {idx} keys {set(record.keys())} != {expected_keys}")
        sample_id = record["sample_id"]
        text = record["text"]
        label = record["label"]
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"Record {idx} has invalid sample_id: {sample_id!r}")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id detected: {sample_id}")
        seen_ids.add(sample_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Record {idx} ({sample_id}) has empty text")
        if label not in label2id:
            raise ValueError(f"Record {idx} ({sample_id}) has unknown label: {label!r}")


def count_label_distribution(
    records: Sequence[Mapping[str, Any]],
    label2id: Mapping[str, int],
) -> dict[str, int]:
    """Count occurrences per label following the fixed order of label2id."""
    counts = Counter(str(record["label"]) for record in records)
    return {label_name: int(counts.get(label_name, 0)) for label_name in label2id}


def index_spans_to_char_spans(index_spans: Sequence[int]) -> list[list[int]]:
    """Group sorted character indices into half-open [start, end] span intervals."""
    if not index_spans:
        return []
    ordered = sorted({int(idx) for idx in index_spans})
    intervals: list[list[int]] = []
    start = ordered[0]
    prev = ordered[0]
    for idx in ordered[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            intervals.append([start, prev + 1])
            start = idx
            prev = idx
    intervals.append([start, prev + 1])
    return intervals


def validate_span_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Validate span extraction schema fields, unique sample_ids, and offset boundaries."""
    expected_keys = set(SPAN_FIELDS)
    seen_ids: set[str] = set()
    for idx, record in enumerate(records):
        if set(record.keys()) != expected_keys:
            raise ValueError(f"Record {idx} keys {set(record.keys())} != {expected_keys}")
        sample_id = record["sample_id"]
        text = record["text"]
        index_spans = record["index_spans"]
        char_spans = record["char_spans"]
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"Record {idx} has invalid sample_id: {sample_id!r}")
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id detected: {sample_id}")
        seen_ids.add(sample_id)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Record {idx} ({sample_id}) has empty text")
        if not isinstance(index_spans, list):
            raise ValueError(f"Record {idx} ({sample_id}) index_spans must be a list")
        prev_pos = -1
        for pos in index_spans:
            if isinstance(pos, bool) or not isinstance(pos, int):
                raise ValueError(f"Record {idx} ({sample_id}) span index must be int, got {pos!r}")
            if pos < 0 or pos >= len(text):
                raise ValueError(f"Record {idx} ({sample_id}) span index {pos} out of bounds [0, {len(text)})")
            if pos <= prev_pos:
                raise ValueError(f"Record {idx} ({sample_id}) index_spans must be strictly increasing")
            prev_pos = pos
        expected_char_spans = index_spans_to_char_spans(index_spans)
        if char_spans != expected_char_spans:
            raise ValueError(f"Record {idx} ({sample_id}) char_spans {char_spans} != {expected_char_spans}")


def summarize_span_records(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Summarize span counts, non-empty span samples, and character totals for a split."""
    with_spans = 0
    total_segments = 0
    total_chars = 0
    for record in records:
        char_spans = record["char_spans"]
        index_spans = record["index_spans"]
        if index_spans:
            with_spans += 1
        total_segments += len(char_spans)
        total_chars += len(index_spans)
    return {
        "total_samples": len(records),
        "with_spans": with_spans,
        "without_spans": len(records) - with_spans,
        "total_span_segments": total_segments,
        "total_span_chars": total_chars,
    }
