from collections import Counter
from typing import Any, Mapping, Sequence

SCHEMA_VERSION: str = "1.0.0"
CLASSIFICATION_FIELDS: tuple[str, ...] = ("sample_id", "text", "label")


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
