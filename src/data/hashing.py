import hashlib
import json
from typing import Any, Mapping, Sequence


def compute_text_hash(normalized_text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 normalized text."""
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()


def serialize_label_value(label: Any) -> str:
    """Convert a label value or span structure into a deterministic string representation."""
    if isinstance(label, str):
        return label
    return json.dumps(label, ensure_ascii=False, sort_keys=True)


def compute_split_fingerprint(
    records: Sequence[Mapping[str, Any]],
    label_field: str = "label",
) -> str:
    """Compute SHA-256 fingerprint across ordered sample_id, label, and text_hash tuples."""
    lines: list[str] = []
    for record in records:
        sample_id = str(record["sample_id"])
        serialized_label = serialize_label_value(record[label_field])
        text_hash = compute_text_hash(str(record["text"]))
        lines.append(f"{sample_id}\t{serialized_label}\t{text_hash}")
    payload = "\n".join(lines).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_dataset_fingerprint(split_fingerprints: Mapping[str, str]) -> str:
    """Compute SHA-256 dataset fingerprint from sorted split name and fingerprint pairs."""
    lines = [
        f"{split_name}\t{split_fingerprints[split_name]}"
        for split_name in sorted(split_fingerprints)
    ]
    payload = "\n".join(lines).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
