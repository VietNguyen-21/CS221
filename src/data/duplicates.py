from collections import defaultdict
from typing import Any, Callable, Mapping, Sequence

from src.data.hashing import compute_text_hash, serialize_label_value
from src.data.text_normalization import normalize_text_light, normalize_text_strong


def _group_records_by_key(
    records: Sequence[Mapping[str, Any]],
    normalizer: Callable[[str], str],
    label_field: str,
) -> dict[str, list[dict[str, Any]]]:
    """Group records by normalized text key while retaining sample_id and serialized label."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        key = normalizer(str(record["text"]))
        groups[key].append(
            {
                "sample_id": str(record["sample_id"]),
                "label": serialize_label_value(record[label_field]),
            }
        )
    return groups


def find_duplicates_within_split(
    records: Sequence[Mapping[str, Any]],
    normalizer: Callable[[str], str],
    label_field: str = "label",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Find duplicate text groups and label conflicts within a single dataset split."""
    groups = _group_records_by_key(records, normalizer, label_field)
    duplicate_groups = 0
    extra_rows = 0
    conflict_groups = 0
    detail_entries: list[dict[str, Any]] = []
    for norm_key, items in groups.items():
        if len(items) < 2:
            continue
        duplicate_groups += 1
        extra_rows += len(items) - 1
        distinct_labels = sorted({item["label"] for item in items})
        has_conflict = len(distinct_labels) > 1
        if has_conflict:
            conflict_groups += 1
        detail_entries.append(
            {
                "text_hash": compute_text_hash(norm_key),
                "count": len(items),
                "labels": distinct_labels,
                "label_conflict": has_conflict,
                "samples": items,
            }
        )
    detail_entries.sort(key=lambda entry: (-int(entry["label_conflict"]), -int(entry["count"]), entry["text_hash"]))
    conflict_samples = [
        {
            "text_hash": entry["text_hash"],
            "labels": entry["labels"],
            "sample_ids": [item["sample_id"] for item in entry["samples"]],
        }
        for entry in detail_entries
        if entry["label_conflict"]
    ]
    summary = {
        "duplicate_groups": duplicate_groups,
        "extra_rows": extra_rows,
        "label_conflict_groups": conflict_groups,
        "label_conflict_samples_preview": conflict_samples[:20],
    }
    return summary, detail_entries


def find_duplicates_between_splits(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    split_a: str,
    split_b: str,
    normalizer: Callable[[str], str],
    label_field: str = "label",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Find overlapping normalized texts and label conflicts between two dataset splits."""
    groups_a = _group_records_by_key(records_a, normalizer, label_field)
    groups_b = _group_records_by_key(records_b, normalizer, label_field)
    shared_keys = sorted(set(groups_a.keys()) & set(groups_b.keys()))
    rows_in_a = 0
    rows_in_b = 0
    conflict_groups = 0
    detail_entries: list[dict[str, Any]] = []
    for norm_key in shared_keys:
        items_a = groups_a[norm_key]
        items_b = groups_b[norm_key]
        rows_in_a += len(items_a)
        rows_in_b += len(items_b)
        labels_a = sorted({item["label"] for item in items_a})
        labels_b = sorted({item["label"] for item in items_b})
        all_labels = sorted(set(labels_a) | set(labels_b))
        has_conflict = len(all_labels) > 1
        if has_conflict:
            conflict_groups += 1
        detail_entries.append(
            {
                "text_hash": compute_text_hash(norm_key),
                "label_conflict": has_conflict,
                f"{split_a}_labels": labels_a,
                f"{split_b}_labels": labels_b,
                f"{split_a}_samples": items_a,
                f"{split_b}_samples": items_b,
            }
        )
    detail_entries.sort(key=lambda entry: (-int(entry["label_conflict"]), entry["text_hash"]))
    conflict_samples = [
        {
            "text_hash": entry["text_hash"],
            f"{split_a}_labels": entry[f"{split_a}_labels"],
            f"{split_b}_labels": entry[f"{split_b}_labels"],
            f"{split_a}_sample_ids": [item["sample_id"] for item in entry[f"{split_a}_samples"]],
            f"{split_b}_sample_ids": [item["sample_id"] for item in entry[f"{split_b}_samples"]],
        }
        for entry in detail_entries
        if entry["label_conflict"]
    ]
    summary = {
        "shared_unique_texts": len(shared_keys),
        f"rows_in_{split_a}": rows_in_a,
        f"rows_in_{split_b}": rows_in_b,
        "label_conflict_groups": conflict_groups,
        "label_conflict_samples_preview": conflict_samples[:20],
    }
    return summary, detail_entries


def analyze_dataset_duplicates(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    label_field: str = "label",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Analyze exact and near duplicates within and across splits without deleting records."""
    normalizers: dict[str, Callable[[str], str]] = {
        "exact": normalize_text_light,
        "near": normalize_text_strong,
    }
    split_order = [name for name in ("train", "dev", "test") if name in splits]
    split_pairs = [
        (split_order[i], split_order[j])
        for i in range(len(split_order))
        for j in range(i + 1, len(split_order))
    ]
    summary: dict[str, Any] = {}
    details: dict[str, Any] = {}
    for mode_name, normalizer in normalizers.items():
        within_summary: dict[str, Any] = {}
        within_details: dict[str, Any] = {}
        between_summary: dict[str, Any] = {}
        between_details: dict[str, Any] = {}
        for split_name in split_order:
            sp_sum, sp_det = find_duplicates_within_split(
                records=splits[split_name],
                normalizer=normalizer,
                label_field=label_field,
            )
            within_summary[split_name] = sp_sum
            within_details[split_name] = sp_det
        for split_a, split_b in split_pairs:
            pair_key = f"{split_a}_vs_{split_b}"
            pair_sum, pair_det = find_duplicates_between_splits(
                records_a=splits[split_a],
                records_b=splits[split_b],
                split_a=split_a,
                split_b=split_b,
                normalizer=normalizer,
                label_field=label_field,
            )
            between_summary[pair_key] = pair_sum
            between_details[pair_key] = pair_det
        summary[mode_name] = {"within_split": within_summary, "between_splits": between_summary}
        details[mode_name] = {"within_split": within_details, "between_splits": between_details}
    return summary, details
