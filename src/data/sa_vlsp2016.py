import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import sklearn
from sklearn.model_selection import train_test_split


def split_sa_train_dev(
    raw_train_records: Sequence[Mapping[str, Any]],
    dev_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Perform stratified train/dev split on raw_train_records only and preserve original order."""
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError(f"dev_ratio must be in (0, 1), got {dev_ratio}")
    indices = list(range(len(raw_train_records)))
    labels = [str(record["label"]) for record in raw_train_records]
    train_idx, dev_idx = train_test_split(
        indices,
        test_size=dev_ratio,
        random_state=seed,
        stratify=labels,
    )
    train_idx_sorted = sorted(int(i) for i in train_idx)
    dev_idx_sorted = sorted(int(i) for i in dev_idx)
    train_records = [dict(raw_train_records[i]) for i in train_idx_sorted]
    dev_records = [dict(raw_train_records[i]) for i in dev_idx_sorted]
    return train_records, dev_records


def build_sa_dev_ids_payload(
    dev_records: Sequence[Mapping[str, Any]],
    raw_train_count: int,
    train_count: int,
    dev_ratio: float,
    seed: int,
    source_name: str,
    input_order_description: str,
    git_commit: str,
) -> dict[str, Any]:
    """Create locked dev sample_id list and metadata payload for SA-VLSP2016."""
    dev_ids = [str(record["sample_id"]) for record in dev_records]
    ids_hash = hashlib.sha256("\n".join(dev_ids).encode("utf-8")).hexdigest()
    return {
        "dataset": "sa-vlsp2016",
        "source": source_name,
        "method": "sklearn.model_selection.train_test_split(stratify=labels)",
        "sklearn_version": sklearn.__version__,
        "dev_ratio": dev_ratio,
        "seed": seed,
        "input_order_description": input_order_description,
        "num_raw_train_samples": raw_train_count,
        "num_train_samples": train_count,
        "num_dev_samples": len(dev_ids),
        "dev_ids_fingerprint": ids_hash,
        "dev_sample_ids": dev_ids,
        "git_commit": git_commit,
    }
