import argparse
import csv
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests

from src.data.hashing import compute_dataset_fingerprint, compute_split_fingerprint
from src.data.io_utils import get_git_commit_hash, load_yaml, write_json, write_jsonl
from src.data.schema import (
    SCHEMA_VERSION,
    count_label_distribution,
    validate_classification_records,
    validate_label_mapping,
)
from src.data.text_normalization import normalize_text_light


def download_file(url: str, destination: Path, timeout_seconds: int = 30) -> Path:
    """Download a file from URL to destination if it does not already exist."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=timeout_seconds)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def load_vsmec_csv_split(
    csv_path: Path,
    dataset_name: str,
    split_name: str,
    text_column: str,
    label_column: str,
    label2id: Mapping[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load a UIT-VSMEC CSV split preserving original row order and recording dropped rows."""
    records: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {csv_path}")
        if text_column not in reader.fieldnames or label_column not in reader.fieldnames:
            raise ValueError(
                f"Expected columns ({text_column}, {label_column}) in {csv_path}, got {reader.fieldnames}"
            )
        for row_idx, row in enumerate(reader):
            sample_id = f"{dataset_name}_{split_name}_{row_idx:06d}"
            raw_text = row.get(text_column)
            raw_label = row.get(label_column)
            normalized_text = normalize_text_light("" if raw_text is None else str(raw_text))
            cleaned_label = "" if raw_label is None else str(raw_label).strip()
            if not normalized_text:
                dropped.append({"sample_id": sample_id, "row_index": row_idx, "reason": "empty_text_after_normalization"})
                continue
            if cleaned_label not in label2id:
                raise ValueError(
                    f"Unexpected label {cleaned_label!r} at row {row_idx} of {csv_path}; expected {list(label2id.keys())}"
                )
            records.append(
                {
                    "sample_id": sample_id,
                    "text": normalized_text,
                    "label": cleaned_label,
                }
            )
    validate_classification_records(records, label2id)
    return records, dropped


def sample_stratified_slice(
    records: Sequence[Mapping[str, Any]],
    samples_per_class: int,
    label2id: Mapping[str, int],
    seed: int,
) -> list[dict[str, Any]]:
    """Sample a stratified subset per label using seed while preserving original row order."""
    rng = random.Random(seed)
    index_by_label: dict[str, list[int]] = {label_name: [] for label_name in label2id}
    for idx, record in enumerate(records):
        index_by_label[str(record["label"])].append(idx)
    selected_indices: list[int] = []
    for label_name in label2id:
        class_indices = index_by_label[label_name]
        if len(class_indices) < samples_per_class:
            raise ValueError(
                f"Class {label_name!r} has only {len(class_indices)} samples, cannot sample {samples_per_class}"
            )
        chosen = rng.sample(class_indices, samples_per_class)
        selected_indices.extend(chosen)
    selected_indices.sort()
    return [dict(records[idx]) for idx in selected_indices]


def create_example_predictions(
    dev_records: Sequence[Mapping[str, Any]],
    id2label: Mapping[int, str],
    seed: int,
) -> list[dict[str, Any]]:
    """Create deterministic example predictions matching dev sample_id order for evaluator smoke checks."""
    rng = random.Random(seed)
    label_names = [id2label[idx] for idx in sorted(id2label)]
    predictions: list[dict[str, Any]] = []
    for record in dev_records:
        true_label = str(record["label"])
        if rng.random() < 0.7:
            predicted_label = true_label
        else:
            predicted_label = rng.choice(label_names)
        predictions.append(
            {
                "sample_id": str(record["sample_id"]),
                "predicted_label": predicted_label,
            }
        )
    return predictions


def _resolve_repo_path(repo_root: Path, path_value: str | Path) -> Path:
    """Resolve a path relative to repo_root when not already absolute."""
    path_obj = Path(path_value)
    return path_obj if path_obj.is_absolute() else (repo_root / path_obj)


def build_vsmec_pilot(
    config_path: Path,
    repo_root: Path,
    output_dir_override: Path | None = None,
    manifest_path_override: Path | None = None,
    seed_override: int | None = None,
    download_missing: bool = True,
) -> dict[str, Any]:
    """Build UIT-VSMEC stratified train/dev pilot slices, sample predictions, and pilot manifest."""
    config = load_yaml(config_path)
    dataset_name = str(config["dataset_name"])
    label2id = {str(k): int(v) for k, v in config["label2id"].items()}
    id2label = {int(k): str(v) for k, v in config["id2label"].items()}
    validate_label_mapping(label2id, id2label)
    pilot_cfg = config["pilot"]
    seed = int(seed_override if seed_override is not None else pilot_cfg.get("seed", config["seed"]))
    raw_dir = _resolve_repo_path(repo_root, config["raw_dir"])
    output_dir = output_dir_override if output_dir_override is not None else _resolve_repo_path(repo_root, pilot_cfg["output_dir"])
    manifest_path = manifest_path_override if manifest_path_override is not None else _resolve_repo_path(repo_root, pilot_cfg["manifest_path"])
    raw_splits = config["raw_splits"]
    split_urls = config["source"]["split_urls"]
    columns = config["columns"]
    per_class_targets = {
        "train": int(pilot_cfg["train_samples_per_class"]),
        "dev": int(pilot_cfg["dev_samples_per_class"]),
    }
    pilot_splits_meta: dict[str, Any] = {}
    split_fingerprints: dict[str, str] = {}
    full_split_counts: dict[str, int] = {}
    full_dropped_counts: dict[str, int] = {}
    pilot_dev_records: list[dict[str, Any]] = []
    for split_name in ("train", "dev"):
        raw_path = raw_dir / str(raw_splits[split_name])
        if download_missing and not raw_path.exists():
            download_file(str(split_urls[split_name]), raw_path)
        full_records, dropped = load_vsmec_csv_split(
            csv_path=raw_path,
            dataset_name=dataset_name,
            split_name=split_name,
            text_column=str(columns["text"]),
            label_column=str(columns["label"]),
            label2id=label2id,
        )
        full_split_counts[split_name] = len(full_records)
        full_dropped_counts[split_name] = len(dropped)
        pilot_records = sample_stratified_slice(
            records=full_records,
            samples_per_class=per_class_targets[split_name],
            label2id=label2id,
            seed=seed,
        )
        validate_classification_records(pilot_records, label2id)
        out_jsonl = output_dir / f"{split_name}.jsonl"
        write_jsonl(out_jsonl, pilot_records)
        split_fp = compute_split_fingerprint(pilot_records)
        split_fingerprints[split_name] = split_fp
        pilot_splits_meta[split_name] = {
            "path": out_jsonl.relative_to(repo_root).as_posix() if out_jsonl.is_relative_to(repo_root) else str(out_jsonl),
            "num_samples": len(pilot_records),
            "label_distribution": count_label_distribution(pilot_records, label2id),
            "fingerprint": split_fp,
        }
        if split_name == "dev":
            pilot_dev_records = pilot_records
    predictions = create_example_predictions(pilot_dev_records, id2label, seed=seed)
    predictions_path = output_dir / Path(pilot_cfg["predictions_example_path"]).name
    write_jsonl(predictions_path, predictions)
    dataset_fp = compute_dataset_fingerprint(split_fingerprints)
    manifest: dict[str, Any] = {
        "dataset": dataset_name,
        "manifest_type": "pilot_slice",
        "schema_version": str(config.get("schema_version", SCHEMA_VERSION)),
        "task_type": str(config["task_type"]),
        "primary_metric": str(config["primary_metric"]),
        "metrics": list(config["metrics"]),
        "source": {
            "name": str(config["source"]["name"]),
            "url": str(config["source"]["url"]),
            "license": str(config["source"]["license"]),
        },
        "seed": seed,
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "full_split_counts": full_split_counts,
        "full_dropped_counts": full_dropped_counts,
        "pilot_samples_per_class": per_class_targets,
        "splits": pilot_splits_meta,
        "example_predictions_path": (
            predictions_path.relative_to(repo_root).as_posix()
            if predictions_path.is_relative_to(repo_root)
            else str(predictions_path)
        ),
        "dataset_fingerprint": dataset_fp,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit_hash(repo_root),
    }
    write_json(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building the UIT-VSMEC pilot dataset slice."""
    parser = argparse.ArgumentParser(description="Build stratified UIT-VSMEC pilot slice and manifest.")
    parser.add_argument("--config", type=Path, default=Path("configs/datasets/uit-vsmec.yaml"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--manifest-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run UIT-VSMEC pilot generation from command-line arguments."""
    args = parse_args()
    repo_root = args.repo_root.resolve()
    config_path = args.config if args.config.is_absolute() else (repo_root / args.config)
    manifest = build_vsmec_pilot(
        config_path=config_path,
        repo_root=repo_root,
        output_dir_override=args.output_dir,
        manifest_path_override=args.manifest_path,
        seed_override=args.seed,
        download_missing=not args.no_download,
    )
    print(f"Pilot built for {manifest['dataset']} | dataset_fingerprint={manifest['dataset_fingerprint']}")
    for split_name, info in manifest["splits"].items():
        print(f"  {split_name}: n={info['num_samples']} fingerprint={info['fingerprint']}")


if __name__ == "__main__":
    main()
