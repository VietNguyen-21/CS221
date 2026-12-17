import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import sklearn

from src.data.duplicates import analyze_dataset_duplicates
from src.data.hashing import compute_dataset_fingerprint, compute_split_fingerprint
from src.data.io_utils import get_git_commit_hash, load_yaml, read_json, read_jsonl, write_json, write_jsonl
from src.data.loaders import (
    ensure_raw_split_paths,
    load_classification_csv_split,
    load_vihos_span_split,
    resolve_repo_path,
)
from src.data.sa_vlsp2016 import build_sa_dev_ids_payload, split_sa_train_dev
from src.data.schema import (
    SCHEMA_VERSION,
    count_label_distribution,
    summarize_span_records,
    validate_label_mapping,
)

PAPER_DATASET_ORDER: tuple[str, ...] = (
    "uit-vsmec",
    "uit-vihsd",
    "vispamreviews",
    "sa-vlsp2016",
    "vihos",
)
DEFAULT_DATASET_ORDER = (*PAPER_DATASET_ORDER, "uit-victsd")


def generated_config(path: Path, root: Path) -> dict:
    """Keep tracked manifests and the SA split reference immutable."""
    config = load_yaml(path)
    for key in ("manifest_path", "dev_ids_manifest_path"):
        if key in config:
            original = resolve_repo_path(root, config[key])
            if original.resolve().is_relative_to((root / "data/manifests").resolve()):
                config[key] = f"data/processed/_manifests/{original.name}"
    return config


def _to_repo_relative(path: Path, repo_root: Path) -> str:
    """Return POSIX relative path when inside repo_root or string path otherwise."""
    return path.relative_to(repo_root).as_posix() if path.is_relative_to(repo_root) else str(path)


def _build_missing_raw_manifest(
    config: Mapping[str, Any],
    repo_root: Path,
    git_commit: str,
) -> dict[str, Any]:
    """Create a pending manifest when required raw files for a local dataset are missing."""
    raw_dir = resolve_repo_path(repo_root, config["raw_dir"])
    return {
        "dataset": str(config["dataset_name"]),
        "status": "pending_manual_download",
        "manual_download_required": True,
        "schema_version": str(config.get("schema_version", SCHEMA_VERSION)),
        "task_type": str(config["task_type"]),
        "primary_metric": str(config["primary_metric"]),
        "metrics": list(config["metrics"]),
        "source": dict(config["source"]),
        "seed": int(config["seed"]),
        "paper_counts": dict(config.get("paper_counts", {})),
        "raw_dir": _to_repo_relative(raw_dir, repo_root),
        "expected_raw_files": dict(config["raw_splits"]),
        "splits": {},
        "dataset_fingerprint": None,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
    }


def _finalize_ready_dataset(
    config: Mapping[str, Any],
    repo_root: Path,
    splits_records: Mapping[str, list[dict[str, Any]]],
    dropped_by_split: Mapping[str, list[dict[str, Any]]],
    git_commit: str,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write processed JSONL splits, duplicate reports, and full dataset manifest."""
    dataset_name = str(config["dataset_name"])
    task_type = str(config["task_type"])
    processed_dir = resolve_repo_path(repo_root, config["processed_dir"])
    manifest_path = resolve_repo_path(repo_root, config["manifest_path"])
    label_field = "index_spans" if task_type == "span_extraction" else "label"
    if task_type == "span_extraction":
        label2id = {str(k): int(v) for k, v in config["bio_label2id"].items()}
        id2label = {int(k): str(v) for k, v in config["bio_id2label"].items()}
        validate_label_mapping(label2id, id2label)
    else:
        label2id = {str(k): int(v) for k, v in config["label2id"].items()}
        id2label = {int(k): str(v) for k, v in config["id2label"].items()}
        validate_label_mapping(label2id, id2label)
    splits_meta: dict[str, Any] = {}
    split_fingerprints: dict[str, str] = {}
    for split_name in ("train", "dev", "test"):
        records = splits_records[split_name]
        dropped = dropped_by_split.get(split_name, [])
        out_path = processed_dir / f"{split_name}.jsonl"
        if out_path.exists():
            if read_jsonl(out_path) != records:
                raise FileExistsError(f"Processed split differs. Build in a clean copy: {out_path}")
        else:
            write_jsonl(out_path, records)
        fp = compute_split_fingerprint(records, label_field=label_field)
        split_fingerprints[split_name] = fp
        split_entry: dict[str, Any] = {
            "path": _to_repo_relative(out_path, repo_root),
            "num_samples": len(records),
            "dropped_count": len(dropped),
            "dropped_samples": dropped,
            "fingerprint": fp,
        }
        if task_type == "span_extraction":
            split_entry["span_summary"] = summarize_span_records(records)
        else:
            split_entry["label_distribution"] = count_label_distribution(records, label2id)
        splits_meta[split_name] = split_entry
    dup_summary, dup_details = analyze_dataset_duplicates(splits_records, label_field=label_field)
    dup_report_path = processed_dir / "duplicate_report.json"
    write_json(dup_report_path, {"dataset": dataset_name, "summary": dup_summary, "details": dup_details})
    dataset_fp = compute_dataset_fingerprint(split_fingerprints)
    manifest: dict[str, Any] = {
        "dataset": dataset_name,
        "status": "ready",
        "schema_version": str(config.get("schema_version", SCHEMA_VERSION)),
        "task_type": task_type,
        "primary_metric": str(config["primary_metric"]),
        "metrics": list(config["metrics"]),
        "source": dict(config["source"]),
        "seed": int(config["seed"]),
        "label2id": label2id,
        "id2label": {str(k): v for k, v in id2label.items()},
        "paper_counts": dict(config.get("paper_counts", {})),
        "splits": splits_meta,
        "duplicate_summary": dup_summary,
        "duplicate_report_local_path": _to_repo_relative(dup_report_path, repo_root),
        "dataset_fingerprint": dataset_fp,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
    }
    if extra_metadata:
        manifest.update(extra_metadata)
    write_json(manifest_path, manifest)
    return manifest


def process_single_dataset(
    config_path: Path,
    repo_root: Path,
    download_missing: bool = True,
) -> dict[str, Any]:
    """Process one configured dataset into processed JSONL splits and a manifest JSON."""
    config = generated_config(config_path, repo_root)
    dataset_name = str(config["dataset_name"])
    task_type = str(config["task_type"])
    source_type = str(config["source"]["type"])
    git_commit = get_git_commit_hash(repo_root)
    manifest_path = resolve_repo_path(repo_root, config["manifest_path"])
    raw_paths = ensure_raw_split_paths(config, repo_root, download_missing=download_missing)
    if raw_paths is None:
        missing_manifest = _build_missing_raw_manifest(config, repo_root, git_commit)
        write_json(manifest_path, missing_manifest)
        return missing_manifest
    columns = config["columns"]
    if source_type == "huggingface_train_test_csv":
        label2id = {str(k): int(v) for k, v in config["label2id"].items()}
        raw_label_map = {str(k): str(v) for k, v in config["raw_label_map"].items()} if "raw_label_map" in config else None
        raw_train_records, raw_train_dropped = load_classification_csv_split(
            csv_path=raw_paths["train"],
            dataset_name=dataset_name,
            split_name="rawtrain",
            text_column=str(columns["text"]),
            label_column=str(columns["label"]),
            label2id=label2id,
            raw_label_map=raw_label_map,
        )
        dev_cfg = config["dev_split"]
        dev_ratio = float(dev_cfg["dev_ratio"])
        dev_seed = int(dev_cfg["seed"])
        train_records, dev_records = split_sa_train_dev(
            raw_train_records=raw_train_records,
            dev_ratio=dev_ratio,
            seed=dev_seed,
        )
        input_order_desc = str(dev_cfg.get("input_order_description", "train.csv row order 0..N-1"))
        dev_ids_payload = build_sa_dev_ids_payload(
            dev_records=dev_records,
            raw_train_count=len(raw_train_records),
            train_count=len(train_records),
            dev_ratio=dev_ratio,
            seed=dev_seed,
            source_name=str(config["source"]["name"]),
            input_order_description=input_order_desc,
            git_commit=git_commit,
        )
        dev_ids_path = resolve_repo_path(repo_root, config["dev_ids_manifest_path"])
        reference = repo_root / "data/manifests/sa-vlsp2016_dev_ids.json"
        if reference.exists() and read_json(reference)["dev_sample_ids"] != dev_ids_payload["dev_sample_ids"]:
            raise ValueError("SA dev IDs differ from the reference")
        write_json(dev_ids_path, dev_ids_payload)
        test_records, test_dropped = load_classification_csv_split(
            csv_path=raw_paths["test"],
            dataset_name=dataset_name,
            split_name="test",
            text_column=str(columns["text"]),
            label_column=str(columns["label"]),
            label2id=label2id,
            raw_label_map=raw_label_map,
        )
        extra_metadata = {
            "raw_train_total_before_split": len(raw_train_records),
            "dev_ids_manifest_path": _to_repo_relative(dev_ids_path, repo_root),
            "dev_ids_fingerprint": dev_ids_payload["dev_ids_fingerprint"],
            "dev_split_protocol": {
                "method": str(dev_cfg["method"]),
                "sklearn_version": sklearn.__version__,
                "dev_ratio": dev_ratio,
                "seed": dev_seed,
                "input_order_description": input_order_desc,
            },
        }
        return _finalize_ready_dataset(
            config=config,
            repo_root=repo_root,
            splits_records={"train": train_records, "dev": dev_records, "test": test_records},
            dropped_by_split={"train": raw_train_dropped, "dev": [], "test": test_dropped},
            git_commit=git_commit,
            extra_metadata=extra_metadata,
        )
    splits_records: dict[str, list[dict[str, Any]]] = {}
    dropped_by_split: dict[str, list[dict[str, Any]]] = {}
    if task_type == "span_extraction":
        for split_name in ("train", "dev", "test"):
            recs, dropped = load_vihos_span_split(
                csv_path=raw_paths[split_name],
                dataset_name=dataset_name,
                split_name=split_name,
                text_column=str(columns["text"]),
                spans_column=str(columns["spans"]),
            )
            splits_records[split_name] = recs
            dropped_by_split[split_name] = dropped
    else:
        label2id = {str(k): int(v) for k, v in config["label2id"].items()}
        raw_label_map = {str(k): str(v) for k, v in config["raw_label_map"].items()} if "raw_label_map" in config else None
        for split_name in ("train", "dev", "test"):
            recs, dropped = load_classification_csv_split(
                csv_path=raw_paths[split_name],
                dataset_name=dataset_name,
                split_name=split_name,
                text_column=str(columns["text"]),
                label_column=str(columns["label"]),
                label2id=label2id,
                raw_label_map=raw_label_map,
            )
            splits_records[split_name] = recs
            dropped_by_split[split_name] = dropped
    return _finalize_ready_dataset(
        config=config,
        repo_root=repo_root,
        splits_records=splits_records,
        dropped_by_split=dropped_by_split,
        git_commit=git_commit,
    )


def build_all_datasets(
    config_dir: Path,
    repo_root: Path,
    output_manifest_path: Path,
    dataset_names: Sequence[str] | None = None,
    download_missing: bool = True,
) -> dict[str, Any]:
    """Process all configured datasets and write the master all_datasets manifest."""
    targets = list(DEFAULT_DATASET_ORDER if dataset_names is None else dataset_names)
    if not targets or len(set(targets)) != len(targets) or set(targets) - set(DEFAULT_DATASET_ORDER):
        raise ValueError("Expected distinct supported dataset names")
    output_manifest_path = resolve_repo_path(repo_root, output_manifest_path).resolve()
    if output_manifest_path.is_relative_to((repo_root / "data/manifests").resolve()):
        raise ValueError("Reference manifests are read-only")
    if output_manifest_path.exists():
        raise FileExistsError(f"Choose a fresh --output-manifest: {output_manifest_path}")
    for name in targets:
        cfg = generated_config(config_dir / f"{name}.yaml", repo_root)
        if cfg["dataset_name"] != name:
            raise ValueError(f"Dataset name mismatch: {name}")
        if any(output_manifest_path == resolve_repo_path(repo_root, cfg[key]).resolve()
               for key in ("manifest_path", "dev_ids_manifest_path") if key in cfg):
            raise ValueError("Master path conflicts with dataset manifest")
    git_commit = get_git_commit_hash(repo_root)
    datasets_summary: dict[str, Any] = {}
    ready_fingerprints: dict[str, str] = {}
    for dataset_name in targets:
        config_path = config_dir / f"{dataset_name}.yaml"
        manifest = process_single_dataset(
            config_path=config_path,
            repo_root=repo_root,
            download_missing=download_missing,
        )
        config = generated_config(config_path, repo_root)
        reference = repo_root / "data/manifests" / f"{dataset_name}.json"
        if manifest["status"] == "ready" and reference.exists():
            if read_json(reference)["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
                raise ValueError(f"Generated fingerprint differs from reference: {dataset_name}")
        split_counts = {
            split_name: int(split_info["num_samples"])
            for split_name, split_info in manifest.get("splits", {}).items()
        }
        datasets_summary[dataset_name] = {
            "status": manifest["status"],
            "task_type": manifest["task_type"],
            "primary_metric": manifest["primary_metric"],
            "config_path": _to_repo_relative(config_path, repo_root),
            "manifest_path": _to_repo_relative(
                resolve_repo_path(repo_root, config["manifest_path"]),
                repo_root,
            ),
            "split_counts": split_counts,
            "dataset_fingerprint": manifest.get("dataset_fingerprint"),
        }
        if manifest["status"] == "ready" and manifest.get("dataset_fingerprint"):
            ready_fingerprints[dataset_name] = str(manifest["dataset_fingerprint"])
    master_manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_order": targets,
        "ready_count": len(ready_fingerprints),
        "total_count": len(targets),
        "datasets": datasets_summary,
        "ready_datasets_fingerprint": (
            compute_dataset_fingerprint(ready_fingerprints) if ready_fingerprints else None
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
    }
    if output_manifest_path.exists():
        raise FileExistsError(output_manifest_path)
    write_json(output_manifest_path, master_manifest)
    return master_manifest


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for building all configured datasets and manifests."""
    parser = argparse.ArgumentParser(description="Build processed splits, duplicate reports, and manifests.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs/datasets"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output-manifest", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASET_ORDER)
    group.add_argument("--paper-only", action="store_true", help="Build the five original datasets")
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run dataset normalization and manifest generation from command-line arguments."""
    args = parse_args()
    repo_root = args.repo_root.resolve()
    config_dir = resolve_repo_path(repo_root, args.config_dir)
    names = PAPER_DATASET_ORDER if args.paper_only else args.datasets
    tag = "paper" if args.paper_only else ("subset" if args.datasets else "all_six")
    output_manifest = args.output_manifest or Path(f"data/processed/_manifests/{tag}.json")
    master = build_all_datasets(
        config_dir=config_dir,
        repo_root=repo_root,
        output_manifest_path=output_manifest,
        dataset_names=names,
        download_missing=not args.no_download,
    )
    print(
        f"Processed {master['ready_count']}/{master['total_count']} ready datasets | "
        f"ready_datasets_fingerprint={master['ready_datasets_fingerprint']}"
    )
    print(f"Manifest: {resolve_repo_path(repo_root, output_manifest)}")
    for name, info in master["datasets"].items():
        print(f"  {name}: status={info['status']} splits={info['split_counts']} fp={info['dataset_fingerprint']}")


if __name__ == "__main__":
    main()
