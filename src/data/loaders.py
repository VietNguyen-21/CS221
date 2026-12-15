import ast
import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Mapping

import requests

from src.data.schema import (
    index_spans_to_char_spans,
    validate_classification_records,
    validate_span_records,
)
from src.data.text_normalization import normalize_text_light


def resolve_repo_path(repo_root: Path, path_value: str | Path) -> Path:
    """Resolve a path relative to repo_root unless it is already absolute."""
    path_obj = Path(path_value)
    return path_obj if path_obj.is_absolute() else (repo_root / path_obj)


def download_file_if_missing(url: str, destination: Path, timeout_seconds: int = 60) -> Path:
    """Download a remote file to destination only when the local target is missing or empty."""
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=timeout_seconds)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def download_and_extract_zip_members(
    archive_url: str,
    raw_dir: Path,
    archive_members: Mapping[str, str],
    raw_splits: Mapping[str, str],
    archive_filename: str = "dataset_archive.zip",
    download_missing: bool = True,
) -> dict[str, Path] | None:
    """Download a zip archive if needed and extract configured CSV split files."""
    split_paths = {
        split_name: raw_dir / str(raw_splits[split_name])
        for split_name in ("train", "dev", "test")
    }
    if all(p.is_file() and p.stat().st_size > 0 for p in split_paths.values()):
        return split_paths
    archive_path = raw_dir / archive_filename
    if not archive_path.is_file() or archive_path.stat().st_size == 0:
        if not download_missing:
            return None
        download_file_if_missing(archive_url, archive_path)
    with zipfile.ZipFile(archive_path, "r") as zf:
        for split_name, target_path in split_paths.items():
            if target_path.is_file() and target_path.stat().st_size > 0:
                continue
            member_name = str(archive_members[split_name])
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(zf.read(member_name))
    return split_paths


def ensure_raw_split_paths(
    config: Mapping[str, Any],
    repo_root: Path,
    download_missing: bool = True,
) -> dict[str, Path] | None:
    """Ensure configured raw split files exist locally or return None if unavailable."""
    raw_dir = resolve_repo_path(repo_root, config["raw_dir"])
    raw_splits = config["raw_splits"]
    source = config["source"]
    source_type = str(source["type"])
    if source_type == "huggingface_train_test_csv":
        split_urls = source["split_urls"]
        pair_paths = {
            split_name: raw_dir / str(raw_splits[split_name])
            for split_name in ("train", "test")
        }
        for split_name, dest in pair_paths.items():
            if not dest.is_file() or dest.stat().st_size == 0:
                if not download_missing:
                    return None
                download_file_if_missing(str(split_urls[split_name]), dest)
        return pair_paths
    split_paths = {
        split_name: raw_dir / str(raw_splits[split_name])
        for split_name in ("train", "dev", "test")
    }
    if source_type == "local_csv":
        if all(p.is_file() and p.stat().st_size > 0 for p in split_paths.values()):
            return split_paths
        return None
    if source_type == "huggingface_csv":
        split_urls = source["split_urls"]
        for split_name, dest in split_paths.items():
            if not dest.is_file() or dest.stat().st_size == 0:
                if not download_missing:
                    return None
                download_file_if_missing(str(split_urls[split_name]), dest)
        return split_paths
    if source_type == "github_zip_csv":
        return download_and_extract_zip_members(
            archive_url=str(source["archive_url"]),
            raw_dir=raw_dir,
            archive_members=config["archive_members"],
            raw_splits=raw_splits,
            download_missing=download_missing,
        )
    raise ValueError(f"Unsupported source type: {source_type}")


def load_classification_csv_split(
    csv_path: Path,
    dataset_name: str,
    split_name: str,
    text_column: str,
    label_column: str,
    label2id: Mapping[str, int],
    raw_label_map: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load a classification CSV split preserving original row order and recording dropped rows."""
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
                dropped.append(
                    {
                        "sample_id": sample_id,
                        "row_index": row_idx,
                        "raw_label": cleaned_label,
                        "reason": "empty_text_after_normalization",
                    }
                )
                continue
            if not cleaned_label:
                dropped.append(
                    {
                        "sample_id": sample_id,
                        "row_index": row_idx,
                        "raw_label": cleaned_label,
                        "reason": "missing_label",
                    }
                )
                continue
            mapped_label = raw_label_map[cleaned_label] if raw_label_map and cleaned_label in raw_label_map else cleaned_label
            if mapped_label not in label2id:
                raise ValueError(
                    f"Unexpected label {cleaned_label!r} (mapped={mapped_label!r}) at row {row_idx} in {csv_path}"
                )
            records.append(
                {
                    "sample_id": sample_id,
                    "text": normalized_text,
                    "label": mapped_label,
                }
            )
    validate_classification_records(records, label2id)
    return records, dropped


def parse_index_spans(raw_value: Any) -> list[int]:
    """Parse character-level span indices from a serialized list string."""
    if isinstance(raw_value, list):
        parsed = raw_value
    else:
        text_val = "" if raw_value is None else str(raw_value).strip()
        if not text_val:
            return []
        try:
            parsed = json.loads(text_val)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(text_val)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list for index_spans, got {type(parsed).__name__}")
    return sorted({int(idx) for idx in parsed})


def load_vihos_span_split(
    csv_path: Path,
    dataset_name: str,
    split_name: str,
    text_column: str,
    spans_column: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load a ViHOS span split preserving exact raw text so character span offsets stay aligned."""
    records: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {csv_path}")
        if text_column not in reader.fieldnames or spans_column not in reader.fieldnames:
            raise ValueError(
                f"Expected columns ({text_column}, {spans_column}) in {csv_path}, got {reader.fieldnames}"
            )
        for row_idx, row in enumerate(reader):
            sample_id = f"{dataset_name}_{split_name}_{row_idx:06d}"
            raw_text = "" if row.get(text_column) is None else str(row.get(text_column))
            if not raw_text.strip():
                dropped.append(
                    {
                        "sample_id": sample_id,
                        "row_index": row_idx,
                        "reason": "empty_text",
                    }
                )
                continue
            index_spans = parse_index_spans(row.get(spans_column))
            char_spans = index_spans_to_char_spans(index_spans)
            records.append(
                {
                    "sample_id": sample_id,
                    "text": raw_text,
                    "index_spans": index_spans,
                    "char_spans": char_spans,
                }
            )
    validate_span_records(records)
    return records, dropped
