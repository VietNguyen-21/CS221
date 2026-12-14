from pathlib import Path
from typing import Any

from src.data.build_datasets import DEFAULT_DATASET_ORDER
from src.data.duplicates import analyze_dataset_duplicates
from src.data.hashing import compute_dataset_fingerprint, compute_split_fingerprint
from src.data.io_utils import load_yaml, read_json, read_jsonl
from src.data.schema import (
    CLASSIFICATION_FIELDS,
    SPAN_FIELDS,
    count_label_distribution,
    index_spans_to_char_spans,
    summarize_span_records,
    validate_classification_records,
    validate_label_mapping,
    validate_span_records,
)
from src.data.text_normalization import normalize_text_light

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_DIR: Path = REPO_ROOT / "configs" / "datasets"
MANIFEST_DIR: Path = REPO_ROOT / "data" / "manifests"


def test_all_configs_and_manifests_exist() -> None:
    """Verify all four dataset YAML configs, individual manifests, and master manifest exist."""
    assert (MANIFEST_DIR / "all_datasets.json").is_file()
    for dataset_name in DEFAULT_DATASET_ORDER:
        assert (CONFIG_DIR / f"{dataset_name}.yaml").is_file()
        assert (MANIFEST_DIR / f"{dataset_name}.json").is_file()


def test_ready_classification_datasets_integrity() -> None:
    """Verify schema, label mapping, unique IDs, counts, and fingerprints on ready classification sets."""
    for dataset_name in ("uit-vsmec", "uit-vihsd", "vispamreviews"):
        config = load_yaml(CONFIG_DIR / f"{dataset_name}.yaml")
        manifest = read_json(MANIFEST_DIR / f"{dataset_name}.json")
        assert manifest["status"] == "ready"
        label2id = {str(k): int(v) for k, v in config["label2id"].items()}
        id2label = {int(k): str(v) for k, v in config["id2label"].items()}
        validate_label_mapping(label2id, id2label)
        split_id_sets: dict[str, set[str]] = {}
        recomputed_fps: dict[str, str] = {}
        for split_name in ("train", "dev", "test"):
            split_meta = manifest["splits"][split_name]
            records = read_jsonl(REPO_ROOT / split_meta["path"])
            validate_classification_records(records, label2id)
            for rec in records:
                assert tuple(rec.keys()) == CLASSIFICATION_FIELDS
            assert len(records) == split_meta["num_samples"]
            assert count_label_distribution(records, label2id) == split_meta["label_distribution"]
            fp = compute_split_fingerprint(records, label_field="label")
            assert fp == split_meta["fingerprint"]
            recomputed_fps[split_name] = fp
            split_id_sets[split_name] = {rec["sample_id"] for rec in records}
        assert split_id_sets["train"].isdisjoint(split_id_sets["dev"])
        assert split_id_sets["train"].isdisjoint(split_id_sets["test"])
        assert split_id_sets["dev"].isdisjoint(split_id_sets["test"])
        assert compute_dataset_fingerprint(recomputed_fps) == manifest["dataset_fingerprint"]


def test_vihos_span_integrity() -> None:
    """Verify ViHOS span schema, offset boundaries, summary counts, and fingerprints."""
    manifest = read_json(MANIFEST_DIR / "vihos.json")
    assert manifest["status"] == "ready"
    split_id_sets: dict[str, set[str]] = {}
    recomputed_fps: dict[str, str] = {}
    for split_name in ("train", "dev", "test"):
        split_meta = manifest["splits"][split_name]
        records = read_jsonl(REPO_ROOT / split_meta["path"])
        validate_span_records(records)
        for rec in records:
            assert tuple(rec.keys()) == SPAN_FIELDS
            assert rec["char_spans"] == index_spans_to_char_spans(rec["index_spans"])
        assert len(records) == split_meta["num_samples"]
        assert summarize_span_records(records) == split_meta["span_summary"]
        fp = compute_split_fingerprint(records, label_field="index_spans")
        assert fp == split_meta["fingerprint"]
        recomputed_fps[split_name] = fp
        split_id_sets[split_name] = {rec["sample_id"] for rec in records}
    assert split_id_sets["train"].isdisjoint(split_id_sets["dev"])
    assert split_id_sets["train"].isdisjoint(split_id_sets["test"])
    assert split_id_sets["dev"].isdisjoint(split_id_sets["test"])
    assert compute_dataset_fingerprint(recomputed_fps) == manifest["dataset_fingerprint"]


def test_master_manifest_matches_individual_manifests() -> None:
    """Verify master manifest mirrors individual statuses, counts, and fingerprints accurately."""
    master = read_json(MANIFEST_DIR / "all_datasets.json")
    assert tuple(master["dataset_order"]) == DEFAULT_DATASET_ORDER
    assert master["ready_count"] == 4
    assert master["total_count"] == 4
    ready_fps: dict[str, str] = {}
    for dataset_name in DEFAULT_DATASET_ORDER:
        item = master["datasets"][dataset_name]
        individual = read_json(MANIFEST_DIR / f"{dataset_name}.json")
        assert item["status"] == individual["status"] == "ready"
        assert item["dataset_fingerprint"] == individual["dataset_fingerprint"]
        ready_fps[dataset_name] = str(individual["dataset_fingerprint"])
    assert master["ready_datasets_fingerprint"] == compute_dataset_fingerprint(ready_fps)


def test_duplicate_analyzer_detects_exact_near_and_conflicts() -> None:
    """Verify duplicate analyzer detects exact, near, cross-split, and conflict cases without mutating input."""
    splits: dict[str, list[dict[str, Any]]] = {
        "train": [
            {"sample_id": "d_train_0", "text": normalize_text_light("Rất tốt!"), "label": "POS"},
            {"sample_id": "d_train_1", "text": normalize_text_light("Rất tốt!"), "label": "NEG"},
            {"sample_id": "d_train_2", "text": normalize_text_light("Bình thường"), "label": "NEU"},
        ],
        "dev": [
            {"sample_id": "d_dev_0", "text": normalize_text_light("rất tốt"), "label": "POS"},
        ],
        "test": [
            {"sample_id": "d_test_0", "text": normalize_text_light("Bình thường"), "label": "NEU"},
        ],
    }
    summary, _details = analyze_dataset_duplicates(splits, label_field="label")
    assert summary["exact"]["within_split"]["train"]["duplicate_groups"] == 1
    assert summary["exact"]["within_split"]["train"]["label_conflict_groups"] == 1
    assert summary["exact"]["between_splits"]["train_vs_test"]["shared_unique_texts"] == 1
    assert summary["near"]["between_splits"]["train_vs_dev"]["shared_unique_texts"] == 1
    assert summary["near"]["between_splits"]["train_vs_dev"]["label_conflict_groups"] == 1
    assert len(splits["train"]) == 3
