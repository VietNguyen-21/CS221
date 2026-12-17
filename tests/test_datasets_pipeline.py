import hashlib
import shutil
from pathlib import Path
from typing import Any

import yaml

from src.data.build_datasets import DEFAULT_DATASET_ORDER, PAPER_DATASET_ORDER, process_single_dataset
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
    """Verify all six dataset YAML configs, individual manifests, and master manifest exist."""
    assert (MANIFEST_DIR / "all_datasets.json").is_file()
    assert (MANIFEST_DIR / "sa-vlsp2016_dev_ids.json").is_file()
    for dataset_name in DEFAULT_DATASET_ORDER:
        assert (CONFIG_DIR / f"{dataset_name}.yaml").is_file()
        assert (MANIFEST_DIR / f"{dataset_name}.json").is_file()


def test_ready_classification_datasets_integrity() -> None:
    """Verify schema, label mapping, unique IDs, counts, and fingerprints on classification sets."""
    for dataset_name in ("uit-vsmec", "uit-vihsd", "vispamreviews", "sa-vlsp2016"):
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
    assert tuple(master["dataset_order"]) == PAPER_DATASET_ORDER
    assert master["ready_count"] == 5
    assert master["total_count"] == 5
    ready_fps: dict[str, str] = {}
    for dataset_name in PAPER_DATASET_ORDER:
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


def _write_sa_temp_config(
    base_dir: Path,
    raw_dir: Path,
    processed_dir: Path,
    manifest_dir: Path,
) -> Path:
    """Write a temporary SA-VLSP2016 YAML config pointing to isolated test directories."""
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = base_dir / "sa-vlsp2016.yaml"
    payload = load_yaml(CONFIG_DIR / "sa-vlsp2016.yaml")
    payload["raw_dir"] = str(raw_dir)
    payload["processed_dir"] = str(processed_dir)
    payload["manifest_path"] = str(manifest_dir / "sa-vlsp2016.json")
    payload["dev_ids_manifest_path"] = str(manifest_dir / "sa-vlsp2016_dev_ids.json")
    with cfg_path.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
    return cfg_path


def test_sa_vlsp2016_dev_split_lock_and_test_isolation(tmp_path: Path) -> None:
    """Verify SA-VLSP2016 locked dev sample_ids, stratified counts, reproducibility, and test sealing."""
    sa_manifest = read_json(MANIFEST_DIR / "sa-vlsp2016.json")
    dev_ids_lock = read_json(MANIFEST_DIR / "sa-vlsp2016_dev_ids.json")
    train_records = read_jsonl(REPO_ROOT / sa_manifest["splits"]["train"]["path"])
    dev_records = read_jsonl(REPO_ROOT / sa_manifest["splits"]["dev"]["path"])
    test_records = read_jsonl(REPO_ROOT / sa_manifest["splits"]["test"]["path"])
    assert sa_manifest["raw_train_total_before_split"] == 5100
    assert len(train_records) == 4590
    assert len(dev_records) == 510
    assert len(test_records) == 1050
    assert sa_manifest["splits"]["train"]["label_distribution"] == {"NEG": 1530, "NEU": 1530, "POS": 1530}
    assert sa_manifest["splits"]["dev"]["label_distribution"] == {"NEG": 170, "NEU": 170, "POS": 170}
    assert sa_manifest["splits"]["test"]["label_distribution"] == {"NEG": 350, "NEU": 350, "POS": 350}
    train_ids = {rec["sample_id"] for rec in train_records}
    dev_ids = [rec["sample_id"] for rec in dev_records]
    assert dev_ids == dev_ids_lock["dev_sample_ids"]
    expected_dev_ids_fp = hashlib.sha256("\n".join(dev_ids).encode("utf-8")).hexdigest()
    assert dev_ids_lock["dev_ids_fingerprint"] == expected_dev_ids_fp == sa_manifest["dev_ids_fingerprint"]
    assert train_ids.isdisjoint(set(dev_ids))
    assert train_ids | set(dev_ids) == {f"sa-vlsp2016_rawtrain_{idx:06d}" for idx in range(5100)}
    raw_dir = tmp_path / "raw_sa"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "data" / "raw" / "sa-vlsp2016" / "vlsp2016_train.csv", raw_dir / "vlsp2016_train.csv")
    (raw_dir / "vlsp2016_test.csv").write_text(
        "Class,Data\npositive,Sản phẩm rất tốt.\nnegative,Không hài lòng.\n",
        encoding="utf-8",
        newline="\n",
    )
    cfg_isolated = _write_sa_temp_config(tmp_path / "cfg", raw_dir, tmp_path / "proc", tmp_path / "man")
    isolated_manifest = process_single_dataset(cfg_isolated, repo_root=REPO_ROOT, download_missing=False)
    assert isolated_manifest["splits"]["train"]["fingerprint"] == sa_manifest["splits"]["train"]["fingerprint"]
    assert isolated_manifest["splits"]["dev"]["fingerprint"] == sa_manifest["splits"]["dev"]["fingerprint"]
    assert isolated_manifest["dev_ids_fingerprint"] == sa_manifest["dev_ids_fingerprint"]
    assert isolated_manifest["splits"]["test"]["fingerprint"] != sa_manifest["splits"]["test"]["fingerprint"]
