from pathlib import Path

from src.data.hashing import compute_dataset_fingerprint, compute_split_fingerprint
from src.data.io_utils import load_yaml, read_json, read_jsonl
from src.data.schema import (
    CLASSIFICATION_FIELDS,
    count_label_distribution,
    validate_classification_records,
    validate_label_mapping,
)
from src.data.vsmec_pilot import build_vsmec_pilot

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
CONFIG_PATH: Path = REPO_ROOT / "configs" / "datasets" / "uit-vsmec.yaml"
MANIFEST_PATH: Path = REPO_ROOT / "data" / "manifests" / "uit-vsmec_pilot.json"
PILOT_DIR: Path = REPO_ROOT / "data" / "examples" / "uit-vsmec"


def test_pilot_files_exist() -> None:
    """Verify that config, pilot JSONL files, sample predictions, and manifest exist."""
    assert CONFIG_PATH.is_file()
    assert (PILOT_DIR / "train.jsonl").is_file()
    assert (PILOT_DIR / "dev.jsonl").is_file()
    assert (PILOT_DIR / "sample_predictions.jsonl").is_file()
    assert MANIFEST_PATH.is_file()


def test_pilot_schema_labels_and_unique_ids() -> None:
    """Verify schema columns, label mapping validity, and unique sample_ids across splits."""
    config = load_yaml(CONFIG_PATH)
    label2id = {str(k): int(v) for k, v in config["label2id"].items()}
    id2label = {int(k): str(v) for k, v in config["id2label"].items()}
    validate_label_mapping(label2id, id2label)
    train_records = read_jsonl(PILOT_DIR / "train.jsonl")
    dev_records = read_jsonl(PILOT_DIR / "dev.jsonl")
    validate_classification_records(train_records, label2id)
    validate_classification_records(dev_records, label2id)
    for record in train_records + dev_records:
        assert tuple(record.keys()) == CLASSIFICATION_FIELDS
    train_ids = {record["sample_id"] for record in train_records}
    dev_ids = {record["sample_id"] for record in dev_records}
    assert train_ids.isdisjoint(dev_ids)


def test_pilot_stratified_distribution() -> None:
    """Verify stratified per-class counts in train and dev pilot slices."""
    config = load_yaml(CONFIG_PATH)
    label2id = {str(k): int(v) for k, v in config["label2id"].items()}
    expected_train = int(config["pilot"]["train_samples_per_class"])
    expected_dev = int(config["pilot"]["dev_samples_per_class"])
    train_records = read_jsonl(PILOT_DIR / "train.jsonl")
    dev_records = read_jsonl(PILOT_DIR / "dev.jsonl")
    train_dist = count_label_distribution(train_records, label2id)
    dev_dist = count_label_distribution(dev_records, label2id)
    assert len(train_records) == expected_train * len(label2id)
    assert len(dev_records) == expected_dev * len(label2id)
    assert all(count == expected_train for count in train_dist.values())
    assert all(count == expected_dev for count in dev_dist.values())


def test_pilot_fingerprints_match_and_reproducible(tmp_path: Path) -> None:
    """Verify manifest fingerprints match disk files and repeat runs produce identical bytes."""
    manifest = read_json(MANIFEST_PATH)
    train_records = read_jsonl(PILOT_DIR / "train.jsonl")
    dev_records = read_jsonl(PILOT_DIR / "dev.jsonl")
    split_fps = {
        "train": compute_split_fingerprint(train_records),
        "dev": compute_split_fingerprint(dev_records),
    }
    assert split_fps["train"] == manifest["splits"]["train"]["fingerprint"]
    assert split_fps["dev"] == manifest["splits"]["dev"]["fingerprint"]
    assert compute_dataset_fingerprint(split_fps) == manifest["dataset_fingerprint"]
    run_one_dir = tmp_path / "run_one"
    run_two_dir = tmp_path / "run_two"
    m1 = build_vsmec_pilot(
        config_path=CONFIG_PATH,
        repo_root=REPO_ROOT,
        output_dir_override=run_one_dir,
        manifest_path_override=run_one_dir / "manifest.json",
        download_missing=False,
    )
    m2 = build_vsmec_pilot(
        config_path=CONFIG_PATH,
        repo_root=REPO_ROOT,
        output_dir_override=run_two_dir,
        manifest_path_override=run_two_dir / "manifest.json",
        download_missing=False,
    )
    assert m1["dataset_fingerprint"] == m2["dataset_fingerprint"] == manifest["dataset_fingerprint"]
    for filename in ("train.jsonl", "dev.jsonl", "sample_predictions.jsonl"):
        assert (run_one_dir / filename).read_bytes() == (run_two_dir / filename).read_bytes()
        assert (run_one_dir / filename).read_bytes() == (PILOT_DIR / filename).read_bytes()


def test_sample_predictions_schema() -> None:
    """Verify sample predictions match dev sample_id order and valid label names."""
    config = load_yaml(CONFIG_PATH)
    label2id = {str(k): int(v) for k, v in config["label2id"].items()}
    dev_records = read_jsonl(PILOT_DIR / "dev.jsonl")
    preds = read_jsonl(PILOT_DIR / "sample_predictions.jsonl")
    assert len(preds) == len(dev_records)
    for dev_rec, pred_rec in zip(dev_records, preds):
        assert set(pred_rec.keys()) == {"sample_id", "predicted_label"}
        assert pred_rec["sample_id"] == dev_rec["sample_id"]
        assert pred_rec["predicted_label"] in label2id
