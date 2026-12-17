"""Temporary synthetic data only. No hub, pretrained models or GPU."""
import csv
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from src import evaluate, train
from src.data import build_datasets as build
from src.data.io_utils import load_yaml, read_json, read_jsonl, write_json
from src.data.schema import validate_label_mapping
from src.optimizer_policy import FUSED, classification_options, prepare_classifier, verify_adamw

CONFIG = Path(__file__).resolve().parents[1] / "configs/datasets"


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    monkeypatch.setattr(build, "get_git_commit_hash", lambda root: "fixture")
    for ds in build.DEFAULT_DATASET_ORDER:
        cfg = load_yaml(CONFIG / f"{ds}.yaml")
        directory = tmp_path / cfg["raw_dir"]
        directory.mkdir(parents=True)
        for split, name in cfg["raw_splits"].items():
            with (directory / name).open("w", encoding="utf8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(cfg["columns"].values())
                if ds == "vihos":
                    writer.writerow([" a b ", "[1]"])
                    continue
                choices = list(cfg.get("raw_label_map") or cfg["label2id"])
                for i in range(60):
                    writer.writerow([f"row {split} {i}", choices[i % len(choices)]])
                if ds == "uit-vihsd" and split == "train":
                    writer.writerows([[" ", "0"], ["", "1"]])
    return tmp_path


@pytest.mark.parametrize("flags,tag,count", [
    ([], "all_six", 6), (["--paper-only"], "paper", 5),
    (["--datasets", "uit-victsd"], "subset", 1),
])
def test_build(fake_data, monkeypatch, flags, tag, count):
    root = fake_data
    ref = root / "data/manifests/all_datasets.json"
    write_json(ref, {"keep": True})
    monkeypatch.setattr(sys, "argv", ["build", "--repo-root", str(root),
                        "--config-dir", str(CONFIG), "--no-download", *flags])
    build.main()
    path = root / "data/processed/_manifests"
    master = read_json(path / f"{tag}.json")
    assert master["ready_count"] == master["total_count"] == count
    assert read_json(ref) == {"keep": True}
    assert ("uit-victsd" in master["datasets"]) == (count != 5)
    if count > 1:
        assert read_json(path / "uit-vihsd.json")["splits"]["train"]["dropped_count"] == 2
        assert len(read_json(path / "sa-vlsp2016_dev_ids.json")["dev_sample_ids"]) == 6
        assert read_jsonl(root / "data/processed/vihos/dev.jsonl")[0]["text"] == " a b "
    if count != 5:
        assert read_jsonl(root / "data/processed/uit-victsd/dev.jsonl")[1]["label"] == "TOXIC"
    with pytest.raises(FileExistsError):
        build.main()


def test_gated(tmp_path):
    result = build.build_all_datasets(CONFIG, tmp_path, tmp_path / "report.json", ["uit-vihsd"], False)
    assert result["datasets"]["uit-vihsd"]["status"] == "pending_manual_download"


def test_protect(fake_data):
    root = fake_data
    with pytest.raises(ValueError):
        build.build_all_datasets(CONFIG, root, root / "data/manifests/all_datasets.json", None, False)
    path = root / "data/processed/uit-vihsd/train.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("{}\n")
    with pytest.raises(FileExistsError):
        build.build_all_datasets(CONFIG, root, root / "report.json", ["uit-vihsd"], False)
    assert path.read_text() == "{}\n"


@pytest.mark.parametrize("default", ["adamw_torch", FUSED])
def test_explicit(default, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    options = {"optim": default, **classification_options({"dataset": "uit-vihsd"})}
    assert options["optim"] == FUSED
    assert classification_options({"dataset": "uit-vsmec-pilot"}) == {}
    opt = Mock(spec=torch.optim.AdamW)
    opt.param_groups = [{"fused": True}, {"fused": True}]
    args = SimpleNamespace(optim=SimpleNamespace(value=FUSED), device=torch.device("cuda"))
    trainer = SimpleNamespace(args=args, create_optimizer=Mock(return_value=opt))
    assert prepare_classifier(trainer)["optimizer_fused"]
    opt.param_groups[1]["fused"] = False
    with pytest.raises(RuntimeError):
        prepare_classifier(trainer)
    trainer.create_optimizer.side_effect = TypeError("no fused")
    with pytest.raises(RuntimeError, match="Cannot create"):
        prepare_classifier(trainer)
    with pytest.raises(RuntimeError):
        verify_adamw(object(), True)


def test_train_guards(tmp_path, monkeypatch):
    cfg = load_yaml(CONFIG.parent / "experiments/bamibert/uit-vsmec.yaml")
    dc = load_yaml(CONFIG / "uit-vsmec.yaml")
    monkeypatch.setattr(train, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(train, "load_yaml", lambda p: cfg if p == "fixture" else dc)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for part in ("train", "dev"):
        f = tmp_path / cfg[part + "_file"]
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    with pytest.raises(RuntimeError, match="CUDA"):
        train.train("fixture", 42)
    with pytest.raises(ValueError, match="seed"):
        train.train("fixture", 7)
    cfg["micro_batch_size"] = 4
    with pytest.raises(ValueError, match="40"):
        train.train("fixture", 42)
    cfg["micro_batch_size"] = 8
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    (tmp_path / "outputs/uit-vsmec/bamibert/seed_42").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        train.train("fixture", 42)
    with pytest.raises(ValueError):
        validate_label_mapping({"bad": 2}, {0: "bad"})


def test_dev_before_test(tmp_path):
    config = {"test_file": "fake"}
    write_json(tmp_path / "selection.json", {"criterion": "macro_f1", "selected_macro_f1": 0.75})
    with pytest.raises(FileNotFoundError):
        evaluate.guard_output(tmp_path, "test", config)
    write_json(tmp_path / "metrics_dev.json", {"macro_f1": 0.5})
    with pytest.raises(ValueError):
        evaluate.guard_output(tmp_path, "test", config)
    write_json(tmp_path / "metrics_dev.json", {"macro_f1": 0.75})
    evaluate.guard_output(tmp_path, "test", config)
    (tmp_path / "predictions.jsonl").touch()
    with pytest.raises(FileExistsError):
        evaluate.guard_output(tmp_path, "test", config)


def test_sa_ids_and_fingerprint(fake_data):
    ids = fake_data / "data/manifests/sa-vlsp2016_dev_ids.json"
    write_json(ids, {"dev_sample_ids": ["different"]})
    with pytest.raises(ValueError, match="SA dev IDs"):
        build.build_all_datasets(CONFIG, fake_data, fake_data / "master.json", ["sa-vlsp2016"], False)
    assert read_json(ids)["dev_sample_ids"] == ["different"]
    ref = fake_data / "data/manifests/uit-victsd.json"
    write_json(ref, {"dataset_fingerprint": "different"})
    with pytest.raises(ValueError, match="fingerprint"):
        build.build_all_datasets(CONFIG, fake_data, fake_data / "master.json", ["uit-victsd"], False)
    assert read_json(ref)["dataset_fingerprint"] == "different"


def test_rescore_read_only(tmp_path, monkeypatch):
    from src.data.hashing import compute_split_fingerprint
    from src.data.io_utils import write_jsonl
    row = dict(text="abc", sample_id="fake", index_spans=[0], char_spans=[[0, 1]])
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    fp = compute_split_fingerprint([row], "index_spans")
    labels = {"O": 0, "B-T": 1, "I-T": 2}
    write_jsonl(tmp_path / "gold.jsonl", [row])
    write_json(tmp_path / "data/manifests/vihos.json", dict(label2id=labels,
               splits={"test": {"path": "gold.jsonl", "fingerprint": fp}}))
    write_json(tmp_path / "resolved_config.json", dict(task_type="span_extraction", dataset="vihos",
               label2id=labels, test_file="gold.jsonl", split_fingerprints={"test": fp}))
    write_json(tmp_path / "metrics.json", {"keep": True})
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [{"sample_id": "fake", "predicted_char_spans": [[0, 1]]}])
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert evaluate.evaluate(tmp_path, "test", path)["span_macro_f1"] == 1
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_reject_swapped_splits(monkeypatch):
    cfg = load_yaml(CONFIG.parent / "experiments/visobert/uit-vihsd.yaml")
    cfg["dev_file"], cfg["test_file"] = cfg["test_file"], cfg["dev_file"]
    monkeypatch.setattr(train, "load_yaml", lambda p: cfg)
    with pytest.raises(ValueError, match="dev path"):
        train.train("fake", 42)
