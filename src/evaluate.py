"""Reload a checkpoint or rescore saved classification or span predictions."""

import argparse
import json
import math
from pathlib import Path


from src.artifacts import DATASETS, ROOT, require, verify_lock, seal
from src.data.hashing import compute_split_fingerprint
from src.data.io_utils import read_jsonl, read_json, write_json, write_jsonl
from src.evaluation.classification import evaluate_classification
from src.data.schema import validate_classification_records


def align_labels(records, predictions):
    gold_by_id = {}
    for record in records:
        sample_id = record["sample_id"]
        if sample_id in gold_by_id:
            raise ValueError(f"Duplicate gold sample_id: {sample_id}")
        gold_by_id[sample_id] = record["label"]

    predicted_by_id = {}
    for prediction in predictions:
        sample_id = prediction["sample_id"]
        if sample_id in predicted_by_id:
            raise ValueError(f"Duplicate predicted sample_id: {sample_id}")
        predicted_by_id[sample_id] = prediction["predicted_label"]

    missing = gold_by_id.keys() - predicted_by_id.keys()
    extra = predicted_by_id.keys() - gold_by_id.keys()
    if missing or extra:
        raise ValueError(f"Mismatched sample_id sets: missing={sorted(missing)}, extra={sorted(extra)}")
    return list(gold_by_id.values()), [predicted_by_id[sample_id] for sample_id in gold_by_id]


def guard_output(run_dir, split, config):
    if not config.get(f"{split}_file"):
        raise ValueError(f"No {split} file configured")
    suffix = "_dev" if split == "dev" else ""
    for stem, kind in [("metrics", "json"), ("predictions", "jsonl"),
                       ("trace", "jsonl"), ("diagnostics", "json")]:
        dest = run_dir / f"{stem}{suffix}.{kind}"
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Use a fresh evaluation copy, output exists: {dest}")
    if split == "test":
        metric = "span_macro_f1" if config.get("task_type") == "span_extraction" else "macro_f1"
        selection = read_json(run_dir / "selection.json")
        dev = read_json(run_dir / "metrics_dev.json")
        if selection["criterion"] != metric or not math.isclose(
            dev[metric], selection["selected_" + metric], rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError("Reload and verify the selected dev checkpoint before test")


def rescore(config, split, predictions):
    ds = config["dataset"]
    require(ds in DATASETS and split in ("dev", "test"), "Unknown dataset or split")
    meta_source = read_json(ROOT / "data/manifests" / f"{ds}.json")
    meta = meta_source["splits"][split]
    mapping = config["label2id"]
    require(mapping == meta_source["label2id"] and config[f"{split}_file"] == meta["path"],
            "Wrong mapping or split")
    records = read_jsonl(ROOT / meta["path"])
    field = "index_spans" if ds == "vihos" else "label"
    require(compute_split_fingerprint(records, field) == meta["fingerprint"], "Fingerprint mismatch")
    if ds == "vihos":
        from src.evaluation.span import BIO, evaluate_spans
        require(mapping == {name: i for i, name in enumerate(BIO)}, "Wrong BIO mapping")
        require(config["split_fingerprints"][split] == meta["fingerprint"], "Wrong span split")
        return evaluate_spans(records, predictions, split)
    validate_classification_records(records, mapping)
    gold, pred = align_labels(records, predictions)
    return evaluate_classification(gold, pred, sorted(mapping, key=mapping.get))


def evaluate(run_dir: Path, split: str, predictions_file: Path | None = None):
    if split not in ("dev", "test"):
        raise ValueError("Expected dev or test")
    config = read_json(run_dir / "resolved_config.json")
    if predictions_file is not None:
        return rescore(config, split, read_jsonl(predictions_file))
    guard_output(run_dir, split, config)
    if split == "test":
        verify_lock(run_dir)
    if config.get("task_type") == "span_extraction":
        from src.vihos import evaluate_run

        return evaluate_run(run_dir, config, split, predictions_file)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers import DataCollatorWithPadding, Trainer, TrainingArguments
    from src.train import load_split, tokenize_records

    split_file = config.get(f"{split}_file")
    if not split_file:
        raise ValueError(f"No {split} file configured for {run_dir}")
    label2id = config["label2id"]
    labels = sorted(label2id, key=label2id.__getitem__)
    records = load_split(split_file, label2id)
    if config["fp16"] and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to evaluate the checkpoint in fp16")

    checkpoint = run_dir / "checkpoint"
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if model.config.label2id != label2id:
        raise ValueError("Checkpoint label mapping differs from resolved_config.json")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(run_dir),
            per_device_eval_batch_size=config["micro_batch_size"],
            fp16=config["fp16"],
            seed=config["seed"],
            report_to="none",
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    encoded = tokenize_records(records, tokenizer, label2id, config["max_length"])
    result = trainer.predict(encoded)
    predicted_ids = result.predictions.argmax(axis=-1).tolist()
    predictions = [
        {"sample_id": record["sample_id"], "predicted_label": labels[label_id]}
        for record, label_id in zip(records, predicted_ids, strict=True)
    ]
    y_true, y_pred = align_labels(records, predictions)
    metrics = evaluate_classification(y_true, y_pred, labels)
    if split == "dev":
        expected = read_json(run_dir / "selection.json")["selected_macro_f1"]
        if not math.isclose(metrics["macro_f1"], expected, rel_tol=0, abs_tol=1e-6):
            raise ValueError("Reloaded dev Macro-F1 differs from selection")
    suffix = "_dev" if split == "dev" else ""
    write_jsonl(run_dir / f"predictions{suffix}.jsonl", predictions)
    write_json(run_dir / f"metrics{suffix}.json", metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=("dev", "test"))
    mode.add_argument("--lock-dev", action="store_true", help="Seal a verified dev run before test")
    parser.add_argument("--predictions", type=Path, help="Rescore JSONL without loading a model or writing files")
    args = parser.parse_args()
    if args.lock_dev:
        if args.predictions:
            parser.error("--lock-dev cannot take predictions")
        seal(args.run_dir)
        return
    metrics = evaluate(args.run_dir, args.split, args.predictions)
    if args.predictions or "span_macro_f1" in metrics:
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    else:
        print(f"{args.split} Macro-F1: {metrics['macro_f1']:.8f}")


if __name__ == "__main__":
    main()
