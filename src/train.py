"""Fine-tune a sequence or ViHOS token classifier and select on dev."""

import argparse
import platform
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from src.optimizer_policy import classification_options, prepare_classifier
from src.data.io_utils import get_git_commit_hash, load_yaml, read_jsonl, write_json
from src.data.schema import validate_classification_records, validate_label_mapping
from src.evaluation.classification import evaluate_classification


REPO_ROOT = Path(__file__).resolve().parents[1]


class EpochTimer(TrainerCallback):
    """Measure the training batches before the end-of-epoch evaluation and save."""

    def __init__(self):
        self.seconds = []

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.started = time.perf_counter()

    def on_epoch_end(self, args, state, control, **kwargs):
        if args.device.type == "cuda":
            torch.cuda.synchronize(args.device)
        self.seconds.append(time.perf_counter() - self.started)


def load_split(file, label2id):
    path = REPO_ROOT / file
    records = read_jsonl(path)
    if not records:
        raise ValueError(f"Empty evaluation or training split: {path}")
    validate_classification_records(records, label2id)
    return records


def tokenize_records(records, tokenizer, label2id, max_length):
    encoded = tokenizer(
        [record["text"] for record in records],
        truncation=True,
        max_length=max_length,
    )
    return [
        {
            **{key: values[index] for key, values in encoded.items()},
            "labels": label2id[record["label"]],
        }
        for index, record in enumerate(records)
    ]


def train(config_path: Path, seed: int, pilot: bool = False) -> Path:
    config = load_yaml(config_path)
    if config["model"] not in ("visobert", "bamibert"):
        raise ValueError("Unknown model")
    if Path(config["dataset"]).name != config["dataset"] or config["dataset"] in ("", ".", ".."):
        raise ValueError("Invalid dataset name")
    if config["dataset"] != "uit-vsmec-pilot":
        for part in ("train", "dev", "test"):
            if config.get(f"{part}_file") != f"data/processed/{config['dataset']}/{part}.jsonl":
                raise ValueError(f"Unexpected {part} path for official run")
        if seed != 42 or config["fp16"] is not True:
            raise ValueError("Official runs require seed 42 and fp16")
        files = [(REPO_ROOT / config[f"{part}_file"]).resolve()
                 for part in ("train", "dev", "test")]
        if len(set(files)) != 3:
            raise ValueError("Expected distinct train, dev and test paths")
        for path in files[:2]:
            if not path.is_file():
                raise FileNotFoundError(path)
    batch_size = config["micro_batch_size"]
    accumulation = config["gradient_accumulation_steps"]
    if type(batch_size) is not int or type(accumulation) is not int:
        raise ValueError("Batch and accumulation must be integers")
    if batch_size <= 0 or accumulation <= 0 or batch_size * accumulation != 40:
        raise ValueError("micro_batch_size * gradient_accumulation_steps must be 40")
    if config["fp16"] and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the fp16 experiment")

    dataset_config = load_yaml(REPO_ROOT / config["dataset_config"])
    if config["dataset"].removesuffix("-pilot") != dataset_config["dataset_name"]:
        raise ValueError("Experiment and dataset configuration disagree")
    if dataset_config["task_type"] == "span_extraction":
        from src.train_span import train_span

        return train_span(config, dataset_config, seed, pilot)
    if pilot:
        raise ValueError("--pilot is for ViHOS only. Classification pilots have separate configs.")
    options = classification_options(config)
    label2id = dataset_config["label2id"]
    id2label = dataset_config["id2label"]
    validate_label_mapping(label2id, id2label)
    label_order = [id2label[index] for index in range(len(id2label))]
    if dataset_config["primary_metric"] != "macro_f1":
        raise ValueError("Checkpoint selection requires primary_metric: macro_f1")

    run_dir = REPO_ROOT / "outputs" / config["dataset"] / config["model"] / f"seed_{seed}"
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")
    train_records = load_split(config["train_file"], label2id)
    dev_records = load_split(config["dev_file"], label2id)
    if {row["sample_id"] for row in train_records} & {row["sample_id"] for row in dev_records}:
        raise ValueError("Train and dev share sample IDs")
    set_seed(seed)
    pretrained = config["pretrained"]
    revision = config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(pretrained, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained, revision=revision, label2id=label2id, id2label=id2label,
    )

    def compute_metrics(result):
        gold = [id2label[index] for index in result.label_ids.tolist()]
        predicted = [id2label[index] for index in result.predictions.argmax(axis=-1).tolist()]
        scores = evaluate_classification(gold, predicted, label_order)
        return {key: scores[key] for key in ("accuracy", "weighted_f1", "macro_f1")}

    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as temp_dir:
        staged = Path(temp_dir) / "run"
        args = TrainingArguments(
            output_dir=str(Path(temp_dir) / "epochs"),
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,
            num_train_epochs=config["epochs"],
            learning_rate=config["learning_rate"],
            adam_epsilon=config["adam_epsilon"],
            seed=seed,
            fp16=config["fp16"],
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            report_to="none",
            **options,
        )
        if args.world_size != 1 or args.n_gpu > 1:
            raise RuntimeError("Run on one device to keep the effective batch size at 40")
        epoch_timer = EpochTimer()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tokenize_records(train_records, tokenizer, label2id, config["max_length"]),
            eval_dataset=tokenize_records(dev_records, tokenizer, label2id, config["max_length"]),
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[epoch_timer],
        )
        observed = prepare_classifier(trainer) if options else {}
        is_cuda = args.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        started = time.perf_counter()
        trainer.train()
        if is_cuda:
            torch.cuda.synchronize(args.device)
        train_seconds = time.perf_counter() - started
        epoch_scores = [
            {
                "epoch": int(entry["epoch"]),
                "step": entry["step"],
                **{key: entry[f"eval_{key}"] for key in ("accuracy", "weighted_f1", "macro_f1")},
            }
            for entry in trainer.state.log_history
            if "eval_macro_f1" in entry
        ]
        # Trainer promotes a new checkpoint only on a strict improvement.
        selected = max(epoch_scores, key=lambda entry: entry["macro_f1"])
        if Path(trainer.state.best_model_checkpoint).name != f"checkpoint-{selected['step']}":
            raise RuntimeError("Loaded checkpoint does not match the selected dev epoch")
        resolved = {
            **config,
            "seed": seed,
            "label2id": label2id,
            "id2label": id2label,
            "primary_metric": "macro_f1",
            "precision": "fp16" if args.fp16 else "fp32",
            "scheduler": args.lr_scheduler_type.value,
            "warmup_steps": args.get_warmup_steps(trainer.state.max_steps),
            "weight_decay": args.weight_decay,
            "optimizer": args.optim.value,
            **observed,
            "git_commit": get_git_commit_hash(REPO_ROOT),
            "python": platform.python_version(),
            "versions": {
                name: version(name) for name in
                ("torch", "transformers", "accelerate", "sentencepiece", "protobuf")
            },
            "device": str(args.device),
            "gpu": torch.cuda.get_device_name(args.device) if is_cuda else None,
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(args.device) if is_cuda else None,
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(args.device) if is_cuda else None,
            "train_seconds": train_seconds,
            "train_epoch_seconds": epoch_timer.seconds,
            "train_samples": len(train_records),
            "dev_samples": len(dev_records),
        }
        trainer.save_model(str(staged / "checkpoint"))
        write_json(staged / "resolved_config.json", resolved)
        write_json(staged / "selection.json", {
            "criterion": "macro_f1",
            "tie_break": "earliest_epoch",
            "epochs": epoch_scores,
            "selected_epoch": selected["epoch"],
            "selected_step": selected["step"],
            "selected_macro_f1": selected["macro_f1"],
        })
        staged.rename(run_dir)
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true", help="ViHOS: first 80 training rows, one epoch, full dev")
    args = parser.parse_args()
    print(f"Saved run to {train(args.config, args.seed, args.pilot)}")


if __name__ == "__main__":
    main()
