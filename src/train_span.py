"""Single-device ViHOS training with one CE term per aligned group."""

import math
import platform
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F
from transformers import (
    AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup, set_seed,
)

from src.optimizer_policy import verify_adamw
from src.data.io_utils import get_git_commit_hash, read_json, write_json
from src.data.schema import validate_label_mapping
from src.evaluation.span import BIO
from src.vihos import LABELS, ROOT, forward_groups, load_records, predict, prepare


METRIC = "span_macro_f1"


def best_epoch(history):
    # max keeps the first occurrence of a tie. Do not round the dev scores.
    return max(history, key=lambda row: row[METRIC])


def update_window(model, optimizer, scheduler, scaler, batches, forward):
    """One optimizer update. Normalize over the actual groups in this entire window."""
    count = sum(len(ex.groups) for batch in batches for ex in batch)
    optimizer.zero_grad(set_to_none=True)
    if not count:
        return None
    total = 0.0
    for batch in batches:
        targets = [tag for ex in batch for tag in ex.labels]
        if not targets:
            continue
        pooled = forward(batch)
        labels = torch.tensor(targets, device=pooled.device)
        loss = F.cross_entropy(pooled.float(), labels, reduction="sum") / count
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite ViHOS loss")
        total += loss.detach().item()
        scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= old_scale:
        scheduler.step()
    return total


def train_span(config, dataset, seed, pilot=False):
    config = dict(config)
    validate_label_mapping(dataset["bio_label2id"], dataset["bio_id2label"])
    if dataset["bio_label2id"] != LABELS or dataset["primary_metric"] != METRIC:
        raise ValueError("Expected ViHOS O/B-T/I-T mapping and span_macro_f1")
    if (config["dataset"] != "vihos" or config["max_length"] != 128
            or config.get("min_gold_overlap", 0.5) != 0.5 or seed != 42
            or not 1 <= config["epochs"] <= 10):
        raise ValueError("Expected vihos, max_length 128, overlap 0.5, seed 42 and 1-10 epochs")
    if pilot:
        config.update(dataset="vihos-pilot", epochs=1)
        config.pop("test_file", None)
    manifest = read_json(ROOT / dataset["manifest_path"])
    config.update(
        task_type="span_extraction", primary_metric=METRIC, seed=seed, pilot=pilot,
        min_gold_overlap=0.5, label2id=LABELS, id2label=dict(enumerate(BIO)),
        dataset_fingerprint=manifest["dataset_fingerprint"],
        split_fingerprints={k: v["fingerprint"] for k, v in manifest["splits"].items()},
    )
    run_dir = ROOT / "outputs" / config["dataset"] / config["model"] / f"seed_{seed}"
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}")
    train_rows = load_records(config, "train")
    dev_rows = load_records(config, "dev")
    if {r["sample_id"] for r in train_rows} & {r["sample_id"] for r in dev_rows}:
        raise ValueError("Train/dev ID overlap")
    if pilot:
        train_rows = train_rows[:80]
        config["pilot_train_ids"] = [r["sample_id"] for r in train_rows]

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = config["fp16"]
    pretrained, revision = config["pretrained"], config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(pretrained, revision=revision, use_fast=True)
    train_set, train_stats = prepare(tokenizer, train_rows, config["max_length"], "train", supervision=True)
    dev_set, dev_stats = prepare(tokenizer, dev_rows, config["max_length"], "dev")
    model = AutoModelForTokenClassification.from_pretrained(
        pretrained, revision=revision, label2id=LABELS, id2label=config["id2label"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  eps=config["adam_epsilon"], weight_decay=0.0,
                                  fused=device.type == "cuda")
    observed = verify_adamw(optimizer, device.type == "cuda")
    micro = config["micro_batch_size"]
    effective = micro * config["gradient_accumulation_steps"]
    steps = math.ceil(len(train_set) / effective) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, 0, steps)
    # A pilot has just two updates, so start below the usual 65536 scale.
    scaler = torch.amp.GradScaler("cuda", enabled=fp16, init_scale=4096)
    rng = torch.Generator().manual_seed(seed)

    def forward(batch):
        return forward_groups(model, tokenizer, batch, device, fp16)

    history, times = [], []
    diagnostics = Counter(empty_windows=0, empty_micro_batches=0, overflow_windows=0)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run_dir.parent) as tmp:
        staged = Path(tmp) / "run"
        checkpoint = staged / "checkpoint"
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        step = 0
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            epoch_start = time.perf_counter()
            order = torch.randperm(len(train_set), generator=rng).tolist()
            losses = []
            for start in range(0, len(order), effective):
                window = [train_set[i] for i in order[start:start + effective]]
                batches = [window[i:i + micro] for i in range(0, len(window), micro)]
                diagnostics["empty_micro_batches"] += sum(not any(e.groups for e in b) for b in batches)
                old_scale = scaler.get_scale()
                loss = update_window(model, optimizer, scheduler, scaler, batches, forward)
                if loss is None:
                    diagnostics["empty_windows"] += 1
                    continue
                if scaler.get_scale() < old_scale:
                    diagnostics["overflow_windows"] += 1
                    continue
                losses.append(loss)
                step += 1
            if not losses:
                raise RuntimeError(f"No valid optimizer updates in epoch {epoch}")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - epoch_start)
            scores, _, decoding, _ = predict(model, tokenizer, dev_set, config, device, "dev")
            entry = {
                "epoch": epoch, "step": step, "mean_update_loss": sum(losses) / len(losses),
                **{key: scores[key] for key in (*dataset["metrics"], "span_f1_positive", "positive_count")},
                **decoding,
            }
            history.append(entry)
            print(entry, flush=True)
            if best_epoch(history) is entry:
                model.save_pretrained(checkpoint)
                tokenizer.save_pretrained(checkpoint)
        selected = best_epoch(history)
        elapsed = time.perf_counter() - started
        write_json(staged / "selection.json", {
            "criterion": METRIC, "tie_break": "earliest_epoch", "epochs": history,
            "selected_epoch": selected["epoch"], "selected_step": selected["step"],
            "selected_span_macro_f1": selected[METRIC],
        })
        write_json(staged / "resolved_config.json", {
            **config, "train_samples": len(train_rows), "dev_samples": len(dev_rows),
            "git_commit": get_git_commit_hash(ROOT), "python": platform.python_version(),
            "versions": {p: version(p) for p in ("torch", "transformers", "tokenizers", "sentencepiece")},
            "precision": "fp16" if fp16 else "fp32", "device": str(device),
            "initial_loss_scale": 4096 if fp16 else None,
            **observed,
            "optimizer_requested": "adamw_fused" if device.type == "cuda" else "adamw",
            "optimizer": "adamw_fused" if device.type == "cuda" else "adamw",
            "scheduler": "linear", "warmup_steps": 0, "weight_decay": 0.0, "max_grad_norm": 1.0,
            "train_seconds": elapsed, "train_epoch_seconds": times,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
            "alignment": {"train": train_stats, "dev": dev_stats}, "updates": diagnostics,
        })
        staged.rename(run_dir)
    return run_dir
