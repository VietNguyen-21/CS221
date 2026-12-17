"""Optimizer checks shared by the two training paths."""

import torch

FUSED = "adamw_torch_fused"


def classification_options(config):
    if config["dataset"].endswith("-pilot"):
        return {}
    if not torch.cuda.is_available():
        raise RuntimeError("Official classification requires CUDA for fused AdamW")
    if config.get("optimizer", FUSED) != FUSED:
        raise ValueError(f"Official classification requires {FUSED}")
    return {"optim": FUSED}


def verify_adamw(optimizer, fused):
    if not isinstance(optimizer, torch.optim.AdamW):
        raise RuntimeError("Expected torch.optim.AdamW")
    groups = optimizer.param_groups
    if not groups or any(group.get("fused") is not fused for group in groups):
        raise RuntimeError(f"Expected fused={fused} in every AdamW parameter group")
    return {"optimizer_class": "torch.optim.AdamW", "optimizer_fused": fused}


def prepare_classifier(trainer):
    if trainer.args.optim.value != FUSED or trainer.args.device.type != "cuda":
        raise RuntimeError("TrainingArguments must use CUDA and fused AdamW")
    # Trainer reuses the optimizer created here when building the scheduler.
    try:
        optimizer = trainer.create_optimizer()
    except (TypeError, RuntimeError, ValueError) as exc:
        raise RuntimeError("Cannot create fused AdamW. Check PyTorch and CUDA.") from exc
    return {"optimizer_requested": FUSED, **verify_adamw(optimizer, True)}
