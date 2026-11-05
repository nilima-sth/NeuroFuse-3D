"""Small training diagnostics only; not a full training loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn


def _use_amp(device: torch.device, enabled: bool) -> bool:
    return bool(enabled and device.type == "cuda" and torch.cuda.is_available())


def forward_memory_measurement(model: nn.Module, batch: torch.Tensor, device: torch.device, *, amp: bool = True) -> dict[str, Any]:
    """Run one inference forward pass and measure CUDA memory when available."""
    model = model.to(device).eval()
    inputs = batch.to(device, non_blocking=True)
    use_amp = _use_amp(device, amp)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        logits = model(inputs)
    result = {
        "output_shape": list(logits.shape),
        "finite": bool(torch.isfinite(logits).all()),
        "amp": use_amp,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0,
    }
    return result


def run_training_steps(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    epochs: int,
    max_batches_per_epoch: int,
    amp: bool = True,
    freeze_batch_norm_statistics: bool = False,
) -> dict[str, Any]:
    """Exercise forward/backward/optimizer/checkpoint prerequisites on bounded batches."""
    model.to(device).train()
    if freeze_batch_norm_statistics:
        # Batch size one is appropriate for the GPU smoke test but unstable for
        # updating BatchNorm running statistics in a six-scan overfit probe.
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    use_amp = _use_amp(device, amp)
    # ResNet34's first 3D float16 backward step overflows PyTorch's default
    # 65,536 scale on the target GPU; 1,024 retains AMP while keeping unscaled
    # gradients finite for the bounded diagnostics.
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=1024.0)
    losses: list[float] = []
    correct = total = 0
    finite_gradients = True
    epoch_metrics: list[dict[str, float]] = []
    for _ in range(epochs):
        epoch_start = len(losses)
        epoch_correct = epoch_total = 0
        for batch_index, batch in enumerate(loader):
            if batch_index >= max_batches_per_epoch:
                break
            inputs = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise RuntimeError("Training smoke test produced a non-finite loss.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite_gradients = finite_gradients and all(
                parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
                for parameter in model.parameters()
            )
            if not finite_gradients:
                raise RuntimeError("Training smoke test produced non-finite gradients.")
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
            batch_correct = int((logits.detach().argmax(dim=1) == targets).sum().item())
            correct += batch_correct
            total += int(targets.numel())
            epoch_correct += batch_correct
            epoch_total += int(targets.numel())
        if len(losses) > epoch_start:
            epoch_metrics.append({
                "mean_loss": float(sum(losses[epoch_start:]) / (len(losses) - epoch_start)),
                "accuracy": float(epoch_correct / epoch_total),
            })
    if not losses:
        raise ValueError("Training smoke test did not receive any batches.")
    return {
        "losses": losses,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "mean_loss": float(sum(losses) / len(losses)),
        "accuracy": float(correct / total),
        "finite_gradients": finite_gradients,
        "amp": use_amp,
        "steps": len(losses),
        "epoch_metrics": epoch_metrics,
        "best_epoch_accuracy": max(metric["accuracy"] for metric in epoch_metrics),
        "minimum_epoch_mean_loss": min(metric["mean_loss"] for metric in epoch_metrics),
        "batch_norm_statistics_frozen": freeze_batch_norm_statistics,
    }


def save_smoke_checkpoint(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()}, path)
