"""From-scratch binary ResNet34 workers with resumable, epoch-boundary state."""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from monai.data.utils import worker_init_fn
from monai.networks.nets import resnet34
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from mri.training.data import MRISplitDataset, build_transforms
from .protocol import KEYS, sha256, write_json


def scratch_model():
    return resnet34(pretrained=False, spatial_dims=3, n_input_channels=1, num_classes=2)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def loader(manifest, processed_dir, split, *, workers=0, generator=None):
    dataset = MRISplitDataset(Path(manifest), Path(processed_dir), split=split,
                             transform=build_transforms(training=split == "train"))
    return DataLoader(dataset, batch_size=1, shuffle=split == "train", num_workers=workers,
                      generator=generator, worker_init_fn=worker_init_fn, pin_memory=torch.cuda.is_available())


def predict(model, batches, device):
    probabilities, targets = [], []
    model.eval()
    with torch.inference_mode():
        for batch in batches:
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(batch["image"].to(device))
            probabilities.extend(torch.softmax(logits.float(), 1)[:, 1].cpu().tolist())
            targets.extend(batch["target"].tolist())
    return np.asarray(targets, dtype=int), np.asarray(probabilities, dtype=float)


def train_epoch(model, batches, optimizer, scaler, device, accumulation_steps):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss_sum = correct = count = 0
    optimizer_steps = skipped_amp_steps = 0
    for step, batch in enumerate(batches):
        images, targets = batch["image"].to(device), batch["target"].to(device)
        window = min(accumulation_steps, len(batches) - (step // accumulation_steps) * accumulation_steps)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss; no model is promoted.")
        scaler.scale(loss / window).backward()
        if (step + 1) % accumulation_steps == 0 or step + 1 == len(batches):
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                if not scaler.is_enabled():
                    raise RuntimeError("Non-finite training gradients; refusing checkpoint selection.")
                # Discard this accumulated batch and retry later batches at a smaller scale.
                scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
                skipped_amp_steps += 1
            else:
                scaler.step(optimizer)
                scaler.update()
                optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)
        loss_sum += loss.detach().item() * len(targets)
        correct += (logits.argmax(1) == targets).sum().item()
        count += len(targets)
    if optimizer_steps == 0:
        raise RuntimeError("No finite optimizer updates completed; refusing checkpoint selection.")
    return dict(loss=loss_sum / count, accuracy=correct / count,
                optimizer_steps=optimizer_steps, skipped_amp_steps=skipped_amp_steps)


def job_signature(job, config, directory):
    payload = dict(job=job, cnn=config, fit=sha256(directory / "fit.csv"),
                   predict=sha256(directory / "predict.csv"))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def train_job(workspace: Path, job: dict, protocol: dict, *, device_name="cuda"):
    directory = workspace / "jobs" / job["name"]
    config = protocol["config"]["cnn"]
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Fix GPU access before starting ResNet34 training.")
    torch.set_num_threads(2)
    seed_everything(job["seed"])
    signature = job_signature(job, config, directory)
    model = scratch_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=3, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    generator = torch.Generator()
    fit = loader(directory / "fit.csv", protocol["processed_dir"], "train", workers=config["num_workers"], generator=generator)
    validation = loader(directory / "fit.csv", protocol["processed_dir"], "validation", workers=config["num_workers"])
    last, best_path = directory / "last.pt", directory / "best.pt"
    start, best, stale, history = 0, (-1., float("-inf")), 0, []
    if last.exists():
        resume = json.loads((directory / "resume.json").read_text())
        if sha256(last) != resume["sha256"]:
            raise ValueError("Resume checkpoint was modified.")
        saved = torch.load(last, map_location=device, weights_only=True)
        if saved["signature"] != signature:
            raise ValueError("Resume belongs to a different partition or training configuration.")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start, best, stale, history = saved["epoch"], tuple(saved["best"]), saved["stale"], saved["history"]
    for epoch in range(start, config["max_epochs"]):
        if stale >= config["patience"]:
            break
        tick = time.monotonic()
        epoch_seed = job["seed"] + epoch
        seed_everything(epoch_seed)
        generator.manual_seed(epoch_seed)
        fit.dataset.transform.set_random_state(seed=epoch_seed)
        training = train_epoch(model, fit, optimizer, scaler, device, config["accumulation_steps"])
        y, p = predict(model, validation, device)
        auc = float(roc_auc_score(y, p))
        clipped = np.clip(p, 1e-7, 1-1e-7)
        loss = float(-np.mean(y * np.log(clipped) + (1-y) * np.log1p(-clipped)))
        candidate = (auc, -loss)
        if candidate > best:
            best, stale = candidate, 0
            save_state(best_path, dict(signature=signature, model=model.state_dict(), epoch=epoch+1,
                                       class_names=["Non-impaired", "Impaired"], pretrained=False))
        else:
            stale += 1
        scheduler.step(auc)
        record = dict(epoch=epoch+1, training=training, checkpoint_validation_auc=auc,
                      checkpoint_validation_loss=loss, seconds=time.monotonic()-tick)
        history.append(record)
        save_state(last, dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                              scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch+1,
                              best=list(best), stale=stale, history=history))
        write_json(directory / "resume.json", dict(sha256=sha256(last), epoch=epoch+1))
        write_json(directory / "history.json", history)
        print(json.dumps(dict(job=job["name"], **record)), flush=True)
    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected["model"], strict=True)
    prediction_loader = loader(directory / "predict.csv", protocol["processed_dir"], "test", workers=config["num_workers"])
    _, probabilities = predict(model, prediction_loader, device)
    rows = pd.read_csv(directory / "predict.csv")
    output = rows[KEYS + ["target_class", "role"]].copy()
    output["probability"] = probabilities
    output.to_csv(directory / "probabilities.csv", index=False)
    result = dict(job=job["name"], signature=signature, selected_epoch=selected["epoch"],
                  trained_from_scratch=True, runtime=dict(torch=str(torch.__version__), numpy=np.__version__,
                  cuda=torch.version.cuda, device=str(device)), output_sha256={name:sha256(directory/name) for name in
                  ("best.pt", "probabilities.csv", "history.json")})
    write_json(directory / "completed.json", result)
    last.unlink(missing_ok=True)
    (directory / "resume.json").unlink(missing_ok=True)
    return result


def predict_checkpoint(checkpoint, manifest, processed_dir, *, device_name="cuda"):
    device = torch.device(device_name)
    model = scratch_model().to(device)
    selected = torch.load(checkpoint, map_location=device, weights_only=True)
    if selected.get("pretrained") is not False or selected.get("class_names") != ["Non-impaired", "Impaired"]:
        raise ValueError("Only the selected scratch-trained binary checkpoints are permitted.")
    model.load_state_dict(selected["model"], strict=True)
    return predict(model, loader(manifest, processed_dir, "test"), device)[1]
