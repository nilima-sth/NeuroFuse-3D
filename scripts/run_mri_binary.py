#!/usr/bin/env python3
"""Prepare, train, resume or evaluate the binary MRI and clinical models."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Lock labels, clinical policy and all subject partitions before training")
    prepare.add_argument("--config", type=Path, default=ROOT / "configs/mri_binary.yaml")
    prepare.add_argument("--seen-manifest", type=Path, action="append", required=True,
                         help="Previously evaluated participant manifest; repeat for each known cohort")
    run = sub.add_parser("run", help="Train all repeated folds and freeze the final model")
    run.add_argument("--cnn-python", type=Path, required=True, help="Python with CUDA PyTorch and MONAI")
    train = sub.add_parser("train-job", help="Train or resume one scheduled CNN job")
    train.add_argument("--job", required=True)
    predict = sub.add_parser("predict", help="Predict with one frozen CNN checkpoint")
    for name in ("checkpoint", "manifest", "processed-dir", "output"):
        predict.add_argument("--" + name, type=Path, required=True)
    evaluate = sub.add_parser("evaluate", help="Evaluate a genuinely new cohort once with frozen thresholds")
    evaluate.add_argument("--manifest", type=Path, required=True)
    evaluate.add_argument("--processed-dir", type=Path, required=True)
    evaluate.add_argument("--cnn-python", type=Path, required=True)
    sub.add_parser("status", help="Show saved progress without training or scoring")
    for command in (prepare, run, train, predict, evaluate, sub.choices["status"]):
        command.add_argument("--workspace", type=Path, required=True, help="Output directory outside the codebase")
    args = parser.parse_args()
    from mri.binary.protocol import external_workspace
    args.workspace = external_workspace(args.workspace, ROOT)
    from mri.binary import pipeline
    if args.command == "prepare":
        result = pipeline.prepare(ROOT, args.workspace, args.config, args.seen_manifest)
        print(json.dumps(dict(workspace=str(args.workspace), cnn_jobs=result["cnn_jobs"], state="prepared")))
    elif args.command == "run":
        pipeline.run(args.workspace, args.cnn_python)
    elif args.command == "status":
        progress = json.loads((args.workspace / "progress.json").read_text())
        if "job" in progress:
            history = args.workspace / "jobs" / progress["job"] / "history.json"
            if history.exists():
                epochs = json.loads(history.read_text())
                if epochs:
                    progress["last_completed_epoch"] = epochs[-1]
        print(json.dumps(progress, indent=2))
    elif args.command == "evaluate":
        print(json.dumps(pipeline.evaluate_once(args.workspace, args.manifest, args.processed_dir, args.cnn_python)))
    else:
        import fcntl
        import numpy as np
        from mri.binary import cnn
        protocol = pipeline.read_protocol(args.workspace)
        if args.command == "train-job":
            matches = [job for stage in protocol["stages"] for job in stage["jobs"] if job["name"] == args.job]
            if len(matches) != 1:
                raise ValueError("Unknown or ambiguous CNN job.")
            directory = args.workspace / "jobs" / args.job
            with (directory / "worker.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if not pipeline.completed_job(directory):
                    cnn.train_job(args.workspace, matches[0], protocol)
        else:
            frozen = json.loads((args.workspace / "frozen/model.json").read_text())
            if args.checkpoint.parent.resolve() != (args.workspace / "frozen").resolve():
                raise ValueError("Inference must use the frozen ensemble checkpoints.")
            pipeline.verify_hashes({str(args.checkpoint): frozen["artifact_sha256"][args.checkpoint.name]})
            probabilities = cnn.predict_checkpoint(args.checkpoint, args.manifest, args.processed_dir)
            np.save(args.output, probabilities)


if __name__ == "__main__":
    main()
