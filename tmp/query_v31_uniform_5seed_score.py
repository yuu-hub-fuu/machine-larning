#!/usr/bin/env python
"""Validate and score the query-v31 5-seed uniform-expert sweep."""

from __future__ import print_function

import argparse
import hashlib
import json
import os

import numpy as np
import torch


ROOT = "/hy-tmp/NCHM-main/out/query-v31-uniform-5seed"
V29_ROOT = "/hy-tmp/NCHM-main/out/query-v29-phasewarm-quarter-seed42"
VERSION = "stage2-checkpoint-v29-phasewise-warmup-quartereval"
SEEDS = (41, 42, 43, 44, 45)
FOLDS = (1, 2, 3, 4, 5)


def artifact_path(seed, fold):
    if seed == 42:
        name = (
            "pesseed42-fold{}-splitseed42-stage2seed42-"
            "bodylr5e-7-headlr1e-4"
        ).format(fold)
        return os.path.join(
            V29_ROOT, "fold-{}".format(fold), "perepoch_{}.pt".format(name)
        )
    name = (
        "pesseed{}-fold{}-splitseed42-stage2seed{}-"
        "uniform-bodylr5e-7-headlr1e-4"
    ).format(seed, fold, seed)
    return os.path.join(
        ROOT,
        "pesseed-{}".format(seed),
        "fold-{}".format(fold),
        "perepoch_{}.pt".format(name),
    )


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric(labels, probs, threshold, mask=None):
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        labels = labels[mask]
        probs = probs[mask]
    pred = probs >= float(threshold)
    gold = labels == 1
    tp = int((pred & gold).sum())
    fp = int((pred & ~gold).sum())
    fn = int((~pred & gold).sum())
    precision = float(tp) / max(tp + fp, 1)
    recall = float(tp) / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-15)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def split_metrics(record, prefix, threshold):
    labels = np.asarray(record[prefix + "_labels"], dtype=np.int64)
    probs = np.asarray(record[prefix + "_probs"], dtype=np.float64)
    clabels = np.asarray(record[prefix + "_clabels"], dtype=np.int64)
    return {
        "full": metric(labels, probs, threshold),
        "intra": metric(labels, probs, threshold, clabels == 0),
        "cross": metric(labels, probs, threshold, clabels != 0),
    }


def validate_payload(payload, seed, fold):
    errors = []
    if payload.get("version") != VERSION:
        errors.append("version={!r}".format(payload.get("version")))
    if payload.get("complete") is not True:
        errors.append("complete is not true")
    if int(payload.get("fold", -1)) != int(fold):
        errors.append("fold mismatch")
    if int(payload.get("split_seed", -1)) != 42:
        errors.append("split seed mismatch")
    if int(payload.get("stage2_init_seed", -1)) != int(seed):
        errors.append("stage2 seed mismatch")
    if int(payload.get("evals_per_epoch", -1)) != 4:
        errors.append("evals_per_epoch mismatch")

    all_records = payload.get("epochs") or []
    if seed == 42:
        if len(all_records) != 12:
            errors.append("seed42 v29 expected 12 checkpoints, got {}".format(len(all_records)))
        records = [row for row in all_records if row.get("phase") == "experts"]
    else:
        if len(all_records) != 4:
            errors.append("expected 4 checkpoints, got {}".format(len(all_records)))
        records = list(all_records)

    if len(records) != 4:
        errors.append("expected 4 uniform checkpoints, got {}".format(len(records)))
    if [int(row.get("epoch", -1)) for row in records] != [0, 0, 0, 0]:
        errors.append("uniform epoch layout mismatch")
    if [row.get("phase") for row in records] != ["experts"] * 4:
        errors.append("uniform phase layout mismatch")
    ids = [row.get("checkpoint_id") for row in records]
    if len(set(ids)) != len(ids) or any(value is None for value in ids):
        errors.append("checkpoint ids missing or duplicated")
    steps = [int(row.get("global_step", -1)) for row in records]
    if any(right <= left for left, right in zip(steps, steps[1:])):
        errors.append("global steps not strictly increasing")
    for index, record in enumerate(records):
        for prefix in ("dev", "test"):
            sizes = [
                len(record[prefix + suffix])
                for suffix in ("_probs", "_labels", "_clabels")
            ]
            if len(set(sizes)) != 1 or sizes[0] == 0:
                errors.append("record {} {} sizes {}".format(index, prefix, sizes))
        if not record.get("optimizer_lrs"):
            errors.append("record {} has no LR snapshot".format(index))
    if errors:
        raise ValueError("; ".join(errors))
    return records


def load_records(seed, fold, path):
    payload = torch.load(path, map_location="cpu")
    return validate_payload(payload, seed, fold)


def select(records, threshold):
    scored = []
    for record in records:
        dev = split_metrics(record, "dev", threshold)
        scored.append((dev["full"]["f1"], int(record["global_step"]), record, dev))
    _, _, record, dev = max(scored, key=lambda row: (row[0], -row[1]))
    return {
        "threshold": float(threshold),
        "checkpoint_id": record["checkpoint_id"],
        "epoch_progress": float(record["epoch_progress"]),
        "global_step": int(record["global_step"]),
        "phase": record.get("phase"),
        "dev": dev,
        "test": split_metrics(record, "test", threshold),
    }


def validate_one(seed, fold, path):
    records = load_records(seed, fold, path)
    return {
        "seed": int(seed),
        "fold": int(fold),
        "artifact": path,
        "sha256": sha256(path),
        "selected_at_030": select(records, 0.30),
        "sensitivity": {
            "{:.2f}".format(threshold): select(records, threshold)
            for threshold in np.arange(0.20, 0.301, 0.01)
        },
    }


def mean_metrics(rows):
    selected = [row["selected_at_030"] for row in rows]
    return {
        split: {
            key: float(np.mean([row["test"][split][key] for row in selected]))
            for key in ("precision", "recall", "f1")
        }
        for split in ("full", "intra", "cross")
    }


def final():
    rows = []
    hashes = {}
    for seed in SEEDS:
        for fold in FOLDS:
            path = artifact_path(seed, fold)
            row = validate_one(seed, fold, path)
            rows.append(row)
            hashes[path] = row["sha256"]
    summary = {
        "protocol": {
            "split_seed": 42,
            "pes_seeds": list(SEEDS),
            "stage2_seeds": list(SEEDS),
            "seed_mapping": "PES seed equals stage2 init seed; split seed fixed at 42",
            "body_lr": 5e-7,
            "new_module_lr": 1e-4,
            "warmup_ratio": 0.10,
            "schedule": "optimizer-step linear warmup plus linear decay",
            "expert_epochs": 1,
            "gate": "frozen uniform",
            "evals_per_epoch": 4,
            "formal_threshold": 0.30,
            "selection": "per-run maximum DEV Full F1 at fixed threshold; ties earliest global step",
            "test_selection": False,
            "seed42_source": "reused four experts-phase checkpoints from query-v29",
        },
        "runs": rows,
        "mean_test_25run": mean_metrics(rows),
        "mean_test_by_seed": {
            str(seed): mean_metrics([row for row in rows if row["seed"] == seed])
            for seed in SEEDS
        },
        "mean_test_by_fold": {
            str(fold): mean_metrics([row for row in rows if row["fold"] == fold])
            for fold in FOLDS
        },
    }
    os.makedirs(ROOT, exist_ok=True)
    metrics_path = os.path.join(ROOT, "final_metrics_devselected030.json")
    hashes_path = os.path.join(ROOT, "artifact_sha256.json")
    for path, payload in ((metrics_path, summary), (hashes_path, hashes)):
        with open(path + ".tmp", "w") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(path + ".tmp", path)
    print(json.dumps(summary["mean_test_25run"], sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    one = subparsers.add_parser("validate")
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--fold", type=int, required=True)
    one.add_argument("--artifact", required=True)
    subparsers.add_parser("final")
    args = parser.parse_args()
    if args.command == "validate":
        result = validate_one(args.seed, args.fold, args.artifact)
        print(json.dumps({
            "seed": result["seed"],
            "fold": result["fold"],
            "selected": result["selected_at_030"]["checkpoint_id"],
            "sha256": result["sha256"],
        }, sort_keys=True))
    else:
        final()


if __name__ == "__main__":
    main()
