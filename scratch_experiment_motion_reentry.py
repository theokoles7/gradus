"""
# Model-Motion-Based Curriculum Reintroduction.

Extends scratch_experiment_adaptive_pressure.py.

Tests actual training-work allocation against:
    full, shuffle_budget, random, margin, age, lr, motion.

The motion clock measures classifier parameter movement, not full-network
movement. Margin predictions are empirical proxies, not safety guarantees.
"""

import scratch_experiment_adaptive_pressure as base

import argparse
import hashlib
import gc
import json
import math
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from torch.nn import functional as F


__all__ = ["ReentryPolicy"]


# POLICY =========================================================================================

class ReentryPolicy():
    """# Select Examples by Cached or Drift-Adjusted Classification Margin."""

    def __init__(self,
        size:   int,
        mode:   str
    ):
        self._mode_        = mode
        self._clock_       = 0.0
        self._margin_      = np.full(size, -np.inf)
        self._rate_        = np.zeros(size)
        self._last_clock_  = np.zeros(size)
        self._last_epoch_  = np.full(size, -1, dtype = np.int64)

    # METHODS ====================================================================================

    def select(self, stream: np.ndarray, count: int) -> np.ndarray:
        if count == len(stream):
            return stream.copy()

        risk = self._margin_[stream].copy()

        if self._mode_ in ("age", "lr", "motion"):
            elapsed = np.maximum(
                0.0, self._clock_ - self._last_clock_[stream]
            )
            risk -= self._rate_[stream] * elapsed

        positions = np.argsort(risk, kind = "stable")[:count]

        # Select membership by risk, then retain the common shuffled order.
        selected = np.zeros(len(stream), dtype = bool)
        selected[positions] = True

        return stream[selected]

    def observe(self,
        indices:    np.ndarray,
        margins:    np.ndarray,
        epoch:      int
    ):
        previous = self._margin_[indices]
        observed = self._last_epoch_[indices] >= 0

        reentries = int(np.sum(
            observed & (self._last_epoch_[indices] < epoch - 1)
        ))
        flips = int(np.sum(
            observed & (previous > 0.0) & (margins <= 0.0)
        ))

        if self._mode_ in ("age", "lr", "motion"):
            elapsed = self._clock_ - self._last_clock_[indices]
            valid = observed & (elapsed > 1e-12)

            if valid.any():
                selected = indices[valid]
                rate = (
                    np.abs(margins[valid] - previous[valid])
                    / elapsed[valid]
                )

                self._rate_[selected] = np.maximum(
                    0.9 * self._rate_[selected], rate
                )

        self._margin_[indices] = margins
        self._last_clock_[indices] = self._clock_
        self._last_epoch_[indices] = epoch

        return reentries, flips

    def advance(self, movement: float):
        self._clock_ += movement if self._mode_ in ("lr", "motion") else 1.0


# HELPERS ========================================================================================

def budget_plan(args, pass_steps: int):
    return [
        pass_steps if (
            epoch < args.warmup
            or epoch >= args.epochs - args.consolidation
            or (epoch + 1) % args.refresh_every == 0
        ) else max(1, int(math.floor(pass_steps * args.keep)))
        for epoch in range(args.epochs)
    ]


def self_test():
    base.self_test()

    policy = ReentryPolicy(2, "motion")
    policy._margin_[:] = [2.0, 1.0]
    policy._rate_[:] = [3.0, 0.0]

    stream = np.array([0, 1])

    if policy.select(stream, 1).tolist() != [1]:
        raise AssertionError("Initial margin ranking failed.")

    policy.advance(1.0)

    if policy.select(stream, 1).tolist() != [0]:
        raise AssertionError("Motion-triggered reintroduction failed.")

    selected = policy.select(stream, 2)

    if not np.array_equal(selected, stream):
        raise AssertionError("Refresh changed stream order.")

    policy = ReentryPolicy(4, "age")
    policy.observe(np.array([0, 1]), np.array([2.0, 1.0]), 0)
    policy.advance(1.0)
    policy.observe(np.array([0, 1]), np.array([1.0, 1.5]), 1)

    if not np.isfinite(policy._rate_).all():
        raise AssertionError("Sensitivity estimation failed.")

    policy = ReentryPolicy(2, "lr")
    policy._margin_[:] = [2.0, 1.0]
    policy._rate_[:] = [3.0, 0.0]
    policy.advance(0.5)

    if (
        policy._clock_ != 0.5
        or policy.select(np.array([0, 1]), 1).tolist() != [0]
    ):
        raise AssertionError("Learning-rate clock check failed.")

    print("Reentry checks passed, including LR clock.", flush = True)


@torch.no_grad()
def classification_margins(logits, targets):
    correct = logits.gather(1, targets[:, None]).squeeze(1)
    competing = logits.detach().clone()
    competing.scatter_(1, targets[:, None], -torch.inf)

    return correct - competing.max(dim = 1).values


def prepare_data(args, device, output):
    root = base.find_root(args)
    dataset = base.CIFAR100(
        root = str(root), train = True, download = args.download
    )
    labels = np.asarray(dataset.targets, dtype = np.int64)

    rng = np.random.default_rng(1701)
    train_ids, valid_ids = [], []

    for label in range(100):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        valid_ids.extend(indices[:50])
        train_ids.extend(indices[50:])

    train_ids = np.sort(np.asarray(train_ids, dtype = np.int64))
    valid_ids = np.sort(np.asarray(valid_ids, dtype = np.int64))

    np.savez_compressed(
        output / "split.npz",
        train_ids = train_ids,
        valid_ids = valid_ids
    )

    raw = torch.from_numpy(
        np.asarray(dataset.data)
    ).permute(0, 3, 1, 2).contiguous()

    train_raw = raw[torch.from_numpy(train_ids)].to(device)
    valid_raw = raw[torch.from_numpy(valid_ids)].to(device)
    train_targets = torch.as_tensor(labels[train_ids], device = device)
    valid_targets = torch.as_tensor(labels[valid_ids], device = device)

    mean = torch.tensor(
        [0.5071, 0.4867, 0.4408], device = device
    ).reshape(1, 3, 1, 1)
    std = torch.tensor(
        [0.2675, 0.2565, 0.2761], device = device
    ).reshape(1, 3, 1, 1)

    return (
        train_raw, train_targets, valid_raw, valid_targets, mean, std
    ), root


# EXPERIMENT =====================================================================================

def run(args, seed, method, data, output, references):
    raw, targets, valid_raw, valid_targets, mean, std = data
    device = raw.device

    base.seed_all(seed)
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    base.synchronize(device)
    started = time.perf_counter()

    model = base.make_model(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr = args.lr,
        momentum = 0.9,
        weight_decay = 5e-4
    )

    pass_steps = len(raw) // args.batch_size
    eligible = pass_steps * args.batch_size
    plan = budget_plan(args, pass_steps)
    budget = sum(plan)

    if method == "full":
        limits = [pass_steps] * args.epochs
    elif method == "shuffle_budget":
        limits = [
            min(pass_steps, budget - epoch * pass_steps)
            for epoch in range(math.ceil(budget / pass_steps))
        ]
    else:
        limits = plan

    total_steps = sum(limits)
    policy = (
        ReentryPolicy(len(raw), method)
        if method in ("margin", "age", "lr", "motion") else None
    )

    base.synchronize(device)
    charged = time.perf_counter() - started
    completed = 0

    print(
        f"\nSeed {seed}; {method}; {total_steps} updates.",
        flush = True
    )

    for epoch, limit in enumerate(limits):
        base.synchronize(device)
        epoch_start = time.perf_counter()

        stream = np.random.default_rng(
            seed + 80300 + 1009 * epoch
        ).permutation(len(raw))[:eligible]

        count = limit * args.batch_size

        if policy is None:
            selected = stream[:count]
        else:
            selected = policy.select(stream, count)

        if (
            len(selected) != count
            or len(np.unique(selected)) != count
        ):
            raise AssertionError("Invalid training membership.")

        parameters = base.view_parameters(
            len(raw), epoch, seed, device
        )
        reentries, flips = 0, 0

        model.train()

        for step in range(limit):
            indices = selected[
                step * args.batch_size:(step + 1) * args.batch_size
            ]
            device_indices = torch.as_tensor(
                indices, dtype = torch.long, device = device
            )

            lr = 0.5 * args.lr * (
                1.0 + math.cos(
                    math.pi * completed / max(1, total_steps - 1)
                )
            )

            for group in optimizer.param_groups:
                group["lr"] = lr

            images = base.augment(
                raw, device_indices, parameters, mean, std
            )
            labels = targets[device_indices]

            optimizer.zero_grad(set_to_none = True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            margins = (
                classification_margins(logits, labels)
                if policy is not None else None
            )

            before = None

            if method == "motion":
                before = (
                    model.fc.weight.detach().clone(),
                    model.fc.bias.detach().clone()
                )

            loss.backward()
            optimizer.step()

            if policy is None:
                if not math.isfinite(float(loss.detach().cpu())):
                    raise FloatingPointError("Nonfinite training loss.")
            else:
                with torch.no_grad():
                    movement = loss.detach().new_zeros(())

                    if before is not None:
                        movement = (
                            (model.fc.weight - before[0]).square().sum()
                            + (model.fc.bias - before[1]).square().sum()
                        ).sqrt()

                    values = torch.cat([
                        margins,
                        loss.detach().reshape(1),
                        movement.reshape(1)
                    ]).cpu().numpy()

                if not np.isfinite(values).all():
                    raise FloatingPointError("Nonfinite training values.")

                returned, changed = policy.observe(
                    indices, values[:-2], epoch
                )
                policy.advance(lr if method == "lr" else float(values[-1]))

                reentries += returned
                flips += changed

            completed += 1

        base.synchronize(device)
        charged += time.perf_counter() - epoch_start

        checked = (
            epoch == 0
            or (epoch + 1) % args.validate_every == 0
            or epoch + 1 == len(limits)
        )

        validation_loss, accuracy = None, None

        if checked:
            validation_loss, accuracy = base.evaluate(
                model, valid_raw, valid_targets, mean, std
            )

            if epoch == 0:
                # Different update horizons have different cosine LR values.
                # Compare bootstrap equality only within the same horizon.
                key = (seed, total_steps)
                reference = (validation_loss, accuracy)

                if key in references and not np.allclose(
                    reference, references[key], rtol = 0.0, atol = 1e-7
                ):
                    raise AssertionError(
                        "Initial shuffled pass differs within an update budget."
                    )

                references.setdefault(key, reference)

            print(
                f"  pass {epoch + 1:>3}/{len(limits)}: "
                f"accuracy {accuracy:6.2f}; loss {validation_loss:.4f}; "
                f"fraction {count / eligible:.3f}; "
                f"charged {charged:.1f}s",
                flush = True
            )

        base.append_csv(output / "trace.csv", {
            "seed":                 seed,
            "method":               method,
            "epoch":                epoch + 1,
            "updates":              completed,
            "trained_images":       completed * args.batch_size,
            "training_fraction":    count / eligible,
            "charged_seconds":      charged,
            "reentries":            reentries if policy is not None else None,
            "observed_margin_flips": flips if policy is not None else None,
            "clock":                policy._clock_ if policy is not None else None,
            "accuracy":             accuracy,
            "validation_loss":      validation_loss,
        })

    if completed != total_steps:
        raise AssertionError("Update-budget mismatch.")

    torch.save({
        "seed":         seed,
        "method":       method,
        "model":        model.state_dict(),
        "optimizer":    optimizer.state_dict(),
        "policy":       vars(policy) if policy is not None else None,
        "updates":      completed,
    }, output / "checkpoints" / f"seed-{seed}_{method}.pt")

    row = {
        "seed":                 seed,
        "method":               method,
        "accuracy":             accuracy,
        "loss":                 validation_loss,
        "updates":              completed,
        "trained_images":       completed * args.batch_size,
        "update_saving":        1.0 - completed / (pass_steps * args.epochs),
        "charged_seconds":      charged,
        "nominal_passes":       len(limits),
    }

    base.append_csv(output / "results.csv", row)

    return row


# ENTRY POINT ====================================================================================

def main():
    parser = argparse.ArgumentParser(description = __doc__)

    parser.add_argument("--source",          default = "analysis/curriculum_feedback/20261102T130820_269966Z")
    parser.add_argument("--root",            default = None)
    parser.add_argument("--device",          default = "cuda")
    parser.add_argument("--seeds",           type = int, nargs = "+", default = [1, 2, 3])
    parser.add_argument("--epochs",          type = int, default = 60)
    parser.add_argument("--batch-size",      type = int, default = 128)
    parser.add_argument("--lr",              type = float, default = 0.1)
    parser.add_argument("--keep",            type = float, default = 0.5)
    parser.add_argument("--warmup",          type = int, default = 5)
    parser.add_argument("--refresh-every",   type = int, default = 4)
    parser.add_argument("--consolidation",   type = int, default = 10)
    parser.add_argument("--validate-every",  type = int, default = 5)
    parser.add_argument("--output",          default = "analysis/motion_reentry")
    parser.add_argument("--download",        action = "store_true")
    parser.add_argument("--self-test",       action = "store_true")

    args = parser.parse_args()
    self_test()

    if args.self_test:
        return

    if (
        not 0.0 < args.keep < 1.0
        or args.warmup < 2
        or args.consolidation < 1
        or args.epochs <= args.warmup + args.consolidation
        or args.refresh_every < 2
        or args.validate_every < 1
        or not 1 <= args.batch_size <= 45000
        or args.lr <= 0.0
        or not args.seeds
        or len(set(args.seeds)) != len(args.seeds)
    ):
        raise ValueError("Invalid experiment arguments.")

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(args.output) / timestamp
    (output / "checkpoints").mkdir(parents = True, exist_ok = False)

    data, root = prepare_data(args, device, output)

    methods = ["full", "shuffle_budget", "random", "margin", "age", "lr", "motion"]
    pass_steps = len(data[0]) // args.batch_size
    plan = budget_plan(args, pass_steps)

    metadata = {
        "arguments":            vars(args),
        "root":                 str(root),
        "torch":                str(torch.__version__),
        "fresh_initialization": True,
        "methods":              methods,
        "budget_plan":          plan,
        "full_updates":         pass_steps * args.epochs,
        "budget_updates":       sum(plan),
        "motion_clock":         "cumulative classifier weight-and-bias update L2 norm",
        "age_clock":            "optimizer updates",
        "lr_clock":             "sum of optimizer learning rates",
        "script_sha256":        hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "base_script_sha256":   hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),
        "prediction":           "cached margin minus decaying-max sensitivity times elapsed clock",
        "sensitivity_decay":    0.9,
        "guarantee":            "empirical predictor; no forgetting guarantee",
        "selection":            "membership selection followed by common shuffled order",
        "views":                "keyed by image and nominal pass",
        "learning_rate":        "cosine over each method's total optimizer-update budget",
        "refresh":              "all common drop-last eligible images on refresh passes",
        "timing":               "setup and training included; validation and serialization excluded",
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent = 2), encoding = "utf-8"
    )

    print(f"\nOutput: {output}", flush = True)
    print(
        f"Budget: {sum(plan)}/{pass_steps * args.epochs} updates; "
        f"{100.0 * (1.0 - sum(plan) / (pass_steps * args.epochs)):.2f}% saving.",
        flush = True
    )

    jobs = [(seed, method) for seed in args.seeds for method in methods]
    np.random.default_rng(33102).shuffle(jobs)

    references, results = {}, []

    for seed, method in jobs:
        results.append(
            run(args, seed, method, data, output, references)
        )

    for seed in args.seeds:
        selected = {
            row["method"]: row for row in results if row["seed"] == seed
        }

        budgets = {
            selected[method]["updates"]
            for method in methods if method != "full"
        }

        if len(budgets) != 1:
            raise AssertionError("Budgeted methods used different update counts.")

        for control in methods:
            if control == "motion":
                continue

            candidate = selected["motion"]
            baseline = selected[control]

            base.append_csv(output / "contrasts.csv", {
                "seed":             seed,
                "comparison":       f"motion-minus-{control}",
                "accuracy_pp":      candidate["accuracy"] - baseline["accuracy"],
                "loss":             candidate["loss"] - baseline["loss"],
                "charged_ratio":    candidate["charged_seconds"] / baseline["charged_seconds"],
                "update_ratio":     candidate["updates"] / baseline["updates"],
            })

    means = {
        method: {
            key: float(np.mean([
                row[key] for row in results if row["method"] == method
            ]))
            for key in ("accuracy", "loss", "charged_seconds", "updates")
        }
        for method in methods
    }

    strongest_budget_accuracy = max(
        means[method]["accuracy"]
        for method in ("shuffle_budget", "random", "margin", "age", "lr")
    )

    passed = (
        means["motion"]["accuracy"] >= means["full"]["accuracy"] - 0.3
        and means["motion"]["accuracy"] >= strongest_budget_accuracy + 0.3
        and means["motion"]["charged_seconds"] <= 0.8 * means["full"]["charged_seconds"]
    )

    lines = [
        "MODEL-MOTION REINTRODUCTION SCREEN",
        "",
        "method            accuracy       loss    charged_seconds",
    ]

    for method in methods:
        row = means[method]
        lines.append(
            f"{method:<18}{row['accuracy']:8.3f}"
            f"{row['loss']:11.6f}{row['charged_seconds']:19.2f}"
        )

    lines.extend([
        "",
        f"Predeclared screen passed: {passed}",
        "Screen: within 0.3 points of full training, at least 0.3 points",
        "above the strongest matched-update control, and at least 20% faster than full.",
        "These are screening thresholds, not a statistical noninferiority test.",
        "Motion must improve on age, LR-clock and margin to support the proposed mechanism.",
        "Margin changes include augmentation effects; the motion clock omits backbone movement.",
        "Periodic refresh applies to the common drop-last eligible stream.",
        "A positive screen requires replication and a prior-work audit before novelty claims.",
    ])

    summary = "\n".join(lines)
    (output / "summary.txt").write_text(summary + "\n", encoding = "utf-8")

    print("\n" + summary, flush = True)
    print(f"\nOutput: {output}", flush = True)


if __name__ == "__main__":
    main()