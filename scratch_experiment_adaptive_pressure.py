"""
# Adaptive, Coverage-Controlled Curriculum Ordering.

Fresh CIFAR-100 training with:
    shuffle, pace, cycle, adaptive, and cross-seed yoked replay.

Every completed pass trains the same eligible images and augmented views.
The first pass is shuffled for every method and collects cached scores.

Adaptive pressure uses randomized, pass-level perturbations. Feedback is
fractional training-probe loss improvement per charged training second.

This is an experimental candidate, not a novelty or SOTA claim.
"""

import os

# Set before importing Torch so deterministic CUDA matrix products can run.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from torch                 import nn
from torch.nn              import functional as F
from torchvision.datasets  import CIFAR100
from torchvision.models    import resnet18


__all__ = [
    "CoverageQueue",
    "PressureController",
]


# POLICIES =======================================================================================

class CoverageQueue():
    """# Reorder a Shared Stream Without Discarding Waiting Candidates."""

    def __init__(self,
        size:           int,
        batch_size:     int,
        seed:           int,
        maximum_bank:   int = 32,
        anchor:         float = 0.25
    ):
        self._size_         = size
        self._batch_size_   = batch_size
        self._seed_         = seed
        self._maximum_bank_ = maximum_bank
        self._anchor_       = int(round(batch_size * anchor))
        self._eligible_     = (size // batch_size) * batch_size

        self._scores_       = np.full(size, np.nan, dtype = np.float64)
        self._examined_     = 0
        self._prior_        = 1.0

    # METHODS ====================================================================================

    def start(self, epoch: int):
        rng = np.random.default_rng(self._seed_ + 80300 + 1009 * epoch)

        self._stream_   = rng.permutation(self._size_)[:self._eligible_]
        self._pending_  = np.empty(0, dtype = np.int64)
        self._position_ = 0
        self._seen_     = np.zeros(self._size_, dtype = bool)

        finite = self._scores_[np.isfinite(self._scores_)]

        if len(finite):
            self._prior_ = float(np.median(finite))

    def select(self, pressure: float) -> np.ndarray:
        desired = int(round(
            self._batch_size_
            * (1.0 + (self._maximum_bank_ - 1) * pressure)
        ))
        available = (
            len(self._pending_)
            + len(self._stream_) - self._position_
        )
        count = min(
            available,
            max(self._batch_size_, desired, len(self._pending_))
        )

        if count < self._batch_size_:
            raise AssertionError("Not enough candidates for a complete batch.")

        needed = count - len(self._pending_)
        fresh = self._stream_[self._position_:self._position_ + needed]

        self._position_ += len(fresh)
        self._pending_ = np.concatenate([self._pending_, fresh])
        self._examined_ += count

        if count == self._batch_size_:
            positions = np.arange(count)
        else:
            cached = self._scores_[self._pending_]
            scores = np.where(np.isfinite(cached), cached, self._prior_)

            order = np.argsort(
                -scores[self._anchor_:], kind = "stable"
            ) + self._anchor_

            positions = np.concatenate([
                np.arange(self._anchor_),
                order[:self._batch_size_ - self._anchor_]
            ])

        selected = self._pending_[positions].copy()

        if self._seen_[selected].any():
            raise AssertionError("An image was selected twice in one pass.")

        self._seen_[selected] = True

        retained = np.ones(count, dtype = bool)
        retained[positions] = False
        self._pending_ = self._pending_[retained]

        return selected

    def update(self, indices: np.ndarray, scores: np.ndarray):
        self._scores_[indices] = scores

    def finish(self):
        if (
            len(self._pending_)
            or self._position_ != self._eligible_
            or int(self._seen_.sum()) != self._eligible_
        ):
            raise AssertionError("The pass did not preserve complete coverage.")


class PressureController():
    """# Adjust Pressure From Randomized Training-Progress Feedback."""

    def __init__(self,
        seed:       int,
        initial:    float = 0.5,
        radius:     float = 0.2,
        rate:       float = 0.01
    ):
        self._rng_      = np.random.default_rng(seed + 72003)
        self._center_   = initial
        self._radius_   = radius
        self._rate_     = rate
        self._baseline_ = None
        self._scale_    = None
        self._sign_     = 0

    # METHODS ====================================================================================

    def select(self) -> float:
        self._sign_ = int(self._rng_.choice([-1, 1]))

        return self._center_ + self._radius_ * self._sign_

    def update(self, reward: float):
        if not math.isfinite(reward):
            raise FloatingPointError("The controller received nonfinite feedback.")

        if self._baseline_ is None:
            self._baseline_ = reward
            self._scale_ = max(abs(reward), 1e-7)
            return

        residual = reward - self._baseline_

        # Bounded utility prevents a single noisy pass from dominating.
        utility = math.tanh(residual / max(self._scale_, 1e-7))
        gradient = self._sign_ * utility / self._radius_

        self._center_ = float(np.clip(
            self._center_ + self._rate_ * gradient,
            self._radius_,
            1.0 - self._radius_
        ))

        # These statistics are updated after using the previous baseline.
        self._baseline_ = 0.9 * self._baseline_ + 0.1 * reward
        self._scale_ = 0.9 * self._scale_ + 0.1 * abs(residual)


# DATA AND MODEL =================================================================================

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_model(device):
    model = resnet18(weights = None, num_classes = 100)

    model.conv1 = nn.Conv2d(
        3, 64, kernel_size = 3, stride = 1, padding = 1, bias = False
    )
    model.maxpool = nn.Identity()

    return model.to(device)


def view_parameters(size: int, epoch: int, seed: int, device):
    rng = np.random.default_rng(seed + 1000003 * (epoch + 1))

    offsets = torch.as_tensor(
        rng.integers(0, 9, size = (size, 2)),
        dtype = torch.long,
        device = device
    )
    flips = torch.as_tensor(
        rng.integers(0, 2, size = size).astype(bool),
        device = device
    )

    return offsets, flips


def augment(raw, indices, parameters, mean, std):
    offsets, flips = parameters
    images = F.pad(raw[indices], (4, 4, 4, 4))

    axis = torch.arange(32, device = raw.device)
    batch = torch.arange(len(indices), device = raw.device)[:, None, None]

    rows = offsets[indices, 0][:, None, None] + axis[None, :, None]
    cols = offsets[indices, 1][:, None, None] + axis[None, None, :]

    images = images.permute(0, 2, 3, 1)[batch, rows, cols]
    images = images.permute(0, 3, 1, 2).contiguous()
    images = torch.where(
        flips[indices][:, None, None, None],
        images.flip(-1),
        images
    )

    return images.float().div_(255.0).sub_(mean).div_(std)


@torch.no_grad()
def gradient_scores(logits, features, targets):
    errors = logits.softmax(dim = 1)
    errors[torch.arange(len(targets), device = targets.device), targets] -= 1.0

    # Exact per-example classifier weight-and-bias CE gradient norm.
    return (
        errors.norm(dim = 1)
        * (features.square().sum(dim = 1) + 1.0).sqrt()
    )


@torch.no_grad()
def evaluate(model, raw, targets, mean, std, batch_size: int = 256):
    training = model.training
    model.eval()

    loss = torch.zeros((), device = raw.device)
    correct = torch.zeros((), device = raw.device)

    for start in range(0, len(raw), batch_size):
        images = (
            raw[start:start + batch_size].float().div(255.0) - mean
        ) / std
        labels = targets[start:start + batch_size]
        logits = model(images)

        loss += F.cross_entropy(logits, labels, reduction = "sum")
        correct += (logits.argmax(dim = 1) == labels).sum()

    model.train(training)

    return float(loss.item() / len(raw)), float(100.0 * correct.item() / len(raw))


# CHECKS =========================================================================================

def self_test():
    size, batch = 83, 8

    for plan in (
        np.zeros(10),
        np.ones(10),
        np.linspace(0.0, 1.0, 10),
        np.linspace(1.0, 0.0, 10)
    ):
        outputs = []

        for repeat in range(2):
            queue = CoverageQueue(size, batch, 7, maximum_bank = 4)
            queue.start(0)
            queue._scores_[:] = np.arange(size)

            selected = []

            for step, pressure in enumerate(plan):
                indices = queue.select(float(pressure))
                selected.extend(indices.tolist())
                queue.update(indices, np.sin(indices + step))

            queue.finish()

            if not np.array_equal(np.sort(selected), np.sort(queue._stream_)):
                raise AssertionError("Queue coverage check failed.")

            if not plan.any() and not np.array_equal(selected, queue._stream_):
                raise AssertionError("FIFO equivalence check failed.")

            outputs.append(selected)

        if outputs[0] != outputs[1]:
            raise AssertionError("Queue replay check failed.")

    generator = torch.Generator().manual_seed(4)
    raw = torch.randint(
        0, 256, (6, 3, 32, 32), generator = generator, dtype = torch.uint8
    )
    mean = torch.zeros(1, 3, 1, 1)
    std = torch.ones(1, 3, 1, 1)
    parameters = view_parameters(6, 2, 9, torch.device("cpu"))

    indices = torch.arange(6)
    order = torch.tensor([3, 1, 5, 0, 4, 2])

    first = augment(raw, indices, parameters, mean, std)[order]
    second = augment(raw, indices[order], parameters, mean, std)

    if not torch.equal(first, second):
        raise AssertionError("Augmentation depends on batch order.")

    head = nn.Linear(5, 3)
    features = torch.randn(4, 5)
    targets = torch.tensor([0, 1, 2, 0])
    predicted = gradient_scores(head(features), features, targets)

    for index in range(4):
        loss = F.cross_entropy(
            head(features[index:index + 1]),
            targets[index:index + 1]
        )
        gradients = torch.autograd.grad(loss, tuple(head.parameters()))
        actual = torch.cat([value.flatten() for value in gradients]).norm()

        if not torch.allclose(predicted[index], actual, rtol = 1e-5, atol = 1e-6):
            raise AssertionError("Classifier-gradient score check failed.")

    print("Preflight passed: coverage, FIFO, queue replay, views, gradient scores.",
          flush = True)


# OUTPUT =========================================================================================

def append_csv(path: Path, row: dict):
    exists = path.exists()

    with path.open("a", newline = "", encoding = "utf-8") as file:
        writer = csv.DictWriter(file, fieldnames = list(row))

        if not exists:
            writer.writeheader()

        writer.writerow(row)


def find_root(args) -> Path:
    candidates = []

    if args.root:
        candidates.append(Path(args.root))

    metadata_path = Path(args.source) / "metadata.json"

    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding = "utf-8"))

        def collect(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if (
                        key in ("root", "data_root", "dataset_root")
                        and isinstance(item, str)
                    ):
                        candidates.append(Path(item))

                    collect(item)

            elif isinstance(value, list):
                for item in value:
                    collect(item)

        collect(metadata)

    candidates.extend([
        Path("data"),
        Path("datasets"),
        Path("data/cifar100"),
        Path("datasets/cifar100"),
        Path(".")
    ])

    for root in candidates:
        if (root / "cifar-100-python" / "train").is_file():
            return root

    if args.download:
        return Path(args.root or "data")

    raise FileNotFoundError(
        "Could not locate the existing CIFAR-100 data. "
        "Pass --root with the directory containing cifar-100-python."
    )


# EXPERIMENT =====================================================================================

def run(args, seed, method, replay, data, output, references):
    device, raw, targets, valid_raw, valid_targets, mean, std, probe_ids = data

    seed_all(seed)
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    synchronize(device)
    wall_start = time.perf_counter()
    setup_start = wall_start

    model = make_model(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr = args.lr,
        momentum = 0.9,
        weight_decay = 5e-4
    )

    captured = {}

    def capture_features(module, inputs):
        captured["features"] = inputs[0].detach()

    handle = model.fc.register_forward_pre_hook(capture_features)

    queue = CoverageQueue(
        len(raw), args.batch_size, seed,
        maximum_bank = args.maximum_bank
    )
    controller = PressureController(seed)

    # Allocate the extra probe buffers only for the feedback method.
    probe_raw = raw[probe_ids] if method == "adaptive" else None
    probe_targets = targets[probe_ids] if method == "adaptive" else None

    synchronize(device)
    charged = time.perf_counter() - setup_start

    pass_steps = len(raw) // args.batch_size
    total_steps = pass_steps * args.epochs

    previous_probe = None
    pressure_plan = []
    target_time = None
    target_epoch = None
    validation_loss = None
    accuracy = None
    bootstrap_loss = None
    bootstrap_accuracy = None

    print(f"\nSeed {seed}; {method}; {args.epochs} passes.", flush = True)

    for epoch in range(args.epochs):
        synchronize(device)
        started = time.perf_counter()

        queue.start(epoch)
        parameters = view_parameters(len(raw), epoch, seed, device)

        center_before = controller._center_
        fixed_pressure = None

        if epoch == 0:
            fixed_pressure = 0.0
        elif method == "adaptive":
            fixed_pressure = controller.select()
        elif method == "yoked":
            fixed_pressure = float(replay[epoch])

        pressures = []
        examined_before = queue._examined_

        model.train()

        for step in range(pass_steps):
            global_step = epoch * pass_steps + step

            lr = 0.5 * args.lr * (
                1.0 + math.cos(math.pi * global_step / (total_steps - 1))
            )

            for group in optimizer.param_groups:
                group["lr"] = lr

            if fixed_pressure is not None:
                pressure = fixed_pressure
            else:
                progress = (
                    global_step - pass_steps
                ) / max(1, total_steps - pass_steps - 1)

                if method == "shuffle":
                    pressure = 0.0
                elif method == "pace":
                    pressure = 1.0 - progress
                elif method == "cycle":
                    pressure = 0.5 * (1.0 - math.cos(2.0 * math.pi * progress))
                else:
                    raise ValueError(f"Unknown method: {method}")

            pressure = float(np.clip(pressure, 0.0, 1.0))
            pressures.append(pressure)

            indices = queue.select(pressure)
            device_indices = torch.as_tensor(
                indices, dtype = torch.long, device = device
            )

            images = augment(raw, device_indices, parameters, mean, std)
            labels = targets[device_indices]

            optimizer.zero_grad(set_to_none = True)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            scores = gradient_scores(logits, captured["features"], labels)

            loss.backward()
            optimizer.step()

            # One transfer also checks the loss without another synchronization.
            values = torch.cat([
                scores.detach(),
                loss.detach().reshape(1)
            ]).cpu().numpy()

            if not np.isfinite(values).all():
                raise FloatingPointError(
                    f"Nonfinite training values: seed={seed}, "
                    f"method={method}, epoch={epoch + 1}, step={step}."
                )

            queue.update(indices, values[:-1])

        queue.finish()

        probe_loss = None
        reward = None

        if method == "adaptive":
            probe_loss, _ = evaluate(
                model, probe_raw, probe_targets, mean, std
            )

        synchronize(device)
        elapsed = time.perf_counter() - started

        if method == "adaptive":
            if previous_probe is not None:
                reward = (
                    math.log(max(previous_probe, 1e-12))
                    - math.log(max(probe_loss, 1e-12))
                ) / max(elapsed, 1e-12)

                controller.update(reward)

            previous_probe = probe_loss

        synchronize(device)
        charged += time.perf_counter() - started
        pressure_plan.append(float(np.mean(pressures)))

        # Validation is measured separately and never feeds the controller.
        checked = (
            epoch == 0
            or (epoch + 1) % args.validate_every == 0
            or epoch + 1 == args.epochs
        )

        if checked:
            validation_loss, accuracy = evaluate(
                model, valid_raw, valid_targets, mean, std
            )

            if epoch == 0:
                bootstrap_loss = validation_loss
                bootstrap_accuracy = accuracy
                reference = (bootstrap_loss, bootstrap_accuracy)

                if seed in references:
                    if not np.allclose(
                        reference, references[seed], rtol = 0.0, atol = 1e-7
                    ):
                        raise AssertionError(
                            "Methods did not reproduce the same initial "
                            f"shuffled pass for seed {seed}."
                        )
                else:
                    references[seed] = reference

            if target_time is None and accuracy >= args.target:
                target_time = charged
                target_epoch = epoch + 1

        append_csv(output / "trace.csv", {
            "seed":                 seed,
            "method":               method,
            "epoch":                epoch + 1,
            "steps":                (epoch + 1) * pass_steps,
            "charged_seconds":      charged,
            "pressure":             pressure_plan[-1],
            "mean_window":          (
                queue._examined_ - examined_before
            ) / pass_steps,
            "center_before":        center_before if method == "adaptive" else None,
            "center_after":         controller._center_ if method == "adaptive" else None,
            "perturbation":         controller._sign_ if method == "adaptive" and epoch else None,
            "training_probe_loss":  probe_loss,
            "reward":               reward,
            "validation_loss":      validation_loss if checked else None,
            "accuracy":             accuracy if checked else None,
        })

        if checked:
            print(
                f"  pass {epoch + 1:>3}/{args.epochs}: "
                f"accuracy {accuracy:6.2f}; loss {validation_loss:.4f}; "
                f"pressure {pressure_plan[-1]:.3f}; "
                f"charged {charged:.1f}s",
                flush = True
            )

    handle.remove()

    torch.save({
        "seed":             seed,
        "method":           method,
        "epoch":            args.epochs,
        "model":            model.state_dict(),
        "optimizer":        optimizer.state_dict(),
        "pressure_plan":    pressure_plan,
    }, output / "checkpoints" / f"seed-{seed}_{method}.pt")

    row = {
        "seed":                     seed,
        "method":                   method,
        "accuracy":                 accuracy,
        "loss":                     validation_loss,
        "steps":                    total_steps,
        "images":                   total_steps * args.batch_size,
        "complete_passes":          args.epochs,
        "coverage":                 1.0,
        "charged_seconds":          charged,
        "wall_seconds":             time.perf_counter() - wall_start,
        "candidate_slots":          queue._examined_,
        "probe_forward_images":     args.epochs * len(probe_ids) if method == "adaptive" else 0,
        "observed_target_seconds":  target_time,
        "observed_target_epoch":    target_epoch,
        "bootstrap_accuracy":       bootstrap_accuracy,
        "bootstrap_loss":           bootstrap_loss,
        "peak_cuda_mib":            (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda" else None
        ),
    }

    append_csv(output / "results.csv", row)

    if method == "adaptive":
        (output / f"pressure_seed-{seed}.json").write_text(
            json.dumps(pressure_plan, indent = 2),
            encoding = "utf-8"
        )

    return row, pressure_plan


# ENTRY POINT ====================================================================================

def main():
    parser = argparse.ArgumentParser(description = __doc__)

    parser.add_argument("--source",          default = "analysis/curriculum_feedback/20261102T130820_269966Z")
    parser.add_argument("--root",            default = None)
    parser.add_argument("--device",          default = "cuda")
    parser.add_argument("--seeds",           type = int, nargs = "+", default = [1, 2, 3])
    parser.add_argument("--epochs",          type = int, default = 60)
    parser.add_argument("--batch-size",      type = int, default = 128)
    parser.add_argument("--maximum-bank",    type = int, default = 32)
    parser.add_argument("--lr",              type = float, default = 0.1)
    parser.add_argument("--probe-size",      type = int, default = 2048)
    parser.add_argument("--validate-every",  type = int, default = 5)
    parser.add_argument("--target",          type = float, default = 70.0)
    parser.add_argument("--output",          default = "analysis/adaptive_pressure")
    parser.add_argument("--download",        action = "store_true")
    parser.add_argument("--self-test",       action = "store_true")

    args = parser.parse_args()

    self_test()

    if args.self_test:
        return

    if (
        len(set(args.seeds)) != len(args.seeds)
        or len(args.seeds) < 2
        or args.epochs < 3
        or not 1 <= args.batch_size <= 45000
        or args.maximum_bank < 1
        or args.probe_size < 1
        or args.validate_every < 1
        or args.lr <= 0.0
    ):
        raise ValueError("Invalid experiment arguments.")

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    root = find_root(args)
    dataset = CIFAR100(
        root = str(root), train = True, download = args.download
    )
    labels = np.asarray(dataset.targets, dtype = np.int64)

    # One fixed, stratified 45k/5k split for all methods and model seeds.
    split_rng = np.random.default_rng(1701)
    train_ids, valid_ids = [], []

    for label in range(100):
        indices = np.flatnonzero(labels == label)
        split_rng.shuffle(indices)
        valid_ids.extend(indices[:50])
        train_ids.extend(indices[50:])

    train_ids = np.sort(np.asarray(train_ids, dtype = np.int64))
    valid_ids = np.sort(np.asarray(valid_ids, dtype = np.int64))

    if len(train_ids) != 45000 or len(valid_ids) != 5000:
        raise AssertionError("Unexpected CIFAR-100 split sizes.")

    raw = torch.from_numpy(
        np.asarray(dataset.data)
    ).permute(0, 3, 1, 2).contiguous()

    train_raw = raw[torch.from_numpy(train_ids)].to(device)
    valid_raw = raw[torch.from_numpy(valid_ids)].to(device)
    train_targets = torch.as_tensor(labels[train_ids], device = device)
    valid_targets = torch.as_tensor(labels[valid_ids], device = device)

    del raw, dataset

    mean = torch.tensor(
        [0.5071, 0.4867, 0.4408], device = device
    ).reshape(1, 3, 1, 1)
    std = torch.tensor(
        [0.2675, 0.2565, 0.2761], device = device
    ).reshape(1, 3, 1, 1)

    probe_ids = torch.as_tensor(
        np.random.default_rng(1702).choice(
            len(train_ids),
            size = min(args.probe_size, len(train_ids)),
            replace = False
        ),
        dtype = torch.long,
        device = device
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(args.output) / timestamp
    (output / "checkpoints").mkdir(parents = True, exist_ok = False)

    np.savez_compressed(
        output / "split.npz",
        train_ids = train_ids,
        valid_ids = valid_ids,
        probe_local_ids = probe_ids.cpu().numpy()
    )

    methods = ["shuffle", "pace", "cycle", "adaptive", "yoked"]
    donors = {
        seed: args.seeds[(index - 1) % len(args.seeds)]
        for index, seed in enumerate(args.seeds)
    }

    metadata = {
        "arguments":                    vars(args),
        "root":                         str(root),
        "torch":                        str(torch.__version__),
        "device":                       str(device),
        "gpu":                          torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "methods":                      methods,
        "yoked_donors":                 donors,
        "fresh_initialization":         True,
        "source_used_only_to_find_data": True,
        "train_split_sha256":           hashlib.sha256(train_ids.tobytes()).hexdigest(),
        "script_sha256":                hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "controller": {
            "initial_center":           0.5,
            "perturbation_radius":      0.2,
            "update_rate":              0.01,
            "feedback":                 "log training-probe loss reduction per charged pass second",
            "baseline_ema":             0.9,
            "scale_ema":                0.9,
            "utility":                  "tanh standardized feedback",
        },
        "timing": {
            "charged":                  "model/policy setup, training, score collection, controller probes and updates",
            "excluded":                 "dataset loading, validation, result serialization and checkpoint saving",
            "target":                   "first observed validation checkpoint reaching target; not exact crossing time",
        },
        "recipe": {
            "model":                    "torchvision ResNet-18, 3x3 stride-1 stem, no maxpool",
            "optimizer":                "SGD, momentum=0.9, weight_decay=5e-4",
            "lr":                       "per-update cosine, no warmup",
            "augmentation":             "zero-pad-4 crop and horizontal flip, keyed by image and pass",
            "score":                    "cached classifier weight-and-bias CE gradient norm",
            "anchor":                   "25 percent oldest-first",
        },
    }

    (output / "metadata.json").write_text(
        json.dumps(metadata, indent = 2), encoding = "utf-8"
    )

    print(f"\nOutput: {output}", flush = True)
    print(f"Data: {root}; device: {device}; {len(methods) * len(args.seeds)} runs.",
          flush = True)

    data = (
        device, train_raw, train_targets, valid_raw, valid_targets,
        mean, std, probe_ids
    )

    pending = [(seed, method) for seed in args.seeds for method in methods]
    job_rng = np.random.default_rng(33101)
    plans, references, results, order = {}, {}, [], []

    while pending:
        ready = [
            job for job in pending
            if job[1] != "yoked" or donors[job[0]] in plans
        ]
        job = ready[int(job_rng.integers(len(ready)))]
        pending.remove(job)

        seed, method = job
        order.append({"seed": seed, "method": method})

        (output / "job_order.json").write_text(
            json.dumps(order, indent = 2), encoding = "utf-8"
        )

        replay = plans[donors[seed]] if method == "yoked" else None

        row, plan = run(
            args, seed, method, replay, data, output, references
        )
        results.append(row)

        if method == "adaptive":
            plans[seed] = plan

    for seed in args.seeds:
        selected = {
            row["method"]: row for row in results if row["seed"] == seed
        }

        for control in ("shuffle", "pace", "cycle", "yoked"):
            adaptive = selected["adaptive"]
            baseline = selected[control]

            append_csv(output / "contrasts.csv", {
                "seed":                 seed,
                "comparison":           f"adaptive-minus-{control}",
                "accuracy_pp":          adaptive["accuracy"] - baseline["accuracy"],
                "loss":                 adaptive["loss"] - baseline["loss"],
                "charged_seconds":      adaptive["charged_seconds"] - baseline["charged_seconds"],
                "charged_ratio":        adaptive["charged_seconds"] / baseline["charged_seconds"],
            })

    lines = [
        "ADAPTIVE COVERAGE-CONTROLLED ORDERING",
        "",
        "method       accuracy       loss    charged_seconds",
    ]

    for method in methods:
        selected = [row for row in results if row["method"] == method]
        lines.append(
            f"{method:<12}"
            f"{np.mean([row['accuracy'] for row in selected]):9.3f}"
            f"{np.mean([row['loss'] for row in selected]):11.6f}"
            f"{np.mean([row['charged_seconds'] for row in selected]):19.2f}"
        )

    lines.extend([
        "",
        "Fresh initialization; results are not directly comparable to prior continuations.",
        "The first shuffled pass matched across methods within each seed.",
        "All fixed-update methods completed the same eligible images and views.",
        "Adaptive feedback used a fixed training-only probe, never validation.",
        "Yoked replay used another seed's realized requested-pressure sequence.",
        "Candidate budgets differ; actual candidate slots and charged times are saved.",
        "Target times are first observed crossings at validation checkpoints.",
        "A useful feedback result should improve on pacing and cross-seed replay.",
        "Neither a positive result nor this standard feedback update establishes novelty.",
    ])

    summary = "\n".join(lines)
    (output / "summary.txt").write_text(summary + "\n", encoding = "utf-8")

    print("\n" + summary, flush = True)
    print(f"\nOutput: {output}", flush = True)


if __name__ == "__main__":
    main()