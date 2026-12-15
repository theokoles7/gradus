"""# Batch-Context Curriculum: Checkpoint Continuation Pilot.

Save beside scratch_curriculum_feedback.py. Uses no official test data.
Compares equal-update continuations and a shuffled, time-budgeted control.
Initialization is charged; the existing common checkpoint prefix is not timed.
Native BatchNorm buffers are retained. Gradient correction does not imply
identical buffer trajectories, novelty, accuracy preservation or training speedup.
"""

__all__ = ["Composition", "Correction"]

from argparse                   import ArgumentParser, Namespace
from datetime                   import datetime, timezone
from itertools                  import combinations
from json                       import dump, load
from math                       import comb, cos, lgamma, pi, sqrt
from pathlib                    import Path
from time                       import perf_counter
from types                      import SimpleNamespace
from typing                     import Optional, Tuple

import numpy                    as np
import pandas                   as pd
import torch
from torch.nn.functional        import cross_entropy
from torch.optim                import SGD
from torchvision.datasets       import CIFAR100

import scratch_curriculum_feedback as experiment

# SAMPLING =========================================================================================

class Composition():
    """# Draw Batch Compositions with Known Reference and Proposal Probabilities."""

    def __init__(self,
        size:           int,
        batch_size:     int
    ):
        self._size_:        int = size
        self._batch_size_:  int = batch_size
        self._hard_size_:   int = size // 2
        self._counts_ = np.arange(max(0, batch_size - size + self._hard_size_),
                                  min(batch_size, self._hard_size_) + 1)

        def log_choose(n, k):
            return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)

        logs = np.array([log_choose(self._hard_size_, int(k)) +
                         log_choose(size - self._hard_size_, batch_size - int(k))
                         for k in self._counts_])
        self._mass_ = np.exp(logs - logs.max())
        self._mass_ /= self._mass_.sum()
        cuts = self._counts_[np.searchsorted(np.cumsum(self._mass_), [1 / 3, 2 / 3])]
        self._groups_ = np.searchsorted(cuts, self._counts_, side = "left")
        self._probability_ = np.bincount(self._groups_, weights = self._mass_)

        if len(self.probability) != 3 or min(self.probability) <= 0:
            raise ValueError("Three nonempty composition groups are required.")

    # PROPERTIES ===================================================================================

    @property
    def probability(self) -> np.ndarray:
        """# Reference Probabilities of the Three Composition Groups."""
        return self._probability_

    # METHODS ======================================================================================

    def refresh(self, scores: np.ndarray):
        order = np.argsort(scores, kind = "stable")
        self._easy_, self._hard_ = order[:-self._hard_size_], order[-self._hard_size_:]

    def sample(self, proposal: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, int, float]:
        group = int(rng.choice(3, p = proposal))
        eligible = np.flatnonzero(self._groups_ == group)
        position = int(rng.choice(eligible, p = self._mass_[eligible] / self.probability[group]))
        count = int(self._counts_[position])
        ids = np.concatenate([rng.choice(self._hard_, count, replace = False),
                              rng.choice(self._easy_, self._batch_size_ - count, replace = False)])

        return rng.permutation(ids), group, float(self.probability[group] / proposal[group])

# PREDICTABLE GRADIENT CORRECTION ===================================================================

class Correction():
    """# Online Regression on Cached Features with a Computable Reference Mean."""

    def __init__(self,
        features:       Optional[torch.Tensor],
        parameters:     int,
        batch_size:     int,
        probability:    np.ndarray
    ):
        self._features_ = features
        self._probability_ = probability
        self._moments_ = np.ones(3)
        self._numerator_, self._denominator_, self._observations_ = 0.0, 0.0, 0

        if features is not None:
            size = len(features)
            self._sum_ = features.double().sum(dim = 0)
            factor = sqrt((size - batch_size) / (batch_size * (size - 1)))
            self._scale_ = (features.std(dim = 0, correction = 0) * factor).clamp_min(1e-4)
            self._matrix_ = features.new_zeros(features.shape[1], parameters)
            self._intercept_ = features.new_zeros(parameters)

    # PROPERTIES ===================================================================================

    @property
    def proposal(self) -> np.ndarray:
        optimal = self._probability_ * np.sqrt(np.maximum(self._moments_, 1e-12))
        optimal /= optimal.sum()
        return 0.5 * self._probability_ + 0.5 * optimal

    # METHODS ======================================================================================

    def apply(self,
        gradient:   torch.Tensor,
        ids:        torch.Tensor,
        weight:     float,
        group:      int
    ) -> Tuple[torch.Tensor, float]:
        """# Correct First; Update the Predictor Afterwards."""
        coefficient = 0.0

        if self._features_ is None:
            result = weight * gradient
            moment = float(torch.dot(gradient, gradient))

        else:
            mean = (self._sum_ / len(self._features_)).float()
            feature = (self._features_[ids].mean(dim = 0) - mean) / self._scale_
            prediction = self._intercept_ + feature @ self._matrix_
            control = weight * prediction - self._intercept_

            if self._observations_ >= 32:
                coefficient = float(np.clip(
                    self._numerator_ / max(self._denominator_, 1e-12), 0, 1))

            result = weight * gradient - coefficient * control
            numerator = float(torch.dot(weight * gradient - self._intercept_, control))
            denominator = float(torch.dot(control, control))
            residual = gradient - coefficient * prediction
            moment = float(torch.dot(residual, residual))

            if self._observations_ == 0:
                self._intercept_.copy_(gradient)
            else:
                rate = 0.1 * weight / (1 + float(torch.dot(feature, feature)))
                self._matrix_.addr_(feature, gradient - prediction, alpha = rate)
                self._intercept_.add_(gradient - self._intercept_, alpha = 0.05 * weight)

            self._numerator_ = 0.98 * self._numerator_ + 0.02 * numerator
            self._denominator_ = 0.98 * self._denominator_ + 0.02 * denominator

        if not np.isfinite(moment) or not bool(torch.isfinite(result).all()):
            raise RuntimeError("Nonfinite corrected gradient; stopping this run.")

        if self._observations_ == 0:
            self._moments_[:] = moment
        else:
            self._moments_[group] = 0.9 * self._moments_[group] + 0.1 * moment

        self._observations_ += 1
        return result, coefficient

    def update_features(self, ids: torch.Tensor, values: torch.Tensor):
        difference = values.double() - self._features_[ids].double()
        self._sum_.add_(difference.sum(dim = 0))
        self._features_[ids] = values

# HELPERS ==========================================================================================

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def self_test():
    """# Enumerate a Context-Dependent Objective with a Nonzero Historical Predictor."""
    sampler = Composition(6, 3)
    probability = sampler.probability
    proposal = 0.5 * probability + 0.5 * np.array([0.1, 0.2, 0.7])
    generator = torch.Generator().manual_seed(910)
    features = torch.randn(6, 2, generator = generator)
    matrix = torch.randn(2, 4, generator = generator)
    intercept = torch.randn(4, generator = generator)
    reference, corrected = np.zeros(4), np.zeros(4)

    for batch in combinations(range(6), 3):
        ids = torch.tensor(batch)
        count = sum(index >= 3 for index in batch)
        group = int(sampler._groups_[np.flatnonzero(sampler._counts_ == count)[0]])
        mean = features[ids].mean(dim = 0)
        gradient = torch.cat([mean, mean.square()])

        control = Correction(features.clone(), 4, 3, probability)
        control._matrix_.copy_(matrix)
        control._intercept_.copy_(intercept)
        control._observations_ = 40
        control._numerator_, control._denominator_ = 0.37, 1.0

        value, _ = control.apply(
            gradient, ids, probability[group] / proposal[group], group)

        reference += gradient.double().numpy() / comb(6, 3)
        corrected += value.double().numpy() * proposal[group] / (
            probability[group] * comb(6, 3))

    error = np.linalg.norm(corrected - reference) / np.linalg.norm(reference)

    if error > 5e-6:
        raise AssertionError(f"Expectation check failed: {error}")

    replacement = torch.randn(3, 2, generator = generator)
    control.update_features(torch.tensor([0, 2, 4]), replacement)

    if not torch.allclose(
        control._sum_, control._features_.double().sum(dim = 0),
        atol = 1e-10, rtol = 1e-10
    ):
        raise AssertionError("Feature-table population sum was not preserved.")

    print(
        f"Exact-enumeration correction check passed: relative error {error:.3e}",
        flush = True
    )


@torch.no_grad()
def initialize(model, raw, train, labels, seed, original, args, method, captured, device):
    scores, features, projection, center = None, None, None, None
    label_table = None

    if method in ("label", "context", "adaptive"):
        generator = torch.Generator().manual_seed(seed + 80100)
        sketch = torch.randn(int(labels.max()) + 1, args.label_sketch, generator = generator)
        label_table = (sketch / sqrt(args.label_sketch)).to(device)[
            torch.as_tensor(labels[train], device = device)]
        features = label_table.clone()

    if method in ("importance", "context", "adaptive"):
        model.eval()
        losses, activations = [], []

        for x, y in experiment.make_loader(raw, train, seed, original):
            captured.clear()
            logits = model(x.to(device))

            if method in ("importance", "adaptive"):
                losses.append(
                    cross_entropy(logits, y.to(device), reduction = "none").cpu())

            if method in ("context", "adaptive"):
                activations.append(captured[-1].cpu())

        if losses:
            scores = torch.cat(losses).numpy()

        if activations:
            hidden = torch.cat(activations)
            count = min(2048, len(hidden))
            positions = np.random.default_rng(seed + 80200).choice(
                len(hidden), count, replace = False)
            reference = hidden[positions]
            center = reference.mean(dim = 0)
            _, _, right = torch.linalg.svd(reference - center, full_matrices = False)
            rank = min(args.activation_rank, len(right))
            projection = right[:rank].T.contiguous().to(device)
            center = center.to(device)
            reduced = (hidden.to(device) - center) @ projection
            features = torch.cat([label_table, reduced, reduced.square()], dim = 1)

    return scores, features, label_table, projection, center


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct, count = 0.0, 0, 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += float(cross_entropy(logits, y, reduction = "sum"))
        correct += int(logits.argmax(dim = 1).eq(y).sum())
        count += len(y)

    return total / count, 100 * correct / count


def save_results(rows, traces, output):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "results.csv", index = False)
    pd.DataFrame(traces).to_csv(output / "trace.csv", index = False)
    comparisons = []

    for seed in sorted(frame.seed.unique()):
        selected = frame[frame.seed == seed].set_index("method")

        if "adaptive" not in selected.index:
            continue

        candidate = selected.loc["adaptive"]

        for name in selected.index:
            if name == "adaptive":
                continue

            reference = selected.loc[name]
            comparisons.append(dict(
                seed = seed,
                reference = name,
                accuracy_difference_pp = candidate.accuracy - reference.accuracy,
                loss_gain = reference.loss - candidate.loss,
                charged_time_ratio = candidate.charged_seconds / reference.charged_seconds
            ))

    pd.DataFrame(comparisons).to_csv(output / "contrasts.csv", index = False)

    columns = [
        "accuracy", "loss", "steps", "init_seconds",
        "train_seconds", "charged_seconds", "mean_beta"
    ]
    notes = [
        "BATCH-CONTEXT CONTINUATION PILOT", "",
        frame.groupby("method")[columns].mean().to_string(), "",
        "Charged seconds = method initialization + continuation training; validation is separate.",
        "The existing common training prefix and checkpoint loading are not timed.",
        "All methods share the keyed-augmentation input pipeline.",
        "shuffle_clock uses adaptive's measured charged budget and cosine LR over elapsed time.",
        "Other methods use equal updates and cosine LR over updates; native BN buffers evolve.",
        "Label controls use the reported label sketch, not full class indicators.",
        "This is an exploratory continuation test, not a novelty or SOTA result."
    ]
    (output / "summary.txt").write_text("\n".join(notes))

# CONTINUATION ======================================================================================

def run_method(model, optimizer, state, raw, train, labels, validation, seed, original,
               args, method, output, traces, budget = None):
    device = torch.device(args.device)
    restored = state if device.type == "cuda" else {**state, "cuda_rng": None}
    experiment.restore(model, optimizer, restored)
    base_lr = float(optimizer.param_groups[0]["lr"])
    parameters = [p for p in model.parameters() if p.requires_grad]

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    captured = []
    handle = None

    if method in ("context", "adaptive"):
        handle = model._fc_.register_forward_pre_hook(
            lambda module, values: captured.append(values[0].detach()))

    synchronize(device)
    started = perf_counter()

    scores, features, label_table, projection, center = initialize(
        model, raw, train, labels, seed, original, args, method, captured, device)

    sampler, correction = None, None

    if method not in ("shuffle", "uniform", "shuffle_clock"):
        sampler = Composition(len(train), original.batch_size)
        correction = Correction(
            features, sum(p.numel() for p in parameters),
            original.batch_size, sampler.probability)

    synchronize(device)
    initial_seconds = perf_counter() - started
    matrix_mb = 0 if features is None else (
        features.shape[1] * sum(p.numel() for p in parameters) * 4 / 2**20)

    print(
        f"seed={seed} {method}: initialization={initial_seconds:.2f}s; "
        f"correction matrix={matrix_mb:.1f} MiB",
        flush = True
    )

    rng = np.random.default_rng(seed + 80300)
    pending, position, step = rng.permutation(len(train)), 0, 0
    coefficients = []
    synchronize(device)
    started = perf_counter()

    try:
        while True:
            elapsed = initial_seconds + perf_counter() - started

            if (budget is None and step >= args.steps) or (
                budget is not None and elapsed >= budget
            ):
                break

            progress = step / args.steps if budget is None else elapsed / budget

            for group_parameters in optimizer.param_groups:
                group_parameters["lr"] = base_lr * (1 + cos(pi * min(progress, 1))) / 2

            proposal, group, weight = None, 0, 1.0

            if method in ("shuffle", "shuffle_clock"):
                if position + original.batch_size > len(pending):
                    pending, position = rng.permutation(len(train)), 0

                local = pending[position:position + original.batch_size]
                position += original.batch_size

            elif method in ("importance", "adaptive"):
                if step % args.refresh_every == 0:
                    sampler.refresh(scores)

                proposal = correction.proposal
                local, group, weight = sampler.sample(proposal, rng)

            else:
                local = rng.choice(len(train), original.batch_size, replace = False)

            x, y = experiment.batch_tensors(
                raw, train[local], seed, step + 91000, device)

            captured.clear()
            model.train()
            optimizer.zero_grad(set_to_none = True)
            values = cross_entropy(model(x), y, reduction = "none")

            if scores is not None:
                scores[local] = values.detach().cpu().numpy()

            values.mean().backward()
            beta = 0.0

            if correction is not None:
                ids = torch.as_tensor(local, device = device)
                gradient = torch.cat([p.grad.reshape(-1) for p in parameters])
                corrected, beta = correction.apply(gradient, ids, weight, group)
                offset = 0

                for parameter in parameters:
                    size = parameter.numel()
                    parameter.grad.copy_(
                        corrected[offset:offset + size].view_as(parameter))
                    offset += size

                coefficients.append(beta)

                if method in ("context", "adaptive"):
                    reduced = (captured[-1] - center) @ projection
                    correction.update_features(
                        ids, torch.cat(
                            [label_table[ids], reduced, reduced.square()], dim = 1))

            optimizer.step()
            synchronize(device)
            step += 1

            if step % args.log_every == 0 or (
                budget is None and step == args.steps
            ):
                if not bool(torch.isfinite(values).all()):
                    raise RuntimeError("Nonfinite training loss.")

                trace = dict(
                    seed = seed, method = method, step = step,
                    beta = beta, weight = weight,
                    charged_seconds = initial_seconds + perf_counter() - started
                )

                if proposal is not None:
                    trace.update(
                        q_low = proposal[0],
                        q_middle = proposal[1],
                        q_high = proposal[2]
                    )

                traces.append(trace)
                print(
                    f"seed={seed} {method}: step={step}; beta={beta:.3f}; "
                    f"charged={trace['charged_seconds']:.1f}s",
                    flush = True
                )

        synchronize(device)
        train_seconds = perf_counter() - started
        peak_mb = (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda" else None
        )

        if handle is not None:
            handle.remove()
            handle = None

        captured.clear()
        evaluation_started = perf_counter()
        loss, accuracy = evaluate(model, validation, device)
        synchronize(device)

        return dict(
            seed = seed,
            method = method,
            steps = step,
            images = step * original.batch_size,
            init_forward_images = (
                len(train) if method in ("importance", "context", "adaptive") else 0),
            loss = loss,
            accuracy = accuracy,
            init_seconds = initial_seconds,
            train_seconds = train_seconds,
            charged_seconds = initial_seconds + train_seconds,
            validation_seconds = perf_counter() - evaluation_started,
            budget_seconds = budget,
            peak_cuda_mib = peak_mb,
            correction_matrix_mib = matrix_mb,
            mean_beta = float(np.mean(coefficients)) if coefficients else 0.0
        )

    finally:
        if handle is not None:
            handle.remove()

# ENTRY POINT =======================================================================================

def main():
    parser = ArgumentParser(description = "Batch-context curriculum checkpoint pilot.")
    parser.add_argument("--source", default = "analysis/curriculum_feedback/20261102T130820_269966Z")
    parser.add_argument("--device", default = "cuda", choices = ["cpu", "cuda"])
    parser.add_argument("--seeds", type = int, nargs = "+", default = [1])
    parser.add_argument("--gap", type = int, default = 0)
    parser.add_argument("--steps", type = int, default = 512)
    parser.add_argument("--label-sketch", type = int, default = 8)
    parser.add_argument("--activation-rank", type = int, default = 8)
    parser.add_argument("--refresh-every", type = int, default = 64)
    parser.add_argument("--log-every", type = int, default = 64)
    parser.add_argument("--workers", type = int, default = 2)
    parser.add_argument("--output", default = "analysis/batch_context")
    parser.add_argument("--self-test", action = "store_true")
    parser.add_argument("--smoke", action = "store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    self_test()

    if args.self_test:
        return

    if args.smoke:
        args.seeds, args.steps, args.workers = [1], 4, 0
        args.label_sketch = 2
        args.activation_rank = 2
        args.refresh_every = 2
        args.log_every = 2

    if min(
        args.steps, args.label_sketch, args.activation_rank,
        args.refresh_every, args.log_every
    ) < 1 or args.workers < 0:
        parser.error("Counts must be positive; workers may be zero.")

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seed labels must be distinct.")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")

    if args.device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    source = Path(args.source)

    with open(source / "metadata.json") as handle:
        source_metadata = load(handle)

    output = Path(args.output) / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents = True, exist_ok = False)

    metadata = dict(
        arguments = vars(args),
        source = str(source),
        torch = torch.__version__,
        device = torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        common_prefix_timed = False,
        validation_used_by_policy = False
    )

    with open(output / "metadata.json", "w") as handle:
        dump(metadata, handle, indent = 2)

    print(f"Output: {output}", flush = True)

    raw = SimpleNamespace(
        data = np.random.default_rng(1).integers(
            0, 256, (128, 32, 32, 3), dtype = np.uint8),
        targets = np.repeat(np.arange(4), 32).tolist()
    ) if args.smoke else CIFAR100(
        root = source_metadata["arguments"]["root"],
        train = True,
        download = False
    )

    labels, rows, traces = np.asarray(raw.targets), [], []

    from gradus.registration import NETWORK_REGISTRY

    for seed in args.seeds:
        state = torch.load(
            source / f"checkpoint_seed-{seed}_gap-{args.gap}.pt",
            map_location = "cpu",
            weights_only = True
        )
        original = Namespace(**state["arguments"])

        if bool(original.smoke) != args.smoke:
            raise ValueError("Source checkpoint and --smoke settings disagree.")

        original.device, original.workers = args.device, args.workers

        with np.load(source / f"cohorts_seed-{seed}.npz", allow_pickle = False) as identities:
            train = identities["train_ids"].copy()

        if len(np.unique(train)) != len(train) or train.min() < 0 or train.max() >= len(labels):
            raise ValueError("Training IDs must be unique valid dataset indices.")

        validation_ids = np.setdiff1d(np.arange(len(labels)), train)

        if not len(validation_ids) or len(train) <= 2 * original.batch_size:
            raise ValueError("Need disjoint validation data and more than two training batches.")

        validation = experiment.make_loader(raw, validation_ids, seed, original)
        model = NETWORK_REGISTRY.load_network(
            network_id = "resnet-18",
            input_shape = (3, 32, 32),
            num_classes = len(np.unique(labels))
        ).to(args.device)
        optimizer = SGD(
            model.parameters(), lr = 0.1,
            momentum = 0.9, weight_decay = 5e-4
        )
        methods = np.random.default_rng(seed + 80400).permutation([
            "shuffle", "uniform", "importance", "label", "context", "adaptive"
        ])
        budget = None

        for method in methods:
            row = run_method(
                model, optimizer, state, raw, train, labels, validation,
                seed, original, args, str(method), output, traces
            )
            rows.append(row)

            if method == "adaptive":
                budget = row["charged_seconds"]

            save_results(rows, traces, output)

        rows.append(run_method(
            model, optimizer, state, raw, train, labels, validation,
            seed, original, args, "shuffle_clock", output, traces,
            budget = budget
        ))
        save_results(rows, traces, output)

    print(
        f"Send summary.txt, results.csv, contrasts.csv and metadata.json from {output}",
        flush = True
    )


if __name__ == "__main__":
    main()