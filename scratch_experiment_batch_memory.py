"""# Batch-Context Curriculum with Factorized Classifier-Gradient Memory.

Requires scratch_experiment_batch_context.py and scratch_curriculum_feedback.py.
No initial scoring pass or fitted full-network gradient predictor. The memory
control is SAGA-style; only an advantage beyond that control would support the
adaptive curriculum. Native BatchNorm buffers evolve. This is a research pilot.
"""

__all__ = ["Allocation", "HeadMemory"]

from argparse                   import ArgumentParser, Namespace
from datetime                   import datetime, timezone
from itertools                  import combinations
from json                       import dump, load
from math                       import comb, cos, pi
from pathlib                    import Path
from time                       import perf_counter
from types                      import SimpleNamespace

import numpy                    as np
import pandas                   as pd
import torch
from torch.nn.functional        import cross_entropy, softmax
from torch.optim                import SGD
from torchvision.datasets       import CIFAR100

import scratch_experiment_batch_context as previous

experiment = previous.experiment

# FACTORIZED GRADIENT MEMORY =======================================================================

class HeadMemory():
    """# Cache Gradient Factors; Integrate Their Mean over the Training Set."""

    def __init__(self,
        size:       int,
        features:   int,
        classes:    int,
        device:     torch.device,
        dtype:      torch.dtype = torch.float32
    ):
        self._features_ = torch.zeros(size, features, device = device, dtype = dtype)
        self._errors_ = torch.zeros(size, classes, device = device, dtype = dtype)
        self._weight_sum_ = torch.zeros(
            classes, features, device = device, dtype = torch.float64)
        self._bias_sum_ = torch.zeros(classes, device = device, dtype = torch.float64)
        self._seen_ = torch.zeros(size, device = device, dtype = torch.bool)
        self._numerator_, self._denominator_, self._observations_ = 0.0, 0.0, 0

    # PROPERTIES ===================================================================================

    @property
    def coverage(self) -> float:
        return float(self._seen_.float().mean())

    @property
    def memory_mib(self) -> float:
        values = (
            self._features_, self._errors_,
            self._weight_sum_, self._bias_sum_, self._seen_
        )
        return sum(value.numel() * value.element_size() for value in values) / 2**20

    # METHODS ======================================================================================

    def estimate(self, gradient_weight, gradient_bias, ids, weight):
        """# Use Historical Factors Before Updating Them with This Batch."""
        dtype = gradient_weight.dtype
        cached_weight = self._errors_[ids].T @ self._features_[ids] / len(ids)
        cached_bias = self._errors_[ids].mean(dim = 0)
        mean_weight = (self._weight_sum_ / len(self._seen_)).to(dtype)
        mean_bias = (self._bias_sum_ / len(self._seen_)).to(dtype)
        control_weight = weight * cached_weight - mean_weight
        control_bias = weight * cached_bias - mean_bias

        beta = 0.0 if self._observations_ < 32 else float(np.clip(
            self._numerator_ / max(self._denominator_, 1e-12), 0, 1))

        result_weight = weight * gradient_weight - beta * control_weight
        result_bias = weight * gradient_bias - beta * control_bias

        numerator = float(
            ((weight * gradient_weight - mean_weight) * control_weight).sum() +
            ((weight * gradient_bias - mean_bias) * control_bias).sum()
        )
        denominator = float(
            control_weight.square().sum() + control_bias.square().sum()
        )
        residual = float(
            (gradient_weight - beta * cached_weight).square().sum() +
            (gradient_bias - beta * cached_bias).square().sum()
        )

        if (
            not np.isfinite(residual)
            or not bool(torch.isfinite(result_weight).all())
            or not bool(torch.isfinite(result_bias).all())
        ):
            raise RuntimeError("Nonfinite classifier correction.")

        return result_weight, result_bias, beta, (numerator, denominator, residual)

    def observe(self, ids, features, errors, statistics):
        old_features = self._features_[ids].double()
        old_errors = self._errors_[ids].double()
        new_features, new_errors = features.double(), errors.double()

        self._weight_sum_.add_(
            new_errors.T @ new_features - old_errors.T @ old_features)
        self._bias_sum_.add_((new_errors - old_errors).sum(dim = 0))
        self._features_[ids], self._errors_[ids] = features, errors
        self._seen_[ids] = True

        numerator, denominator, _ = statistics
        self._numerator_ = 0.98 * self._numerator_ + 0.02 * numerator
        self._denominator_ = 0.98 * self._denominator_ + 0.02 * denominator
        self._observations_ += 1

# CONSERVATIVE ALLOCATION ===========================================================================

class Allocation():
    """# Shrink Noisy Residual-Moment Contrasts toward Uniform Batch Sampling.

    This is an empirical safeguard, not a confidence bound under neural drift.
    """

    def __init__(self, probability: np.ndarray):
        self._probability_ = probability
        self._mean_ = np.ones(3)
        self._variance_ = np.zeros(3)
        self._counts_ = np.zeros(3)

    @property
    def proposal(self) -> np.ndarray:
        optimal = self._probability_ * np.sqrt(np.maximum(self._mean_, 1e-30))
        optimal /= optimal.sum()
        return self._probability_ + 0.5 * self.strength * (
            optimal - self._probability_)

    @property
    def strength(self) -> float:
        if min(self._counts_) < 32:
            return 0.0

        average = self._probability_ @ self._mean_
        signal = self._probability_ @ np.square(self._mean_ - average)
        noise = self._probability_ @ (
            self._variance_ / np.minimum(self._counts_, 19))

        if signal <= noise or signal <= 1e-12 * max(average * average, 1e-30):
            return 0.0

        return float(np.clip(1 - noise / max(signal, 1e-30), 0, 1))

    def observe(self, group: int, value: float):
        if not np.isfinite(value):
            raise RuntimeError("Nonfinite residual moment.")

        if self._counts_[group] == 0:
            self._mean_[group] = value
        else:
            difference = value - self._mean_[group]
            self._mean_[group] += 0.1 * difference
            self._variance_[group] = 0.9 * (
                self._variance_[group] + 0.1 * difference * difference)

        self._counts_[group] += 1

# CHECKS AND OUTPUT ================================================================================

def self_test():
    """# Enumerate BatchNorm Gradients with Nonzero Factorized Memory."""
    torch.manual_seed(812)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 4),
        torch.nn.BatchNorm1d(4, track_running_stats = False),
        torch.nn.Tanh(),
        torch.nn.Linear(4, 2)
    ).double().train()

    x = torch.randn(6, 3, dtype = torch.float64)
    y = torch.tensor([0, 1, 1, 0, 1, 0])
    memory = HeadMemory(6, 4, 2, torch.device("cpu"), torch.float64)
    memory.observe(
        torch.arange(6),
        torch.randn(6, 4, dtype = torch.float64),
        torch.randn(6, 2, dtype = torch.float64),
        (0, 0, 0)
    )
    memory._observations_ = 40
    memory._numerator_, memory._denominator_ = 0.6, 1.0

    sampler = previous.Composition(6, 3)
    p = sampler.probability
    q = 0.5 * p + 0.5 * np.array([0.2, 0.3, 0.5])
    target, corrected = [], []

    for batch in combinations(range(6), 3):
        ids = torch.tensor(batch)
        count = sum(index >= 3 for index in batch)
        group = int(
            sampler._groups_[np.flatnonzero(sampler._counts_ == count)[0]])
        weight = p[group] / q[group]

        model.zero_grad(set_to_none = True)
        cross_entropy(model(x[ids]), y[ids]).backward()

        target.append(torch.cat([
            parameter.grad.flatten() for parameter in model.parameters()
        ]) / comb(6, 3))

        gw, gb, _, _ = memory.estimate(
            model[-1].weight.grad, model[-1].bias.grad, ids, weight)

        for parameter in model.parameters():
            parameter.grad.mul_(weight)

        model[-1].weight.grad.copy_(gw)
        model[-1].bias.grad.copy_(gb)
        corrected.append(torch.cat([
            parameter.grad.flatten() for parameter in model.parameters()
        ]) * q[group] / (p[group] * comb(6, 3)))

    target = torch.stack(target).sum(dim = 0)
    corrected = torch.stack(corrected).sum(dim = 0)
    error = float((target - corrected).norm() / target.norm())

    if error > 1e-10:
        raise AssertionError(f"Gradient expectation check failed: {error}")

    memory.observe(
        torch.tensor([0, 2]),
        torch.randn(2, 4, dtype = torch.float64),
        torch.randn(2, 2, dtype = torch.float64),
        (0, 0, 0)
    )

    if (
        not torch.allclose(
            memory._weight_sum_, memory._errors_.T @ memory._features_,
            atol = 1e-10)
        or not torch.allclose(
            memory._bias_sum_, memory._errors_.sum(dim = 0),
            atol = 1e-10)
    ):
        raise AssertionError("Memory sum is inconsistent.")

    allocation = Allocation(p)

    for _ in range(40):
        for group in range(3):
            allocation.observe(group, 1.0)

    if allocation.strength != 0 or not np.allclose(allocation.proposal, p):
        raise AssertionError("Identical moments should retain uniform sampling.")

    allocation._mean_ = np.array([1.0, 4.0, 9.0])

    if (
        not np.isclose(allocation.proposal.sum(), 1)
        or np.any(allocation.proposal < 0.5 * p)
    ):
        raise AssertionError("Proposal floor or normalization failed.")

    print(
        f"BatchNorm expectation and memory checks passed: relative error {error:.3e}",
        flush = True
    )


def save_results(rows, traces, output):
    previous.save_results(rows, traces, output)
    frame = pd.DataFrame(rows)
    columns = [
        "accuracy", "loss", "steps", "init_seconds", "train_seconds",
        "charged_seconds", "mean_beta", "mean_strength", "mean_q_l1"
    ]
    notes = [
        "FACTORIZED BATCH-MEMORY PILOT", "",
        frame.groupby("method")[columns].mean().to_string(), "",
        "All methods start from the same saved checkpoint. Existing prefix is not timed.",
        "No initial scoring pass. Initialization and training are charged; validation is separate.",
        "memory is a SAGA-style classifier-memory control, not a novelty claim.",
        "adaptive must improve beyond memory and the time-budgeted shuffled reference.",
        "Allocation shrinkage is empirical; zero strength means no nonuniform curriculum.",
        "Check mean_q_l1: near zero means the policy remains near uniform.",
        "Native BN buffers evolve. This is a short exploratory continuation, not SOTA."
    ]
    (output / "summary.txt").write_text("\n".join(notes))

# CONTINUATION ======================================================================================

def run(model, optimizer, state, raw, train, validation, seed, original,
        args, method, traces, budget = None):
    device = torch.device(args.device)
    experiment.restore(
        model, optimizer,
        state if device.type == "cuda" else {**state, "cuda_rng": None}
    )
    base_lr = float(optimizer.param_groups[0]["lr"])
    parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]

    if model._fc_.bias is None:
        raise ValueError("This pilot expects a linear classifier with bias.")

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    previous.synchronize(device)
    started = perf_counter()
    captured, memory, sampler, controller, handle = [], None, None, None, None
    scores = np.full(len(train), np.nan)
    priority = np.random.default_rng(seed + 80500).random(len(train))

    if method in ("memory", "adaptive"):
        memory = HeadMemory(
            len(train), model._fc_.weight.shape[1],
            model._fc_.weight.shape[0], device
        )
        handle = model._fc_.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[0].detach()))

    if method == "adaptive":
        sampler = previous.Composition(len(train), original.batch_size)
        controller = Allocation(sampler.probability)

    previous.synchronize(device)
    initial_seconds = perf_counter() - started
    memory_mib = memory.memory_mib if memory is not None else 0.0

    print(
        f"seed={seed} {method}: initialization={initial_seconds:.2f}s; "
        f"memory={memory_mib:.1f} MiB",
        flush = True
    )

    rng = np.random.default_rng(seed + 80300)
    pending, position, step = rng.permutation(len(train)), 0, 0
    betas, strengths, distances = [], [], []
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
                group_parameters["lr"] = (
                    base_lr * (1 + cos(pi * min(progress, 1))) / 2)

            weight, group, strength, distance, proposal = 1.0, 0, 0.0, 0.0, None

            if method == "adaptive":
                if step % 64 == 0:
                    observed = np.isfinite(scores)
                    fill = float(scores[observed].mean()) if observed.any() else 0.0
                    order = np.lexsort((priority, np.where(observed, scores, fill)))

                    # Match the hard-set size assumed by the hypergeometric law.
                    sampler._easy_ = order[:-sampler._hard_size_]
                    sampler._hard_ = order[-sampler._hard_size_:]
                    hard_mask = np.zeros(len(train), dtype = bool)
                    hard_mask[sampler._hard_] = True

                strength = controller.strength
                proposal = controller.proposal
                distance = float(np.abs(proposal - sampler.probability).sum())

                if strength > 0:
                    local, group, weight = sampler.sample(proposal, rng)
                else:
                    local = rng.choice(
                        len(train), original.batch_size, replace = False)
                    count = int(hard_mask[local].sum())
                    group = int(sampler._groups_[
                        np.flatnonzero(sampler._counts_ == count)[0]])

            elif method in ("shuffle", "shuffle_clock"):
                if position + original.batch_size > len(pending):
                    pending, position = rng.permutation(len(train)), 0

                local = pending[position:position + original.batch_size]
                position += original.batch_size

            else:
                local = rng.choice(
                    len(train), original.batch_size, replace = False)

            x, y = experiment.batch_tensors(
                raw, train[local], seed, step + 91000, device)

            captured.clear()
            model.train()
            optimizer.zero_grad(set_to_none = True)
            logits = model(x)
            values = cross_entropy(logits, y, reduction = "none")
            values.mean().backward()
            beta = 0.0

            if memory is not None:
                ids = torch.as_tensor(local, device = device)
                gw, gb = model._fc_.weight.grad, model._fc_.bias.grad
                result_weight, result_bias, beta, statistics = memory.estimate(
                    gw, gb, ids, weight)

                if controller is not None:
                    total = float(torch.stack(
                        torch._foreach_norm([p.grad for p in parameters])
                    ).square().sum())
                    head = float(gw.square().sum() + gb.square().sum())
                    controller.observe(
                        group, max(0, total - head) + statistics[2])
                    scores[local] = values.detach().cpu().numpy()

                if weight != 1.0:
                    for parameter in parameters:
                        parameter.grad.mul_(weight)

                model._fc_.weight.grad.copy_(result_weight)
                model._fc_.bias.grad.copy_(result_bias)
                errors = softmax(logits.detach(), dim = 1)
                errors[torch.arange(len(y), device = device), y] -= 1
                memory.observe(ids, captured[-1], errors, statistics)
                betas.append(beta)
                strengths.append(strength)
                distances.append(distance)

            optimizer.step()
            previous.synchronize(device)
            step += 1

            if step % args.log_every == 0 or (
                budget is None and step == args.steps
            ):
                trace = dict(
                    seed = seed,
                    method = method,
                    step = step,
                    beta = beta,
                    strength = strength,
                    q_l1 = distance,
                    coverage = memory.coverage if memory is not None else 0.0,
                    charged_seconds = initial_seconds + perf_counter() - started
                )
                traces.append(trace)

                if proposal is not None:
                    trace.update(
                        q_low = proposal[0],
                        q_middle = proposal[1],
                        q_high = proposal[2]
                    )

                print(
                    f"seed={seed} {method}: step={step}; beta={beta:.3f}; "
                    f"allocation={strength:.3f}; "
                    f"charged={trace['charged_seconds']:.1f}s",
                    flush = True
                )

        previous.synchronize(device)
        train_seconds = perf_counter() - started
        peak = (
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda" else None
        )

        if handle is not None:
            handle.remove()
            handle = None

        captured.clear()
        evaluation_started = perf_counter()
        loss, accuracy = previous.evaluate(model, validation, device)
        previous.synchronize(device)

        return dict(
            seed = seed,
            method = method,
            steps = step,
            images = step * original.batch_size,
            init_forward_images = 0,
            accuracy = accuracy,
            loss = loss,
            init_seconds = initial_seconds,
            train_seconds = train_seconds,
            charged_seconds = initial_seconds + train_seconds,
            validation_seconds = perf_counter() - evaluation_started,
            budget_seconds = budget,
            peak_cuda_mib = peak,
            mean_beta = float(np.mean(betas)) if betas else 0.0,
            memory_mib = memory_mib,
            mean_q_l1 = float(np.mean(distances)) if distances else 0.0,
            mean_strength = float(np.mean(strengths)) if strengths else 0.0
        )

    finally:
        if handle is not None:
            handle.remove()

# ENTRY POINT =======================================================================================

def main():
    parser = ArgumentParser(
        description = "Factorized classifier-memory curriculum pilot.")
    parser.add_argument("--source", default = "analysis/curriculum_feedback/20261102T130820_269966Z")
    parser.add_argument("--device", default = "cuda", choices = ["cpu", "cuda"])
    parser.add_argument("--seeds", type = int, nargs = "+", default = [1])
    parser.add_argument("--gap", type = int, default = 0)
    parser.add_argument("--steps", type = int, default = 512)
    parser.add_argument("--log-every", type = int, default = 64)
    parser.add_argument("--workers", type = int, default = 2)
    parser.add_argument("--output", default = "analysis/batch_memory")
    parser.add_argument("--self-test", action = "store_true")
    parser.add_argument("--smoke", action = "store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    self_test()

    if args.self_test:
        return

    if args.smoke:
        args.seeds, args.steps, args.log_every, args.workers = [1], 4, 2, 0

    if (
        min(args.steps, args.log_every) < 1
        or args.workers < 0
        or len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Use positive counts, nonnegative workers and distinct seeds.")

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

    raw = SimpleNamespace(
        data = np.random.default_rng(1).integers(
            0, 256, (128, 32, 32, 3), dtype = np.uint8),
        targets = np.repeat(np.arange(4), 32).tolist()
    ) if args.smoke else CIFAR100(
        root = source_metadata["arguments"]["root"],
        train = True,
        download = False
    )

    output = Path(args.output) / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ")
    output.mkdir(parents = True, exist_ok = False)

    with open(output / "metadata.json", "w") as handle:
        dump(dict(
            arguments = vars(args),
            torch = torch.__version__,
            source = str(source),
            common_prefix_timed = False,
            validation_used_by_policy = False,
            device = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"
        ), handle, indent = 2)

    print(f"Output: {output}", flush = True)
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
            raise ValueError("Checkpoint and smoke settings disagree.")

        original.device, original.workers = args.device, args.workers

        with np.load(source / f"cohorts_seed-{seed}.npz", allow_pickle = False) as identities:
            train = identities["train_ids"].copy()

        if (
            len(np.unique(train)) != len(train)
            or train.min() < 0
            or train.max() >= len(labels)
        ):
            raise ValueError("Invalid training IDs.")

        validation_ids = np.setdiff1d(np.arange(len(labels)), train)

        if not len(validation_ids) or len(train) <= 2 * original.batch_size:
            raise ValueError(
                "Need disjoint validation data and more than two training batches.")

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
        budget = None

        for method in np.random.default_rng(seed + 80400).permutation([
            "shuffle", "uniform", "memory", "adaptive"
        ]):
            row = run(
                model, optimizer, state, raw, train, validation,
                seed, original, args, str(method), traces
            )
            rows.append(row)

            if method == "adaptive":
                budget = row["charged_seconds"]

            save_results(rows, traces, output)

        rows.append(run(
            model, optimizer, state, raw, train, validation,
            seed, original, args, "shuffle_clock", traces,
            budget = budget
        ))
        save_results(rows, traces, output)

    print(
        f"Send summary.txt, results.csv, contrasts.csv, trace.csv and metadata.json from {output}",
        flush = True
    )


if __name__ == "__main__":
    main()