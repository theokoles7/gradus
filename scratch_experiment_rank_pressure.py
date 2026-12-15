"""# Meaningful Exposure Scheduling with Cached-Score Candidate Selection.

Requires scratch_experiment_batch_context.py and scratch_curriculum_feedback.py.
This is a mechanism screen, not a novel algorithm or official OrderDP reproduction.
Fresh candidate banks are ranked using cached training scores. All arms use
ordinary, unweighted SGD. The four pressure schedules have equal candidate-slot
budgets and identical update budgets. Unselected candidates need no model forward.
"""

__all__ = ["RankPressure"]

from argparse                   import ArgumentParser, Namespace
from datetime                   import datetime, timezone
from json                       import dump, load
from math                       import cos, pi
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

# EXPOSURE POLICY ==================================================================================

class RankPressure():
    """# Change How Selectively Each Fresh Candidate Bank Is Admitted."""

    def __init__(self,
        size:           int,
        batch_size:     int,
        steps:          int,
        probe_steps:    int,
        mode:           str,
        seed:           int,
        maximum_bank:   int = 4,
        anchor:         float = 0.25
    ):
        self._size_, self._batch_size_, self._seed_ = size, batch_size, seed
        self._mode_, self._maximum_ = mode, maximum_bank * batch_size
        self._anchor_ = max(1, int(round(anchor * batch_size)))
        self._scores_ = np.full(size, np.nan)
        self._seen_ = np.zeros(size, dtype = bool)
        self._prior_, self._examined_ = 0.0, 0
        self._gain_, self._observations_ = 0.0, 0
        self._plan_ = np.full(steps, batch_size, dtype = np.int64)

        if self._maximum_ > size or not 0 < self._anchor_ < batch_size:
            raise ValueError(
                "Need a valid anchor and enough data for the candidate bank.")

        if mode != "uniform":
            length = steps - probe_steps
            progress = (np.arange(length) + 0.5) / length

            if mode == "fixed":
                strength = np.full(length, 0.5)
            elif mode == "strong":
                strength = np.ones(length)
            elif mode == "prune":
                strength = progress
            elif mode == "pace":
                strength = 1 - progress
            elif mode == "cycle":
                strength = (1 - np.cos(2 * pi * progress)) / 2
            else:
                raise ValueError(f"Unknown pressure schedule: {mode}")

            desired = batch_size * (1 + (maximum_bank - 1) * strength)
            counts = np.floor(desired).astype(np.int64)
            target = int(round(float(desired.sum())))
            remainder = target - int(counts.sum())
            order = np.argsort(-(desired - counts), kind = "stable")
            counts[order[:remainder]] += 1
            self._plan_[probe_steps:] = counts

    # PROPERTIES ===================================================================================

    @property
    def candidate_budget(self) -> int:
        return int(self._plan_.sum())

    @property
    def coverage(self) -> float:
        return float(self._seen_.mean())

    # METHODS ======================================================================================

    def select(self, step: int) -> np.ndarray:
        """# Share Candidate Banks Across Policies, with Separate Learned Scores."""
        rng = np.random.default_rng(
            np.random.SeedSequence([self._seed_, 80600, step]))
        bank = rng.choice(self._size_, self._maximum_, replace = False)
        count = int(self._plan_[step])
        self._examined_ += count
        self._gain_ = 0.0

        if count == self._batch_size_:
            return bank[:self._batch_size_]

        cached = self._scores_[bank[:count]]
        scores = np.where(np.isfinite(cached), cached, self._prior_)
        order = np.argsort(
            -scores[self._anchor_:], kind = "stable") + self._anchor_
        positions = np.concatenate([
            np.arange(self._anchor_),
            order[:self._batch_size_ - self._anchor_]
        ])
        self._gain_ = float(
            scores[positions].mean() - scores[:self._batch_size_].mean())

        return bank[positions]

    def observe(self, ids: np.ndarray, scores):
        self._seen_[ids] = True

        if scores is not None:
            if not np.isfinite(scores).all():
                raise RuntimeError("Nonfinite training score.")

            anchor_score = float(scores[:self._anchor_].mean())
            self._prior_ = (
                anchor_score if self._observations_ == 0
                else 0.9 * self._prior_ + 0.1 * anchor_score
            )
            self._scores_[ids] = scores
            self._observations_ += 1

# CHECKS AND OUTPUT ================================================================================

def self_test():
    policies = {
        name: RankPressure(2000, 16, 64, 8, name, 1)
        for name in ("uniform", "fixed", "strong", "prune", "pace", "cycle")
    }
    budgets = [
        policies[name].candidate_budget
        for name in ("fixed", "prune", "pace", "cycle")
    ]

    if len(set(budgets)) != 1 or budgets[0] != 8 * 16 + 56 * 40:
        raise AssertionError("Pressure schedules have unequal candidate budgets.")

    if (
        np.any(np.diff(policies["prune"]._plan_[8:]) < 0)
        or np.any(np.diff(policies["pace"]._plan_[8:]) > 0)
    ):
        raise AssertionError("Monotone schedules have the wrong direction.")

    cycle = policies["cycle"]._plan_[8:]

    if cycle.max() <= cycle[0] or cycle.max() <= cycle[-1]:
        raise AssertionError("The cyclic schedule does not reverse.")

    reference = policies["uniform"].select(0)

    for policy in policies.values():
        if not np.array_equal(policy.select(0), reference):
            raise AssertionError("The common uniform prefix differs.")

        policy._scores_[:] = np.arange(2000)

        for step in range(64):
            ids = policy.select(step)

            if (
                len(ids) != 16
                or len(np.unique(ids)) != 16
                or policy._gain_ < -1e-10
            ):
                raise AssertionError("Invalid ranking or repeated training samples.")

    torch.manual_seed(908)

    for bias in (False, True):
        classifier = torch.nn.Linear(3, 2, bias = bias).double()
        hidden = torch.randn(5, 3, dtype = torch.float64)
        target = torch.tensor([0, 1, 0, 1, 0])
        logits = classifier(hidden)
        error = softmax(logits.detach(), dim = 1)
        error[torch.arange(5), target] -= 1
        predicted = error.norm(dim = 1) * (
            hidden.square().sum(dim = 1) + float(bias)).sqrt()

        for index in range(5):
            loss = cross_entropy(
                logits[index:index + 1], target[index:index + 1])
            gradients = torch.autograd.grad(
                loss, tuple(classifier.parameters()), retain_graph = True)
            actual = torch.cat([
                gradient.flatten() for gradient in gradients
            ]).norm()

            if not torch.allclose(
                predicted[index], actual, atol = 1e-10, rtol = 1e-10
            ):
                raise AssertionError(
                    "Classifier-gradient norm does not match autograd.")

    print(
        "Shared-bank, gradient-norm and exact candidate-budget checks passed.",
        flush = True
    )


def save_results(rows, traces, output):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "results.csv", index = False)
    pd.DataFrame(traces).to_csv(output / "trace.csv", index = False)
    contrasts = []

    for seed in sorted(frame.seed.unique()):
        selected = frame[frame.seed == seed].set_index("method")

        if "cycle" not in selected.index:
            continue

        candidate = selected.loc["cycle"]

        for name in selected.index:
            if name != "cycle":
                control = selected.loc[name]
                contrasts.append(dict(
                    seed = seed,
                    reference = name,
                    accuracy_difference_pp = candidate.accuracy - control.accuracy,
                    loss_gain = control.loss - candidate.loss,
                    charged_time_ratio = (
                        candidate.charged_seconds / control.charged_seconds)
                ))

    pd.DataFrame(contrasts).to_csv(output / "contrasts.csv", index = False)

    columns = [
        "accuracy", "loss", "steps", "charged_seconds",
        "candidate_slots", "coverage"
    ]
    notes = [
        "RANK-PRESSURE SCHEDULE SCREEN", "",
        frame.groupby("method")[columns].mean().to_string(), "",
        "All training uses native, unweighted SGD and the same checkpoint prefix.",
        "Prune increases filtering; pace relaxes it; cycle filters then relaxes.",
        "Prune/pace/cycle match fixed's candidate-slot budget.",
        "Strong is the constant maximum-bank control.",
        "All fixed-update arms train on the same image count.",
        "Keep fraction refers to the candidate bank, not the whole dataset.",
        "gradnorm is the classifier-gradient norm, not the full-network norm.",
        "A quarter of each training batch is a uniform anchor.",
        "Initialization and continuation are charged; validation and prefix are separate.",
        "shuffle_clock receives cycle's charged time and cosine LR over elapsed time.",
        "These are known-method controls and a headroom test, not a novelty claim."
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

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    previous.synchronize(device)
    started = perf_counter()

    policy = None if method in ("shuffle", "shuffle_clock") else RankPressure(
        len(train), original.batch_size, args.steps,
        args.probe_steps, method, seed, args.maximum_bank, args.anchor
    )
    captured, handle = [], None

    if (
        policy is not None
        and method != "uniform"
        and args.metric == "gradnorm"
    ):
        handle = model._fc_.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[0].detach()))

    rng = np.random.default_rng(seed + 80300)
    pending, position, step = rng.permutation(len(train)), 0, 0
    seen = np.zeros(len(train), dtype = bool)
    previous.synchronize(device)
    initial_seconds = perf_counter() - started
    started = perf_counter()

    while True:
        elapsed = initial_seconds + perf_counter() - started

        if (budget is None and step >= args.steps) or (
            budget is not None and elapsed >= budget
        ):
            break

        progress = step / args.steps if budget is None else elapsed / budget

        for group in optimizer.param_groups:
            group["lr"] = base_lr * (1 + cos(pi * min(progress, 1))) / 2

        if policy is None:
            if position + original.batch_size > len(pending):
                pending, position = rng.permutation(len(train)), 0

            local = pending[position:position + original.batch_size]
            position += original.batch_size

        else:
            local = policy.select(step)

        x, y = experiment.batch_tensors(
            raw, train[local], seed, step + 91000, device)

        captured.clear()
        model.train()
        optimizer.zero_grad(set_to_none = True)
        logits = model(x)
        values = cross_entropy(logits, y, reduction = "none")
        values.mean().backward()
        optimizer.step()
        seen[local] = True

        if policy is not None:
            scores = None

            if method != "uniform":
                if args.metric == "loss":
                    scores = values.detach().cpu().numpy()
                else:
                    error = softmax(logits.detach(), dim = 1)
                    error[torch.arange(len(y), device = device), y] -= 1
                    feature_norm = (
                        captured[-1].square().sum(dim = 1)
                        + float(model._fc_.bias is not None)
                    ).sqrt()
                    scores = (error.norm(dim = 1) * feature_norm).cpu().numpy()

            policy.observe(local, scores)

        previous.synchronize(device)
        step += 1

        if step % args.log_every == 0 or (
            budget is None and step == args.steps
        ):
            trace = dict(
                seed = seed,
                method = method,
                step = step,
                coverage = float(seen.mean()),
                charged_seconds = initial_seconds + perf_counter() - started
            )

            if policy is not None:
                count = int(policy._plan_[step - 1])
                trace.update(
                    bank_size = count,
                    keep_fraction = original.batch_size / count,
                    cached_score_advantage = policy._gain_,
                    candidate_slots = policy._examined_
                )

            traces.append(trace)
            print(
                f"seed={seed} {method}: step={step}; "
                f"keep={trace.get('keep_fraction', 1):.3f}; "
                f"charged={trace['charged_seconds']:.1f}s",
                flush = True
            )

    previous.synchronize(device)
    train_seconds = perf_counter() - started

    if policy is not None and policy._examined_ != policy.candidate_budget:
        raise AssertionError(
            "Observed candidate-slot budget does not match the declared plan.")

    peak = (
        torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda" else None
    )

    if handle is not None:
        handle.remove()

    captured.clear()
    evaluation_started = perf_counter()
    loss, accuracy = previous.evaluate(model, validation, device)
    previous.synchronize(device)

    return dict(
        seed = seed,
        method = method,
        steps = step,
        images = step * original.batch_size,
        accuracy = accuracy,
        loss = loss,
        init_seconds = initial_seconds,
        train_seconds = train_seconds,
        charged_seconds = initial_seconds + train_seconds,
        validation_seconds = perf_counter() - evaluation_started,
        budget_seconds = budget,
        candidate_slots = policy._examined_ if policy is not None else 0,
        coverage = float(seen.mean()),
        peak_cuda_mib = peak,
        init_forward_images = 0
    )

# ENTRY POINT =======================================================================================

def main():
    parser = ArgumentParser(
        description = "Rank-pressure pacing/pruning/cycle headroom screen.")
    parser.add_argument("--source", default = "analysis/curriculum_feedback/20261102T130820_269966Z")
    parser.add_argument("--device", default = "cuda", choices = ["cpu", "cuda"])
    parser.add_argument("--seeds", type = int, nargs = "+", default = [1])
    parser.add_argument("--gap", type = int, default = 0)
    parser.add_argument("--steps", type = int, default = 512)
    parser.add_argument("--probe-steps", type = int, default = 64)
    parser.add_argument("--maximum-bank", type = int, default = 4)
    parser.add_argument("--anchor", type = float, default = 0.25)
    parser.add_argument(
        "--metric", default = "gradnorm", choices = ["gradnorm", "loss"],
        help = "gradnorm is the classifier-gradient norm."
    )
    parser.add_argument("--log-every", type = int, default = 64)
    parser.add_argument("--workers", type = int, default = 2)
    parser.add_argument("--output", default = "analysis/rank_pressure")
    parser.add_argument("--self-test", action = "store_true")
    parser.add_argument("--smoke", action = "store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    self_test()

    if args.self_test:
        return

    if args.smoke:
        args.seeds, args.steps = [1], 8
        args.probe_steps, args.log_every, args.workers = 2, 2, 0

    if (
        args.steps <= args.probe_steps + 2
        or args.probe_steps < 0
        or args.maximum_bank < 2
        or not 0 < args.anchor < 1
    ):
        parser.error(
            "Use a nontrivial schedule, maximum-bank>=2 and 0<anchor<1.")

    if (
        args.log_every < 1
        or args.workers < 0
        or len(set(args.seeds)) != len(args.seeds)
        or min(args.seeds) < 0
    ):
        parser.error("Invalid log interval, workers or seed labels.")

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
            source = str(source),
            torch = torch.__version__,
            device = torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
            native_unweighted_sgd = True,
            validation_used_by_policy = False,
            common_prefix_timed = False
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

        if (
            not len(validation_ids)
            or len(train) < args.maximum_bank * original.batch_size
        ):
            raise ValueError(
                "Need a disjoint holdout and enough samples for the candidate bank.")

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
        methods = np.random.default_rng(seed + 80700).permutation([
            "shuffle", "uniform", "fixed", "strong", "prune", "pace", "cycle"
        ])

        for method in methods:
            row = run(
                model, optimizer, state, raw, train, validation,
                seed, original, args, str(method), traces
            )
            rows.append(row)

            if method == "cycle":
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