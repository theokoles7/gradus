"""# Coupled Counterfactual Curriculum Evaluation

Compare shared-example coupling with gradient-proxy residual coupling.

Both preserve each arm's class-matched sampling law. This benchmarks an estimator
component, not a finished curriculum controller.
"""

from argparse                   import ArgumentParser, Namespace
from datetime                   import datetime, timezone
from json                       import dump, load
from pathlib                    import Path
from time                       import perf_counter
from types                      import SimpleNamespace

import numpy                    as np
import pandas                   as pd
import torch
from torch.nn.functional        import cross_entropy, softmax
from torchvision.datasets       import CIFAR100

import scratch_curriculum_headroom as helpers
import scratch_experiment_reversal_response as previous

experiment = helpers.experiment

# COUPLING =========================================================================================

class QuantileCoupling():
    """# Preserve Shared Examples and Couple Residual Candidate Banks."""

    def __init__(self,
        candidates: int
    ):
        """# Instantiate Coupling.

        ## Args:
            * candidates (int): Number of candidates within each residual bank.
        """
        # Validate candidate count.
        if type(candidates) is not int or candidates < 2:
            raise ValueError("At least two candidates are required")

        # Define properties.
        self._candidates_: int = candidates

    # METHODS ======================================================================================

    def select(self, left, right, scores, rng):
        """# Select a Shared Uniform Rank from Independently Sorted Banks."""
        left_order = np.argsort(
            scores[left].mean(axis = 1),
            kind = "stable"
        )

        right_order = np.argsort(
            scores[right].mean(axis = 1),
            kind = "stable"
        )

        rank = int(rng.integers(self._candidates_))

        return left[left_order[rank]], right[right_order[rank]]

    def streams(self, common, active, train, labels, scores, seed):
        """# Preserve Maximal Overlap and Couple Only Replacement Examples."""
        rng = np.random.default_rng(seed)
        inactive = np.setdiff1d(train, active)
        active_set = set(active)

        groups = {
            name: {
                label: pool[labels[pool] == label]
                for label in np.unique(labels[train])
            }
            for name, pool in (
                ("hold", active),
                ("expand", inactive)
            )
        }

        result = {"hold": [], "expand": []}

        for hold_ids, expand_ids in zip(
            common["hold"],
            common["expand"]
        ):
            target = labels[hold_ids]
            core = np.intersect1d(hold_ids, expand_ids)

            if set(core) != set(expand_ids).intersection(active_set):
                raise ValueError(
                    "Reference streams must preserve every shared active example"
                )

            banks = {
                name: np.empty(
                    (self._candidates_, len(target)),
                    dtype = np.int64
                )
                for name in groups
            }

            for label in np.unique(target):
                positions = np.flatnonzero(target == label)
                shared = rng.permutation(core[labels[core] == label])

                shared_positions = rng.choice(
                    positions,
                    len(shared),
                    replace = False
                )

                residual_positions = np.setdiff1d(
                    positions,
                    shared_positions
                )

                for name in groups:
                    banks[name][:, shared_positions] = shared
                    eligible = np.setdiff1d(groups[name][label], shared)

                    for candidate in range(self._candidates_):
                        banks[name][candidate, residual_positions] = rng.choice(
                            eligible,
                            len(residual_positions),
                            replace = False
                        )

            left, right = self.select(
                banks["hold"],
                banks["expand"],
                scores,
                rng
            )

            result["hold"].append(left)
            result["expand"].append(right)

        return {
            name: np.stack(values)
            for name, values in result.items()
        }

# REFERENCE PROJECTION =============================================================================

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def proxy_scores(
    model, raw, train, validation, calibration,
    original, seed, device, cost
):
    """# Cache Last-Layer Gradient Alignment on Fixed Unaugmented Views."""
    helpers.recalibrate(model, calibration, device, cost)

    model.eval()
    model.zero_grad(set_to_none = True)

    for x, y in validation:
        x, y = x.to(device), y.to(device)

        (
            cross_entropy(model(x), y, reduction = "sum")
            / len(validation.dataset)
        ).backward()

        cost["proxy_backward_images"] += len(y)

    weight = model._fc_.weight.grad.detach().clone()

    bias = (
        model._fc_.bias.grad.detach().clone()
        if model._fc_.bias is not None
        else None
    )

    scores = np.full(
        len(raw.targets),
        np.nan,
        dtype = np.float64
    )

    position = 0

    with torch.no_grad():
        for x, y in experiment.make_loader(raw, train, seed, original):
            x, y = x.to(device), y.to(device)

            logits, activations = model(x, return_activations = True)
            features = activations[-1].mean(dim = (2, 3))

            if features.shape[1] != weight.shape[1]:
                raise ValueError(
                    "Reference features do not match the classifier input"
                )

            error = softmax(logits, dim = 1)
            error[torch.arange(len(y), device = device), y] -= 1

            projected = features @ weight.T

            if bias is not None:
                projected += bias

            values = (error * projected).sum(dim = 1).cpu().numpy()

            scores[train[position:position + len(y)]] = values
            position += len(y)

            cost["proxy_forward_images"] += len(y)

    if not np.isfinite(scores[train]).all():
        raise RuntimeError("Incomplete or nonfinite gradient proxy")

    model.zero_grad(set_to_none = True)

    return scores

# REPORTING ========================================================================================

def report(rows, output):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "results.csv", index = False)

    keys = ["seed", "gap", "repeat", "method", "horizon"]

    left = frame[frame.arm == "hold"]
    right = frame[frame.arm == "expand"]

    paired = left.merge(
        right,
        on =       keys,
        suffixes = ("_hold", "_expand"),
        validate = "one_to_one"
    )

    for panel in ("A", "B"):
        paired[f"gain_{panel}"] = (
            paired[f"{panel}_hold"] - paired[f"{panel}_expand"]
        )

    paired.to_csv(output / "paired_effects.csv", index = False)

    summary = paired.groupby(
        ["seed", "gap", "method", "horizon"]
    )[["gain_A", "gain_B"]].agg(["mean", "std", "var", "count"])

    lines = [
        "COUPLED CURRICULUM ESTIMATOR",
        "",
        summary.to_string(),
        "",
        "Positive gain: expansion has lower CE than hold.",
        "Compare effect variance and total cost, not the best single trajectory.",
        "Methods have the same marginal sampling laws; finite-trial means can differ.",
        "A supplies the gradient proxy; B is the evaluation panel.",
        "Panels may have been used in previous experiments.",
        "Cached head alignment is not an exact multistep or train-BN gradient.",
        "Repeats estimate conditional rollout variability, not independent training seeds.",
        "Charge proxy construction and all shadow training to the estimator.",
        "This is not yet a trained controller, novelty result, or speedup claim."
    ]

    (output / "summary.txt").write_text("\n".join(lines))

# BENCHMARK ========================================================================================

def run(raw, source, seed, gap, args, output, rows):
    from gradus.registration import NETWORK_REGISTRY

    device = torch.device(args.device)

    state = torch.load(
        source / f"checkpoint_seed-{seed}_gap-{gap}.pt",
        map_location = "cpu",
        weights_only = True
    )

    original = Namespace(**state["arguments"])
    original.device = args.device

    if bool(original.smoke) != args.smoke:
        raise ValueError("Source and smoke settings disagree")

    with np.load(
        source / f"cohorts_seed-{seed}.npz",
        allow_pickle = False
    ) as data:
        train, active, used = [
            data[name].copy()
            for name in ("train_ids", "active_ids", "validation_ids")
        ]

    labels = np.asarray(raw.targets)

    panels = helpers.build_panels(raw, train, used, seed, args)

    loaders = {
        name: experiment.make_loader(raw, ids, seed, original)
        for name, ids in panels.items()
    }

    rng = np.random.default_rng(seed + 61000)

    ids = rng.permutation(
        experiment.stratified_subset(
            train,
            labels,
            args.calibration_images,
            rng
        )
    )

    ids = ids[
        :len(ids) // original.batch_size * original.batch_size
    ]

    if not len(ids):
        raise ValueError("Calibration needs a full batch")

    calibration = experiment.DataLoader(
        experiment.Images(raw, ids, seed),
        batch_size =  original.batch_size,
        shuffle =     False,
        num_workers = original.workers,
        generator =   torch.Generator().manual_seed(seed + 64000)
    )

    model = NETWORK_REGISTRY.load_network(
        network_id =  "resnet-18",
        input_shape = (3, 32, 32),
        num_classes = len(np.unique(labels))
    ).to(device)

    optimizer = experiment.SGD(
        model.parameters(),
        lr =           0.1,
        momentum =     0.9,
        weight_decay = 5e-4
    )

    experiment.restore(model, optimizer, state)

    cost = {
        name: 0
        for name in (
            "calibration_images",
            "validation_images",
            "branch_images",
            "branch_updates",
            "proxy_forward_images",
            "proxy_backward_images"
        )
    }

    synchronize(device)
    started = perf_counter()

    scores = proxy_scores(
        model, raw, train, loaders["A"], calibration,
        original, seed, device, cost
    )

    synchronize(device)

    timings = {
        "proxy":    perf_counter() - started,
        "shared":   0.0,
        "quantile": 0.0
    }

    coupling = QuantileCoupling(args.candidates)

    np.savez_compressed(
        output / f"reference_seed-{seed}_gap-{gap}.npz",
        scores =      scores,
        train =       train,
        active =      active,
        calibration = ids,
        **panels
    )

    for repeat in range(args.repeats):
        methods = np.random.default_rng(
            seed + repeat
        ).permutation(["shared", "quantile"])

        for method in methods:
            synchronize(device)
            started = perf_counter()

            common, _ = previous.streams(
                train,
                active,
                labels,
                original.batch_size,
                max(args.horizons),
                seed,
                repeat
            )

            batches = {
                name: common[name]
                for name in ("hold", "expand")
            }

            if method == "quantile":
                batches = coupling.streams(
                    common,
                    active,
                    train,
                    labels,
                    scores,
                    seed * 100003 + repeat * 1009 + 311000
                )

            np.savez_compressed(
                output / (
                    f"batches_seed-{seed}_gap-{gap}_"
                    f"repeat-{repeat}_{method}.npz"
                ),
                **batches
            )

            for arm in ("hold", "expand"):
                experiment.restore(model, optimizer, state)

                for step in range(1, max(args.horizons) + 1):
                    x, y = experiment.batch_tensors(
                        raw,
                        batches[arm][step - 1],
                        seed,
                        9000000 + repeat * 100000 + step,
                        device
                    )

                    model.train()
                    optimizer.zero_grad(set_to_none = True)

                    loss = cross_entropy(model(x), y)

                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError("Nonfinite loss")

                    loss.backward()
                    optimizer.step()

                    cost["branch_updates"] += 1
                    cost["branch_images"] += len(y)

                    if step in args.horizons:
                        values = helpers.endpoints(
                            model,
                            loaders,
                            calibration,
                            device,
                            cost
                        )

                        rows.append(dict(
                            seed =    seed,
                            gap =     gap,
                            repeat =  repeat,
                            method =  str(method),
                            arm =     arm,
                            horizon = step,
                            lr =      optimizer.param_groups[0]["lr"],
                            **values
                        ))

                    if step % 32 == 0 or step == max(args.horizons):
                        print(
                            f"seed={seed} gap={gap} repeat={repeat} "
                            f"{method}/{arm} "
                            f"step={step}/{max(args.horizons)}",
                            flush = True
                        )

            synchronize(device)

            timings[str(method)] += perf_counter() - started
            report(rows, output)

    return {"counts": cost, "seconds": timings}


def main():
    parser = ArgumentParser(
        description = "Counterfactual curriculum coupling benchmark."
    )

    parser.add_argument("--source",             default = "analysis/curriculum_feedback")
    parser.add_argument("--device",             default = "cuda", choices = ["cpu", "cuda"])
    parser.add_argument("--seeds",              type = int, nargs = "+", default = [1])
    parser.add_argument("--gaps",               type = int, nargs = "+", default = [0])
    parser.add_argument("--horizons",           type = int, nargs = "+", default = [16, 64, 256])
    parser.add_argument("--repeats",            type = int, default = 8)
    parser.add_argument("--candidates",         type = int, default = 8)
    parser.add_argument("--panel-size",         type = int, default = 1000)
    parser.add_argument("--calibration-images", type = int, default = 2048)
    parser.add_argument("--output",             default = "analysis/coupled_curriculum")
    parser.add_argument("--smoke",              action = "store_true")

    args = parser.parse_args()

    if args.repeats < 2 or args.candidates < 2:
        parser.error("Use at least two repeats and candidates.")

    if min(
        *args.horizons,
        args.panel_size,
        args.calibration_images
    ) < 1:
        parser.error("Counts must be positive.")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")

    args.horizons = sorted(set(args.horizons))

    torch.set_num_threads(2)

    if args.device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    source = helpers.replay.locate_source(args)

    with open(source / "metadata.json") as handle:
        original = load(handle)

    if args.smoke:
        raw = SimpleNamespace(
            data = np.random.default_rng(1).integers(
                0,
                256,
                size = (128, 32, 32, 3),
                dtype = np.uint8
            ),
            targets = np.repeat(np.arange(4), 32).tolist()
        )
    else:
        raw = CIFAR100(
            root =     original["arguments"]["root"],
            train =    True,
            download = False
        )

    output = Path(args.output) / datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output.mkdir(parents = True, exist_ok = False)

    print(f"Output: {output}", flush = True)

    rows, costs = [], {}
    started = perf_counter()

    for seed in args.seeds:
        for gap in args.gaps:
            costs[f"{seed}:{gap}"] = run(
                raw, source, seed, gap, args, output, rows
            )

            with open(output / "metadata.json", "w") as handle:
                dump(
                    dict(
                        arguments =    vars(args),
                        source =       str(source),
                        costs =        costs,
                        torch =        torch.__version__,
                        wall_minutes = (perf_counter() - started) / 60
                    ),
                    handle,
                    indent = 2
                )

    print(
        f"Send summary.txt, paired_effects.csv and metadata.json from {output}",
        flush = True
    )


if __name__ == "__main__":
    main()