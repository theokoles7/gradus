"""# Delayed Curriculum Reversal Responses

Reuse saved checkpoints. Compare contraction, hold and expansion at equal update
and sample budgets. After each pulse, return to the identical hold-data stream.

This tests the mechanism, not an implemented online controller or novelty claim.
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
from torch.nn.functional        import cross_entropy
from torchvision.datasets       import CIFAR100

import scratch_curriculum_headroom as helpers

experiment = helpers.experiment

# ARGUMENTS ========================================================================================

def arguments():
    parser = ArgumentParser(
        description = "Matched-budget delayed reversal diagnostic."
    )

    parser.add_argument("--source",             default = "analysis/curriculum_feedback")
    parser.add_argument("--device",             default = "cuda", choices = ["cpu", "cuda"])
    parser.add_argument("--seeds",              type = int, nargs = "+", default = [1, 2])
    parser.add_argument("--gaps",               type = int, nargs = "+", default = [0, 10])
    parser.add_argument("--durations",          type = int, nargs = "+", default = [16, 64, 256])
    parser.add_argument("--horizons",           type = int, nargs = "+", default = [16, 64, 256])
    parser.add_argument("--repeats",            type = int, default = 1)
    parser.add_argument("--panel-size",         type = int, default = 1000)
    parser.add_argument("--calibration-images", type = int, default = 2048)
    parser.add_argument("--output",            default = "analysis/reversal_response")
    parser.add_argument("--smoke",             action = "store_true")

    parser.add_argument("--repeat-offset", type = int, default = 0)
    parser.add_argument("--cases", nargs = "+", default = None)
    args = parser.parse_args()
    if args.repeat_offset < 0:
        parser.error("Repeat offset must be nonnegative.")

    if min(
        *args.durations,
        *args.horizons,
        args.repeats,
        args.panel_size,
        args.calibration_images
    ) < 1:
        parser.error("Counts and horizons must be positive.")

    if max(args.durations) > max(args.horizons):
        parser.error("The final horizon must cover every pulse duration.")

    if any(gap < 0 for gap in args.gaps):
        parser.error("Gaps must be nonnegative.")

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seed labels must be distinct.")

    args.horizons = sorted(set(args.horizons))
    args.durations = sorted(set(args.durations))

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")

    return args

# MATCHED DATA STREAMS ===============================================================================

def streams(train, active, labels, batch_size, steps, seed, repeat):
    """# Construct Nested Pools with Common Class Histograms and Priorities."""

    # Keep the contracted pool fixed across repeats and checkpoint gaps.
    rng = np.random.default_rng(seed + 81000)

    contracted = experiment.stratified_subset(
        active,
        labels,
        len(active) // 2,
        rng
    )

    pools = {
        "contract": contracted,
        "hold":     active,
        "expand":   train
    }

    masks = {
        name: np.isin(np.arange(len(labels)), ids)
        for name, ids in pools.items()
    }

    groups = {
        label: train[labels[train] == label]
        for label in np.unique(labels[train])
    }

    batches = {name: [] for name in pools}
    batches["sham"] = []
    sham_rng = np.random.default_rng(seed * 100003 + repeat * 1009 + 203000)

    rng = np.random.default_rng(
        seed * 100003 + repeat * 1009 + 82000
    )

    for _ in range(steps):

        # All treatments receive exactly the same class histogram.
        template = labels[
            rng.choice(train, batch_size, replace = False)
        ]

        current = {
            name: np.empty(batch_size, dtype = np.int64)
            for name in pools
        }

        for label in np.unique(template):
            positions = np.flatnonzero(template == label)

            # Shared random priorities couple draws across nested pools.
            priority = rng.permutation(groups[label])

            for name in pools:
                eligible = priority[masks[name][priority]]

                if len(eligible) < len(positions):
                    raise ValueError(
                        "A pool cannot satisfy the common class histogram."
                    )

                current[name][positions] = eligible[:len(positions)]

        for name in pools:
            batches[name].append(current[name])

        # Match expansion's replaced examples using only the active pool.
        sham = current["hold"].copy()

        for label in np.unique(template):
            positions = np.flatnonzero(
                (template == label) &
                ~np.isin(current["hold"], current["expand"])
            )

            eligible = active[
                (labels[active] == label) &
                ~np.isin(active, current["hold"])
            ]

            if len(eligible) < len(positions):
                raise ValueError("Too few active examples for the matched sham.")

            sham[positions] = sham_rng.choice(
                eligible, len(positions), replace = False
            )

        batches["sham"].append(sham)

    return {
        name: np.stack(values)
        for name, values in batches.items()
    }, contracted

# REPORTING ========================================================================================

def report(rows, output):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "results.csv", index = False)

    keys = ["seed", "gap", "repeat", "horizon"]

    reference = frame[
        frame.action == "hold"
    ][keys + ["A", "B"]]

    paired = frame.merge(
        reference,
        on =        keys,
        suffixes =  ("", "_hold"),
        validate =  "many_to_one"
    )

    for panel in ("A", "B"):
        paired[f"gain_{panel}"] = (
            paired[f"{panel}_hold"] - paired[panel]
        )

    paired.to_csv(output / "contrasts.csv", index = False)

    selected = []

    for key, group in paired.groupby(keys):
        choice = group.loc[group.A.idxmin()]

        selected.append(dict(
            zip(keys, key),
            action =   choice.action,
            duration = int(choice.duration),
            gain_A =   choice.gain_A,
            gain_B =   choice.gain_B
        ))

    pd.DataFrame(selected).to_csv(
        output / "selected_actions.csv",
        index = False
    )

    table = paired.groupby(
        ["seed", "gap", "action", "duration", "horizon"]
    )[["gain_A", "gain_B"]].mean()

    lines = [
        "DELAYED REVERSAL RESPONSE",
        "",
        table.to_string(),
        "",
        "Positive gain means lower CE than hold at the SAME number of updates and presentations.",
        "Pulse duration and evaluation horizon are different quantities.",
        "After a pulse, all branches use identical hold IDs and keyed augmentation views.",
        "LR is held at its checkpoint value; optimizer state is restored for each branch.",
        "Endpoints use the established common train-only BN recalibration protocol.",
        "A chooses among measured branches; B assesses that choice. This is diagnostic lookahead.",
        "Panels are disjoint prospective holdouts, but may overlap earlier experiments; exploratory only.",
        "Repeats and gap checkpoints are correlated. Only seed labels identify main training seeds.",
        "No online causal estimator, compute speedup, novelty or SOTA claim is established."
    ]

    (output / "summary.txt").write_text("\n".join(lines))

# CHECKPOINT INTERVENTIONS ===========================================================================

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

    if bool(original.smoke) != bool(args.smoke):
        raise ValueError("Source smoke setting and --smoke disagree.")

    with np.load(
        source / f"cohorts_seed-{seed}.npz",
        allow_pickle = False
    ) as saved:

        train, active, used = [
            saved[key].copy()
            for key in ("train_ids", "active_ids", "validation_ids")
        ]

    labels = np.asarray(raw.targets)

    panels = helpers.build_panels(
        raw,
        train,
        used,
        seed,
        args
    )

    validation = {
        name: experiment.make_loader(raw, ids, seed, original)
        for name, ids in panels.items()
    }

    rng = np.random.default_rng(seed + 61000)

    calibration_ids = rng.permutation(
        experiment.stratified_subset(
            train,
            labels,
            args.calibration_images,
            rng
        )
    )

    calibration_ids = calibration_ids[
        :len(calibration_ids) // original.batch_size * original.batch_size
    ]

    if not len(calibration_ids):
        raise ValueError(
            "Calibration requires at least one full training-size batch."
        )

    calibration = experiment.DataLoader(
        experiment.Images(raw, calibration_ids, seed),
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

    cost = {
        "calibration_images": 0,
        "validation_images":  0,
        "branch_updates":     0,
        "branch_images":      0
    }

    cases = [("hold", 0)] + [
        (action, duration)
        for action in ("contract", "expand")
        for duration in args.durations
    ]

    cases += [("sham", duration) for duration in args.durations]
    if args.cases is not None:
        requested = set(args.cases)
        valid = {f"{action}:{duration}" for action, duration in cases}
        if not requested <= valid:
            raise ValueError(f"Unknown branches: {requested - valid}")
        cases = [(action, duration) for action, duration in cases
                 if f"{action}:{duration}" in requested]

    for repeat in range(args.repeat_offset, args.repeat_offset + args.repeats):
        batches, contracted = streams(
            train,
            active,
            labels,
            original.batch_size,
            max(args.horizons),
            seed,
            repeat
        )

        np.savez_compressed(
            output / f"identities_seed-{seed}_gap-{gap}_repeat-{repeat}.npz",
            **batches,
            contracted =  contracted,
            calibration = calibration_ids,
            panel_A =     panels["A"],
            panel_B =     panels["B"]
        )

        # Randomize timing order; every branch still restores the same state.
        order = np.random.default_rng(
            seed + gap * 1009 + repeat
        ).permutation(len(cases))

        for index in order:
            action, duration = cases[index]

            experiment.restore(model, optimizer, state)
            started = perf_counter()

            for step in range(1, max(args.horizons) + 1):

                # Identical continuation after the intervention ends.
                mode = action if step <= duration else "hold"
                ids = batches[mode][step - 1]

                x, y = experiment.batch_tensors(
                    raw,
                    ids,
                    seed,
                    9000000 + repeat * 100000 + step,
                    device
                )

                model.train()
                optimizer.zero_grad(set_to_none = True)

                loss = cross_entropy(model(x), y)

                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite training loss.")

                loss.backward()
                optimizer.step()

                cost["branch_updates"] += 1
                cost["branch_images"] += len(y)

                if step in args.horizons:
                    values = helpers.endpoints(
                        model,
                        validation,
                        calibration,
                        device,
                        cost
                    )

                    rows.append(dict(
                        seed =     seed,
                        gap =      gap,
                        repeat =   repeat,
                        action =   action,
                        duration = duration,
                        horizon =  step,
                        samples =  step * original.batch_size,
                        lr =       optimizer.param_groups[0]["lr"],
                        **values
                    ))

                    # Preserve completed measurements if interrupted.
                    report(rows, output)

                if step % 16 == 0 or step in args.horizons:
                    print(
                        f"seed={seed} gap={gap} repeat={repeat} "
                        f"{action}:{duration} "
                        f"updates={step}/{max(args.horizons)} "
                        f"elapsed={perf_counter() - started:.1f}s",
                        flush = True
                    )

    return cost


def main():
    args = arguments()
    torch.set_num_threads(2)

    if args.device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    source = helpers.replay.locate_source(args)

    with open(source / "metadata.json") as handle:
        metadata = load(handle)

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
            root =     metadata["arguments"]["root"],
            train =    True,
            download = False
        )

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    output = Path(args.output) / stamp
    output.mkdir(parents = True, exist_ok = False)

    print(f"Output: {output}", flush = True)

    rows, costs = [], {}
    started = perf_counter()

    def save_metadata():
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

    save_metadata()

    for seed in args.seeds:
        for gap in args.gaps:
            costs[f"{seed}:{gap}"] = run(
                raw,
                source,
                seed,
                gap,
                args,
                output,
                rows
            )

            save_metadata()

    print(
        f"Finished. Send summary.txt, contrasts.csv "
        f"and selected_actions.csv from {output}",
        flush = True
    )


if __name__ == "__main__":
    main()