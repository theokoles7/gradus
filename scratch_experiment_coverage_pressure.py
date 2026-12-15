"""# Coverage-Controlled Curriculum Ordering.

Extends scratch_experiment_rank_pressure.py through a replacement policy class.
Every completed pass uses the same eligible images and the same image views.
Unselected candidates stay in an ordered queue. No sample repeats within a pass.
This is a controlled mechanism experiment, not a novelty or SOTA claim.
"""

__all__ = ["CoveragePressure"]

from json                       import dump, load

import numpy                    as np
import pandas                   as pd

import scratch_experiment_rank_pressure as screen

OriginalPolicy = screen.RankPressure
original_run = screen.run
original_save = screen.save_results
original_test = screen.self_test
original_tensors = screen.experiment.batch_tensors
protocols = {}

# COVERAGE-PRESERVING POLICY =======================================================================

class CoveragePressure(OriginalPolicy):
    """# Reorder a Shared Stream, Retaining Candidates Until They Are Trained."""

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
        self._pass_steps_ = size // batch_size

        # The first complete pass collects scores through actual training.
        if steps > self._pass_steps_ + 2:
            probe_steps = max(probe_steps, self._pass_steps_)

        super().__init__(
            size, batch_size, steps, probe_steps,
            mode, seed, maximum_bank, anchor
        )

        self._eligible_ = self._pass_steps_ * batch_size
        self._rng_ = np.random.default_rng(seed + 80300)
        self._stream_ = np.empty(0, dtype = np.int64)
        self._pending_ = np.empty(0, dtype = np.int64)
        self._position_ = 0
        self._requested_plan_ = self._plan_.copy()

        # Retain candidates already waiting when the requested window shrinks.
        pending = 0

        for step in range(steps):
            remaining = (
                self._eligible_
                - (step % self._pass_steps_) * batch_size
            )
            desired = min(int(self._plan_[step]), remaining)
            self._plan_[step] = max(batch_size, desired, pending)
            pending = int(self._plan_[step]) - batch_size

    # METHODS ======================================================================================

    def select(self, step: int) -> np.ndarray:
        if (
            not len(self._pending_)
            and self._position_ >= len(self._stream_)
        ):
            # Match drop-last reshuffling, including its random omitted tail.
            self._stream_ = self._rng_.permutation(
                self._size_)[:self._eligible_]
            self._position_ = 0

        count = int(self._plan_[step])
        needed = count - len(self._pending_)
        fresh = self._stream_[
            self._position_:self._position_ + needed]
        self._position_ += len(fresh)
        self._pending_ = np.concatenate([self._pending_, fresh])

        if len(self._pending_) != count:
            raise AssertionError(
                "The queue cannot satisfy the declared window.")

        self._examined_ += count
        self._gain_ = 0.0

        if count == self._batch_size_:
            selected = self._pending_.copy()
            self._pending_ = np.empty(0, dtype = np.int64)
            return selected

        cached = self._scores_[self._pending_]
        scores = np.where(np.isfinite(cached), cached, self._prior_)
        order = np.argsort(
            -scores[self._anchor_:], kind = "stable") + self._anchor_
        positions = np.concatenate([
            np.arange(self._anchor_),
            order[:self._batch_size_ - self._anchor_]
        ])
        selected = self._pending_[positions]
        self._gain_ = float(
            scores[positions].mean()
            - scores[:self._batch_size_].mean())

        retained = np.ones(count, dtype = bool)
        retained[positions] = False
        self._pending_ = self._pending_[retained]

        return selected

# CONTROLLED VIEWS AND EXISTING HARNESS =============================================================

def run(model, optimizer, state, raw, train, validation, seed, original,
        args, method, traces, budget = None):
    pass_steps = len(train) // original.batch_size
    protocols[str(seed)] = dict(
        pass_steps = pass_steps,
        eligible_images_per_pass = pass_steps * original.batch_size,
        effective_probe_steps = (
            max(args.probe_steps, pass_steps)
            if args.steps > pass_steps + 2
            else args.probe_steps
        )
    )

    def tensors(raw, ids, seed, key, device):
        step = key - 91000
        return original_tensors(
            raw, ids, seed, 92000 + step // pass_steps, device)

    screen.experiment.batch_tensors = tensors

    try:
        result = original_run(
            model, optimizer, state, raw, train, validation,
            seed, original, args, method, traces, budget = budget
        )
        result["complete_passes"] = result["steps"] // pass_steps
        return result

    finally:
        screen.experiment.batch_tensors = original_tensors


def save_results(rows, traces, output):
    original_save(rows, traces, output)
    frame = pd.DataFrame(rows)
    columns = [
        "accuracy", "loss", "steps", "charged_seconds",
        "candidate_slots", "coverage", "complete_passes"
    ]
    notes = [
        "COVERAGE-CONTROLLED ORDERING SCREEN", "",
        frame.groupby("method")[columns].mean().to_string(), "",
        "Each completed pass has the same eligible images and views across methods.",
        "The first complete pass collects scores through native training and is charged.",
        "A quarter of each queued batch is oldest-first, not a uniform anchor.",
        "Prune/pace/cycle describe lookahead envelopes; no eligible image is removed.",
        "Uniform is the FIFO queue control and should reproduce shuffled training.",
        "Windows shrink at pass boundaries; candidate budgets are NOT matched.",
        "Training image counts match at fixed updates; charged times are reported.",
        "shuffle_clock receives cycle's charged time; the source prefix is not timed.",
        "This tests ordering under coverage control, not novelty."
    ]
    (output / "summary.txt").write_text("\n".join(notes))

    with open(output / "metadata.json") as handle:
        metadata = load(handle)

    metadata.update(
        coverage_controlled = True,
        augmentation_clock = "per_pass",
        anchor_rule = "oldest_first",
        candidate_budgets_matched = False,
        policy_id = "coverage_pressure",
        protocols = protocols
    )

    with open(output / "metadata.json", "w") as handle:
        dump(metadata, handle, indent = 2)


def self_test():
    screen.RankPressure = OriginalPolicy

    try:
        original_test()
    finally:
        screen.RankPressure = CoveragePressure

    reference = np.random.default_rng(1 + 80300)
    expected = [
        set(reference.permutation(26)[:24])
        for _ in range(3)
    ]

    for mode in ("uniform", "fixed", "strong", "prune", "pace", "cycle"):
        policy = CoveragePressure(
            26, 4, 18, 6, mode, 1, maximum_bank = 3)
        policy._scores_[:] = np.arange(26)
        seen = set()

        for step in range(18):
            ids = policy.select(step)

            if (
                len(ids) != 4
                or len(set(ids)) != 4
                or seen.intersection(ids)
            ):
                raise AssertionError(
                    "A sample repeated within the current pass.")

            seen.update(ids)

            if (step + 1) % 6 == 0:
                if seen != expected[step // 6]:
                    raise AssertionError(
                        "Eligible image sets differ between policies.")
                seen = set()

        if policy._examined_ != policy.candidate_budget:
            raise AssertionError(
                "Queue lookahead accounting is inconsistent.")

    fifo = CoveragePressure(
        26, 4, 18, 6, "uniform", 1, maximum_bank = 3)
    reference = np.random.default_rng(1 + 80300)
    expected_order = np.concatenate([
        reference.permutation(26)[:24]
        for _ in range(3)
    ])
    actual = np.concatenate([
        fifo.select(step) for step in range(18)
    ])

    if not np.array_equal(actual, expected_order):
        raise AssertionError(
            "The FIFO control does not reproduce random reshuffling.")

    print(
        "Coverage, queue-budget and exact FIFO checks passed.",
        flush = True
    )


if __name__ == "__main__":
    screen.RankPressure = CoveragePressure
    screen.run = run
    screen.save_results = save_results
    screen.self_test = self_test
    screen.main()