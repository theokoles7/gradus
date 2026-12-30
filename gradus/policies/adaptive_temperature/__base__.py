"""# gradus.policies.adaptive_temperature.base

Adaptive temperature policy implementation.
"""

__all__ = ["AdaptiveTemperature"]

from math                                           import log
from typing                                         import Any, Dict, FrozenSet, Iterator, List, \
                                                           Optional, override

from numpy.random                                   import default_rng, Generator
from torch.utils.data                               import Dataset as t_Dataset

from gradus.accounting                              import Budget, Progress
from gradus.policies.__base__                       import Policy
from gradus.policies.adaptive_temperature.__args__  import AdaptiveTemperatureConfig
from gradus.registration                            import register_policy
from gradus.telemetry                               import Observation

@register_policy(
    id =        "adaptive-temperature",
    config =    AdaptiveTemperatureConfig,
    tags =      ["dynamic", "loss-based"]
)
class AdaptiveTemperature(Policy):
    """# Adaptive Temperature Policy

    A continuous, temperature-parameterized curriculum: every sample is assigned a perturbed
    score (standardized EL2N / temperature, plus Gumbel noise) each epoch, and the dataset is
    ordered by descending perturbed score, then chunked into batches - a single full-coverage
    permutation, not independent per-batch sampling, so every sample is used exactly once per
    epoch. Temperature starts low (strong easy-first bias) and is ratcheted up (one-way, never
    back down) whenever the current bias is shown to be costing within-batch EL2N diversity,
    relative to what a plain reshuffle of the same scores would give. No ranking/metric support -
    difficulty comes entirely from the model's own EL2N, not an external heuristic.
    """

    def __init__(self,
        train_data:                     t_Dataset,
        batch_size:                     int,
        seed:                           int =           1,
        initial_tau:                    float =         2.0,
        tau_step:                       float =         1.5,
        tau_ceiling:                    float =         50.0,
        grad_var_threshold:             float =         0.85,
        grad_var_smooth_window:         int =           3,
        grad_var_force_ceiling_epoch:   Optional[int] = None,
        refresh_epochs:                 int =           1,
        **kwargs
    ):
        """# Instantiate Adaptive Temperature Policy.

        ## Args:
            * train_data                    (t_Dataset):    Dataset split whose samples this
                                                            policy orders.
            * batch_size                    (int):          Number of samples per batch.
            * seed                          (int):          Random number generation seed.
                                                            Defaults to 1.
            * initial_tau                   (float):        Starting temperature. Defaults to 2.0.
            * tau_step                      (float):        Multiplicative factor applied to tau
                                                            each time the ratchet fires. Defaults
                                                            to 1.5.
            * tau_ceiling                   (float):        Temperature treated as effectively
                                                            uniform; tau never exceeds this.
                                                            Defaults to 50.0.
            * grad_var_threshold            (float):        Smoothed ratio of biased to shuffled
                                                            within-batch EL2N variance below which
                                                            the ratchet fires. Defaults to 0.85.
            * grad_var_smooth_window        (int):          Recent epochs' ratios averaged before
                                                            the ratchet may fire. Defaults to 3.
            * grad_var_force_ceiling_epoch  (int | None):   Epoch from which tau is forced toward
                                                            tau_ceiling regardless of the measured
                                                            ratio. Defaults to None (no forcing).
            * refresh_epochs                (int):          How often (in epochs) to recompute
                                                            EL2N scores and reconsider the ratchet.
                                                            Defaults to 1 (every epoch).
        """
        # Define properties.
        self._batch_size_:                      int =           int(batch_size)
        self._total_samples_:                   int =           len(train_data)
        self._initial_tau_:                     float =         float(initial_tau)
        self._tau_:                             float =         self._initial_tau_
        self._tau_step_:                        float =         float(tau_step)
        self._tau_ceiling_:                     float =         float(tau_ceiling)
        self._grad_var_threshold_:              float =         float(grad_var_threshold)
        self._grad_var_smooth_window_:          int =           int(grad_var_smooth_window)
        self._grad_var_force_ceiling_epoch_:    Optional[int] = grad_var_force_ceiling_epoch
        self._refresh_epochs_:                  int =           int(refresh_epochs)

        # Define RNG.
        self._rng_:                             Generator =     default_rng(seed = int(seed))

        # Define ratchet history & live scores.
        self._ratio_history_:                   List[float] =   []
        self._scores_:                          List[float] =   [0.0] * self._total_samples_

        # Build a plain-shuffled permutation of every sample.
        initial_order:  List[int] = list(range(self._total_samples_))

        # Shuffle ordering.
        self._rng_.shuffle(initial_order)

        # Epoch 1 has no live score yet - start from that plain shuffle.
        self._active_:  List[List[int]] = self._chunk_(initial_order)

        # Initialize policy.
        super(AdaptiveTemperature, self).__init__(
            policy_id =     "adaptive-temperature",
            total_batches = self._total_samples_
        )

    # PROPERTIES ===================================================================================

    @property
    def serial(self) -> Dict[str, Any]:
        """# Adaptive Temperature Policy Serialization"""
        return  {
            "id":                           self._id_,
            "initial_tau":                  self._initial_tau_,
            "tau_step":                     self._tau_step_,
            "tau_ceiling":                  self._tau_ceiling_,
            "grad_var_threshold":           self._grad_var_threshold_,
            "grad_var_smooth_window":       self._grad_var_smooth_window_,
            "grad_var_force_ceiling_epoch": self._grad_var_force_ceiling_epoch_,
            "refresh_epochs":               self._refresh_epochs_
        }

    @property
    def telemetry(self) -> FrozenSet[str]:
        """# Telemetry Signal(s) Required by Policy"""
        return frozenset({"el2n"})

    # METHODS ======================================================================================

    def set_order(self,
        order:  List[int]
    ) -> None:
        """# Set Active Sample Ordering.

        ## Args:
            * order (List[int]):    Full permutation of sample indices to expose this epoch.
        """
        # Chunk the permutation into batches - already fully arranged, no reshuffling needed.
        self._active_:  List[List[int]] =   self._chunk_(order)

    @override
    def step(self,
        progress:       Progress,
        budget:         Budget,
        observations:   List[Observation]
    ) -> List[int]:
        """# Compute Sample Ordering for Current Progress.

        Overrides the base implementation - `_decide_` here returns a full permutation of sample
        indices, not batch indices, so validation bounds against total sample count and requires
        complete coverage.

        ## Args:
            * progress      (Progress):             Current training progress.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Signal values observed since last step.

        ## Returns:
            * List[int]:    Full permutation of sample indices.
        """
        # Compute decision.
        order:  List[int] = self._decide_(
                                progress =      progress,
                                budget =        budget,
                                observations =  observations
                            )

        # Assert that at least one sample is being used.
        assert  len(order) > 0, f"{self} returned empty sample ordering"

        # Assert that all samples are valid.
        assert  all(0 <= i < self._total_samples_ for i in order), \
                f"{self} returned out-of-range sample indices"

        # Assert complete, non-duplicated coverage.
        assert  len(order) == self._total_samples_, f"{self} returned incomplete sample ordering"

        # Provide sample ordering.
        return order

    # HELPERS ======================================================================================

    def _chunk_(self,
        indices:    List[int]
    ) -> List[List[int]]:
        """# Chunk Sample Indices into Batches.

        ## Args:
            * indices   (List[int]):    Sample indices to chunk.

        ## Returns:
            * List[List[int]]:  Indices chunked into `batch_size`-sized batches.
        """
        # Slice into fixed-size, sequential chunks.
        return  [
                    indices[i : i + self._batch_size_]
                    for i in range(0, len(indices), self._batch_size_)
                ]

    @staticmethod
    def _mean_batch_variance_(
        batches:    List[List[int]],
        scores:     List[float]
    ) -> float:
        """# Mean Within-Batch Score Variance.

        ## Args:
            * batches   (List[List[int]]):  Batches of sample indices.
            * scores    (List[float]):      Per-sample scores, indexed by sample.

        ## Returns:
            * float:    Mean, over all batches, of each batch's score variance.
        """
        # Initialize collection of per-batch variances.
        variances:  List[float] = []

        # For each batch...
        for batch in batches:

            # Collect this batch's scores.
            values: List[float] = [scores[i] for i in batch]

            # Compute this batch's mean score.
            mean:   float =       sum(values) / len(values)

            # Compute & record this batch's score variance.
            variances.append(sum((v - mean) ** 2 for v in values) / len(values))

        # Provide mean variance across all batches.
        return sum(variances) / len(variances)

    def _ratchet_(self,
        progress:   Progress
    ) -> None:
        """# Reconsider the Temperature Ratchet.

        One-way: tau only ever grows (bias only ever weakens), multiplicatively, capped at
        tau_ceiling. Fires when the smoothed ratio of biased-to-shuffled within-batch EL2N
        variance shows real diversity loss, or unconditionally from grad_var_force_ceiling_epoch
        onward as a safety net.

        ## Args:
            * progress  (Progress): Current training progress.
        """
        # Determine the epoch this decision will govern.
        next_epoch: int = progress.epochs + 1

        # Force tau toward ceiling from the configured epoch onward, regardless of ratio.
        if  self._grad_var_force_ceiling_epoch_ is not None and \
            next_epoch >= self._grad_var_force_ceiling_epoch_:

            # Grow the threshold.
            self._tau_: float = min(self._tau_ceiling_, self._tau_ * self._tau_step_)
            return

        # Otherwise, ratchet up only once the smoothed ratio shows real diversity loss.
        if len(self._ratio_history_) >= self._grad_var_smooth_window_:

            # Average the most recent window of ratios.
            recent:     List[float] = self._ratio_history_[-self._grad_var_smooth_window_:]
            smoothed:   float =       sum(recent) / len(recent)

            # Grow the threshold, if diversity loss is confirmed.
            if smoothed < self._grad_var_threshold_:
                self._tau_: float = min(self._tau_ceiling_, self._tau_ * self._tau_step_)

    @override
    def _decide_(self,
        progress:       Progress,
        budget:         Budget,
        observations:   List[Observation]
    ) -> List[int]:
        """# Compute Sample Ordering for Current Progress.

        ## Args:
            * progress      (Progress):             Current training progress.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Signal values observed since last step.

        ## Returns:
            * List[int]:    Full permutation of sample indices, easiest-biased at current tau.
        """
        # On a refresh epoch, recompute scores and reconsider the temperature ratchet.
        if (progress.epochs - 1) % self._refresh_epochs_ == 0:

            # Retrieve per-sample EL2N scores observed this epoch.
            el2n:               List[float] =   next(o.value for o in observations if o.signal.id == "el2n")

            # Compute standardization statistics.
            mean:               float =         sum(el2n) / len(el2n)
            std:                float =         (sum((x - mean) ** 2 for x in el2n) / len(el2n)) ** 0.5

            # Standardize & negate, so easier (lower EL2N) samples score higher.
            self._scores_:      List[float] =   [-((x - mean) / (std + 1e-8)) for x in el2n]

            # Compute within-batch EL2N variance under the temperature bias just used.
            biased_variance:    float =         self._mean_batch_variance_(self._active_, el2n)

            # Compute the same variance under a plain reshuffle of the same fresh scores.
            shuffled_indices:   List[int] =     list(range(self._total_samples_))
            self._rng_.shuffle(shuffled_indices)
            shuffled_variance:  float =         self._mean_batch_variance_(self._chunk_(shuffled_indices), el2n)

            # Compare the two - how much diversity did the current temperature actually cost?
            ratio:              float =         biased_variance / shuffled_variance if shuffled_variance > 1e-12 else 1.0
            self._ratio_history_.append(ratio)

            # Reconsider the ratchet now that this epoch's ratio is in hand.
            self._ratchet_(progress = progress)

        # Draw fresh Gumbel noise for every sample.
        noise:      List[float] =   [
                                        -log(-log(self._rng_.uniform(low = 1e-12, high = 1.0)))
                                        for _ in range(self._total_samples_)
                                    ]

        # Perturb standardized scores by temperature and noise.
        perturbed:  List[float] =   [(s / self._tau_) + n for s, n in zip(self._scores_, noise)]

        # Sort descending by perturbed score - a full permutation, easiest-biased at current tau.
        return sorted(range(self._total_samples_), key = lambda i: perturbed[i], reverse = True)

    # DUNDERS ======================================================================================

    def __iter__(self) -> Iterator[List[int]]:
        """# Yield from Active Batches."""
        yield from self._active_

    def __len__(self) -> int:
        """# Active Batch Quantity"""
        return len(self._active_)