"""# gradus.policies.adaptive_temperature.args

Argument definitions & parsing for adaptive-temperature training policy.
"""

__all__ = ["AdaptiveTemperatureConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import PolicyConfig

class AdaptiveTemperatureConfig(PolicyConfig):
    """# Adaptive Temperature Policy Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Adaptive Temperature Policy Configuration & Argument Handler."""
        super(AdaptiveTemperatureConfig, self).__init__(
            name =  "adaptive-temperature",
            help =  """Temperature-parameterized curriculum sampler (EL2N-biased Gumbel-Top-k 
                    permutation), with an adaptive, one-way temperature ratchet driven by a live 
                    gradient-diversity-loss signal."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Adaptive Temperature Policy Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        parser.add_argument(
            "--initial-tau",
            dest =      "initial_tau",
            type =      float,
            default =   2.0,
            help =      """Starting temperature. Lower values bias sampling more strongly toward 
                        easy (low EL2N) samples. Defaults to 2.0."""
        )

        parser.add_argument(
            "--tau-step",
            dest =      "tau_step",
            type =      float,
            default =   1.5,
            help =      """Multiplicative factor applied to tau each time the ratchet fires. 
                        Defaults to 1.5."""
        )

        parser.add_argument(
            "--tau-ceiling",
            dest =      "tau_ceiling",
            type =      float,
            default =   50.0,
            help =      """Temperature treated as effectively uniform (shuffling-equivalent); tau 
                        never exceeds this. Defaults to 50.0."""
        )

        parser.add_argument(
            "--grad-var-threshold",
            dest =      "grad_var_threshold",
            type =      float,
            default =   0.85,
            help =      """Smoothed ratio of biased to shuffled within-batch EL2N variance below 
                        which the ratchet fires. Defaults to 0.85."""
        )

        parser.add_argument(
            "--grad-var-smooth-window",
            dest =      "grad_var_smooth_window",
            type =      int,
            default =   3,
            help =      """Number of recent epochs' variance ratios averaged before the ratchet 
                        may fire. Defaults to 3."""
        )

        parser.add_argument(
            "--grad-var-force-ceiling-epoch",
            dest =      "grad_var_force_ceiling_epoch",
            type =      int,
            default =   None,
            help =      """Epoch from which tau is forced toward tau_ceiling regardless of the 
                        measured ratio. Defaults to None (no forcing)."""
        )

        parser.add_argument(
            "--refresh-epochs",
            dest =      "refresh_epochs",
            type =      int,
            default =   1,
            help =      """How often (in epochs) to recompute EL2N scores and reconsider the 
                        ratchet. Defaults to 1 (every epoch)."""
        )