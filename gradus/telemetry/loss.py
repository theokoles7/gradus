"""# gradus.telemetry.loss

Sample-wise cross-entropy loss telemetry.
"""

__all__ = ["sample_loss"]

from typing                             import List, TYPE_CHECKING

from torch                              import device as t_device
from torch.utils.data                   import Dataset as t_Dataset

from gradus.registration                import register_telemetry

if TYPE_CHECKING: from gradus.networks  import Network

@register_telemetry(id = "loss")
def sample_loss(
    network:    "Network",
    train_data: t_Dataset,
    batch_size: int,
    device:     t_device
) -> List[float]:
    """# Get Sample-wise Cross-Entropy Loss.

    ## Args:
        * network       (Network):      Network who will be evaluated on samples.
        * train_data    (t_Dataset):    Training data samples which network will be evaluated on.
        * batch_size    (int):          Number of samples to include in batches.
        * device        (t_device):     Chosen computation device.

    ## Returns:
        * List[float]:  Collection of sample-wise loss scores.
    """
    from torch                  import no_grad, Tensor
    from torch.nn.functional    import cross_entropy
    from torch.utils.data       import DataLoader

    # Initialize collection of losses.
    losses: List[float] =   []

    # Place network in evaluation mode.
    network.eval()

    # With no gradient updates...
    with no_grad():

        # For each sample & target label pair in the training data...
        for samples, targets in DataLoader(
            dataset =       train_data,
            batch_size =    batch_size,
            shuffle =       False
        ):

            # Compute cross entropy loss for sample.
            losses.extend(
                cross_entropy(
                    input =     network(samples.to(device)),
                    target =    targets.to(device),
                    reduction = "none"
                ).tolist()
            )

    # Place network back in training mode.
    network.train()

    # Provide sample-wise losses.
    return losses