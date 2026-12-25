"""# gradus.commands.train.utilities

General training utilities & helper functions.
"""

__all__ =   [
                "sample_losses",
            ]

from typing             import List

from torch              import device as t_device
from torch.utils.data   import Dataset as t_Dataset

from gradus.networks    import Network


def sample_losses(
    network:    Network,
    train_data: t_Dataset,
    batch_size: int,
    device:     t_device
) -> List[float]:
    """# Get Per-Sample Losses.

    ## Args:
        * network       (Network):  Network who will be evaluated on samples.
        * train_data    (Dataset):  Training data samples which network will be evaluated on.
        * batch_size    (int):      Number of samples to include in batches.
        * device        (device):   Chosen computation device.

    ## Returns:
        * List[float]:  Collection of sample-wise loss scores.
    """
    from torch               import no_grad, Tensor
    from torch.nn.functional import cross_entropy
    from torch.utils.data    import DataLoader

    # Initialize collection of losses.
    losses: List[float] = []

    # Place network in evaluation mode.
    network.eval()

    # With no gradient updates...
    with no_grad():

        # For each sample & target label pair in the training data...
        for samples, targets in DataLoader(dataset = train_data, batch_size = batch_size, shuffle = False):

            # Place sample & target on device.
            samples, targets =      samples.to(device), targets.to(device)

            # Compute cross entropy loss for sample.
            per_sample: Tensor =    cross_entropy(network(samples), targets, reduction = "none")

            # Compile to losses collection.
            losses.extend(per_sample.tolist())

    # Place network back into training mode.
    network.train()

    # Provide per-sample losses.
    return losses