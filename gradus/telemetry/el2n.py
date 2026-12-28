"""# gradus.telemetry.el2n

Sample-wise EL2N telemetry.
"""

__all__ = ["sample_el2n"]

from typing                             import List, TYPE_CHECKING

from torch                              import device as t_device
from torch.utils.data                   import Dataset as t_Dataset

from gradus.registration                import register_telemetry

if TYPE_CHECKING: from gradus.networks  import Network

@register_telemetry(id = "el2n")
def sample_el2n(
    network:    "Network",
    train_data: t_Dataset,
    batch_size: int,
    device:     t_device
) -> List[float]:
    """# Get Sample-Wise EL2N Scores.

    EL2N (Paul, Ganguli, & Dziugaite, 2021): The L2 norm of softmax(logits) - onehot(target), the 
    exact analytic gradient of cross-entropy w.r.t. the logits.

    ## Args:
        * network       (Network):      Network who will be evaluated on samples.
        * train_data    (t_Dataset):    Training data samples which network will be evaluated on.
        * batch_size    (int):          Number of samples to include in batches.
        * device        (t_device):     Chosen computation device.

    ## Returns:
        * List[float]:  Collection of sample-wise EL2N scores.
    """
    from torch               import no_grad, Tensor, zeros_like
    from torch.utils.data    import DataLoader

    # Initialize collection of scores.
    scores: List[float] = []

    # Place network in evaluation mode.
    network.eval()

    # With no gradient updates...
    with no_grad():

        # For each sample & target label pair in the training data...
        for samples, targets in DataLoader(dataset = train_data, batch_size = batch_size, shuffle = False):

            # Place sample & target on device.
            samples, targets = samples.to(device), targets.to(device)

            # Compute analytic softmax-minus-onehot gradient norm for each sample.
            probs:      Tensor = network(samples).softmax(dim = 1)
            one_hot:    Tensor = zeros_like(probs).scatter_(1, targets.unsqueeze(1), 1.0)
            per_sample: Tensor = (probs - one_hot).norm(dim = 1)

            # Compile to scores collection.
            scores.extend(per_sample.tolist())

    # Place network back into training mode.
    network.train()

    # Provide per-sample EL2N scores.
    return scores