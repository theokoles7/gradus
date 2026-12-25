"""# gradus.commands.train.main

Main process entry point for `train` command.
"""

__all__ = ["train_entry_point"]

from pathlib                        import Path
from typing                         import Any, Dict, List, Literal, Union

from torch                          import device as t_device

from gradus.commands.train.__args__ import TrainConfig
from gradus.registration            import register_command

@register_command(
    id =        "train",
    config =    TrainConfig
)
def train_entry_point(
    network_id:     str,
    dataset_id:     str,
    epochs:         int =                                               100,
    seed:           int =                                               1,
    device:         Union[Literal["auto", "cpu", "cuda"], t_device] =   "auto",
    output_path:    str =                                               "results",
    cache_path:     Union[str, Path] =                                  ".cache",
    *args,
    **kwargs
) -> Dict[str, Any]:
    """# Train Neural Network on Dataset.

    ## Args:
        * network_id    (str):          Identifier of neural network being trained.
        * dataset_id    (str):          Identifier of dataset upon which neural network will be 
                                        trained.
        * epochs        (int):          Number of training/validation epochs to administer. 
                                        Defaults to 200.
        * seed          (int):          Random seed for reproducibility. Defaults to 1.
        * device        (str | device): Hardware device upon which data will be processed. 
                                        Defaults to "auto".
        * output_path   (str):          Path at which training results will be written. Defaults 
                                        to "./results/".
        * cache_path    (str | Path):   Path at which training artifacts will be cached. Defaults 
                                        to "./.cache/".

    ## Returns:
        * Dict[str, Any]:   Training run summary.
    """
    from logging                            import Logger

    from torch                              import no_grad, Tensor
    from torch.amp                          import autocast, GradScaler
    from torch.nn.functional                import cross_entropy
    from torch.optim                        import SGD
    from torch.optim.lr_scheduler           import CosineAnnealingLR
    from tqdm                               import tqdm
    from tqdm.contrib.logging               import logging_redirect_tqdm

    from gradus.accounting                  import Budget, Clock, Progress
    from gradus.artifacts                   import build_leaderboard, TrainRecord
    from gradus.commands.train.utilities    import sample_losses
    from gradus.datasets                    import Dataset
    from gradus.networks                    import Network
    from gradus.registration                import DATASET_REGISTRY, NETWORK_REGISTRY
    from gradus.telemetry                   import Observation, Signal
    from gradus.utilities                   import determine_device, get_logger, set_seed

    # Initialize logger.
    logger:         Logger =            get_logger("train-process")

    # Set seed.
    set_seed(seed = seed); logger.info(f"Seed: {seed}")

    # Determine device.
    device:         t_device =          determine_device(device = device); logger.info(f"Device: {device}")

    # Load dataset.
    dataset:        Dataset =           DATASET_REGISTRY.load_dataset(
                                            dataset_id =    dataset_id,
                                            seed =          seed,
                                            epochs =        epochs,
                                            **kwargs
                                        )

    # Load neural network.
    network:        Network =           NETWORK_REGISTRY.load_network(
                                            network_id =    network_id,
                                            input_shape =   dataset.input_shape,
                                            num_classes =   dataset.num_classes,
                                            **kwargs
                                        ).to(device)

    # Initialize optimizer.
    optimizer:      SGD =               SGD(
                                            params =        network.parameters(),
                                            lr =            0.1,
                                            weight_decay =  5e-4,
                                            momentum =      0.9
                                        )

    # Define learning rate annealing scheduler.
    scheduler:      CosineAnnealingLR = CosineAnnealingLR(optimizer = optimizer, T_max = epochs)

    # Initialize gradient scaler for mixed-precision training - a no-op on non-CUDA devices.
    scaler:         GradScaler =        GradScaler(device = device.type, enabled = device.type == "cuda")

    # Initialize run record.
    train_record:   TrainRecord =       TrainRecord(
                                            network_config = network.serial,
                                            dataset_config = dataset.serial,
                                            epochs =         epochs,
                                            device =         device,
                                            seed =           seed,
                                            output_path =    output_path,
                                            cache_path =     cache_path
                                        )

    # If this run has already been recorded...
    if train_record.already_exists:

        # No need to do it again.
        logger.info(f"Run already recorded (hash = {train_record.hash})")

        # Provide existing summary.
        return train_record.summary

    # Log action.
    logger.info(
        f"Train process initiated (network = {network}; dataset = {dataset}; epochs = {epochs})"
    )

    # Define reusable epoch-granularity signals.
    train_loss_signal:      Signal =    Signal(id = "train_loss",     unit = Clock.EPOCHS)
    train_accuracy_signal:  Signal =    Signal(id = "train_accuracy", unit = Clock.EPOCHS)
    val_loss_signal:        Signal =    Signal(id = "val_loss",       unit = Clock.EPOCHS)
    val_accuracy_signal:    Signal =    Signal(id = "val_accuracy",   unit = Clock.EPOCHS)

    # Route logger output safely around active progress bars for the whole training process.
    with logging_redirect_tqdm(loggers = [logger.parent]):

        # Initialize persistent, whole-run epoch progress bar.
        training_bar = tqdm(
            total =     epochs,
            colour =    "magenta",
            desc =      "Training",
            unit =      "epoch",
            position =  1,
            leave =     False
        )

        # For each epoch prescribed...
        for epoch in range(1, epochs + 1):

            # Initialize ephemeral, per-epoch batch progress bar.
            epoch_bar = tqdm(
                total =     len(dataset.train_loader) + len(dataset.test_loader),
                colour =    "cyan",
                desc =      f"Epoch {epoch}/{epochs}",
                unit =      "batch",
                position =  0,
                leave =     False
            )

            # Initialize metric trackers.
            train_total_loss, train_correct, train_total = 0, 0, 0
            val_total_loss,   val_correct,   val_total   = 0, 0, 0

            # Place network in training mode.
            network.train(); epoch_bar.set_postfix(status = "Training")

            # For each batch in the training dataset...
            for samples, targets in dataset.train_loader:

                # Place samples and targets on device.
                samples, targets = samples.to(device), targets.to(device)

                # Forward pass.
                with autocast(device_type = device.type, enabled = device.type == "cuda"):
                    predictions: Tensor = network(samples)

                    # Compute loss.
                    loss: Tensor = cross_entropy(input = predictions, target = targets)

                # Back propagation.
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                # Update metric trackers.
                train_total_loss += loss.item()
                _, predictions    = predictions.max(dim = 1)
                train_correct    += predictions.eq(targets).sum().item()
                train_total      += targets.size(0)

                # Advance batch progress.
                epoch_bar.update(1)

            # Place network in evaluation mode.
            network.eval(); epoch_bar.set_postfix(status = "Validating")

            # For each batch in the test dataset...
            for samples, targets in dataset.test_loader:

                # Place samples and targets on device.
                samples, targets = samples.to(device), targets.to(device)

                # Forward pass.
                with no_grad(), autocast(device_type = device.type, enabled = device.type == "cuda"):
                    predictions: Tensor = network(samples)

                    # Compute loss.
                    loss: Tensor = cross_entropy(input = predictions, target = targets)

                # Update metric trackers.
                val_total_loss += loss.item()
                _, predictions  = predictions.max(dim = 1)
                val_correct    += predictions.eq(targets).sum().item()
                val_total      += targets.size(0)

                # Advance batch progress.
                epoch_bar.update(1)

            # Close this epoch's ephemeral batch bar.
            epoch_bar.close()

            # Compute average accuracy & loss.
            train_accuracy: float =                 round(train_correct / train_total, 4)
            train_loss:     float =                 round(train_total_loss / len(dataset.train_loader), 4)
            val_accuracy:   float =                 round(val_correct / val_total, 4)
            val_loss:       float =                 round(val_total_loss / len(dataset.test_loader), 4)

            # Collect observations    .
            observations:   List[Observation] = [
                                                    Observation(signal = train_loss_signal,     value = train_loss,     step = epoch),
                                                    Observation(signal = train_accuracy_signal, value = train_accuracy, step = epoch),
                                                    Observation(signal = val_loss_signal,       value = val_loss,       step = epoch),
                                                    Observation(signal = val_accuracy_signal,   value = val_accuracy,   step = epoch)
                                                ]

            # Record epoch observations.
            train_record.record(observations)

            # If active policy needs per-sample loss telemetry, evaluate the full dataset for it.
            if dataset.requires_sample_losses: observations.append(
                                                    Observation(
                                                        signal =    Signal(
                                                                        id =    "sample_losses",
                                                                        unit =  Clock.EPOCHS
                                                                    ),
                                                        value =     sample_losses(
                                                                        network =     network,
                                                                        train_data =  dataset.train_data,
                                                                        batch_size =  dataset.batch_size,
                                                                        device =      device
                                                                    ),
                                                        step =      epoch
                                                    )
                                                )

            # Advance any active curriculum policy.
            dataset.step(
                progress =      Progress(epochs = epoch),
                budget =        Budget(clock = Clock.EPOCHS, limit = epochs),
                observations =  observations
            )

            # Log epoch results - safely interleaves with active bars via logging_redirect_tqdm.
            logger.info(
                f"Epoch {epoch:3}/{epochs}: "
                f"Train Accuracy = {train_accuracy:.4f}; "
                f"Train Loss = {train_loss:.4f}; "
                f"Validation Accuracy = {val_accuracy:.4f}; "
                f"Validation Loss = {val_loss:.4f}"
            )

            # Advance epoch progress.
            training_bar.update(1)

            # Anneal learning rate schedule.
            scheduler.step()

        # Close the whole-run epoch bar.
        training_bar.close()

    # Save model weights.
    network.save_weights(path = train_record.weights_path)

    # Save run record.
    train_record.save()

    # Update leaderboard.
    build_leaderboard(results_path = output_path)

    # Communicate weights location.
    logger.info(f"Weights saved to {train_record.weights_path}")

    # Provide run summary.
    return train_record.summary