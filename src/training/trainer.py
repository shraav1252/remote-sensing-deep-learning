from src.utils.training_artifacts import save_training_artifacts
from src.utils.checkpoint import save_checkpoint
from src.training.engine import (
    train_one_epoch,
    validate_one_epoch,
)


class Trainer:

    def __init__(
        self,
        model,
        criterion,
        optimizer,
        scheduler,
        device,
        experiment,
    ):

        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.experiment = experiment

    def fit(
        self,
        train_loader,
        val_loader,
        epochs,
    ):

        self.model.to(self.device)

        history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

        best_val_acc = 0.0

        for epoch in range(epochs):

            train_loss, train_acc = train_one_epoch(
                self.model,
                train_loader,
                self.criterion,
                self.optimizer,
                self.device,
            )

            val_loss, val_acc = validate_one_epoch(
                self.model,
                val_loader,
                self.criterion,
                self.device,
            )

            if self.scheduler is not None:
                self.scheduler.step()

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            save_training_artifacts(
                history,
                epoch,
                self.experiment["outputs"],
            )

            if val_acc > best_val_acc:

                best_val_acc = val_acc

                save_checkpoint(
                    self.model,
                    epoch,
                    val_acc,
                    self.experiment["checkpoints"],
                )

            print(f"\nEpoch [{epoch + 1}/{epochs}]")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Train Acc : {train_acc:.4f}")
            print(f"Val Loss  : {val_loss:.4f}")
            print(f"Val Acc   : {val_acc:.4f}")

        return history