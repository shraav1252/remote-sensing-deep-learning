import torch
import torch.optim as optim
from pathlib import Path

from src.datasets.deepglobe_segmentation import (
    get_segmentation_dataloaders,
)

from src.models.unet import UNet

from src.training.segmentation_loss import (
    CombinedSegmentationLoss,
)

from src.utils.device import get_device
from src.utils.seed import set_seed
from src.utils.config import load_config
from src.utils.experiment import create_experiment
from src.utils.checkpoint import save_checkpoint


# --------------------------------------------------
# Validation
# --------------------------------------------------

def validate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            loss = criterion(
                logits,
                masks,
            )

            total_loss += loss.item()
            batches += 1

    return total_loss / batches


# --------------------------------------------------
# Training
# --------------------------------------------------

def train(
    config_name="unet.yaml",
):

    # --------------------------------------------------
    # Config
    # --------------------------------------------------

    config = load_config(
        config_name
    )

    # --------------------------------------------------
    # Seed
    # --------------------------------------------------

    set_seed(
        config["seed"]
    )

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = get_device()

    print(
        f"\nUsing Device: {device}"
    )

    # --------------------------------------------------
    # Experiment
    # --------------------------------------------------

    experiment = create_experiment(
        config
    )

    checkpoint_dir = Path(
        experiment["checkpoints"]
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # Data
    # --------------------------------------------------

    (
        train_loader,
        val_loader,
        test_loader,
    ) = get_segmentation_dataloaders(
        batch_size=config["training"]["batch_size"],
        patch_size=config["dataset"]["patch_size"],
        patches_per_image=config["dataset"]["patches_per_image"],
        seed=config["seed"],
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = UNet(
        in_channels=config["model"]["in_channels"],
        num_classes=config["model"]["num_classes"],
        base_channels=config["model"].get(
            "base_channels",
            32,
        ),
    )

    model.to(device)

    print(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters()):,}"
    )

    # --------------------------------------------------
    # Class Weights
    # --------------------------------------------------

    class_weights = torch.tensor(
        [
            0.8889,
            0.4341,
            1.1061,
            0.9799,
            1.5171,
            1.0739,
            0.0,
        ],
        dtype=torch.float32,
        device=device,
    )

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    criterion = CombinedSegmentationLoss(
        class_weights=class_weights,
        ce_weight=config["loss"]["ce_weight"],
        dice_weight=config["loss"]["dice_weight"],
        ignore_index=config["loss"]["ignore_index"],
    )

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    # --------------------------------------------------
    # Training State
    # --------------------------------------------------

    best_val_loss = float("inf")

    patience = config.get(
        "early_stopping",
        {},
    ).get(
        "patience",
        4,
    )

    min_delta = config.get(
        "early_stopping",
        {},
    ).get(
        "min_delta",
        0.001,
    )

    early_stopping_counter = 0

    history = {
        "train_loss": [],
        "val_loss": [],
    }

    # --------------------------------------------------
    # Training Loop
    # --------------------------------------------------

    for epoch in range(
        config["training"]["epochs"]
    ):

        model.train()

        total_loss = 0.0
        batches = len(train_loader)

        for batch_idx, (
            images,
            masks,
        ) in enumerate(train_loader):

            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            logits = model(images)

            loss = criterion(
                logits,
                masks,
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            # Progress update
            if (
                batch_idx + 1
            ) % 100 == 0:

                print(
                    f"Epoch [{epoch + 1}/"
                    f"{config['training']['epochs']}] "
                    f"Batch [{batch_idx + 1}/"
                    f"{batches}] "
                    f"Loss: {loss.item():.4f}"
                )

        train_loss = (
            total_loss / batches
        )

        # --------------------------------------------------
        # Validation
        # --------------------------------------------------

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device,
        )

        history["train_loss"].append(
            train_loss
        )

        history["val_loss"].append(
            val_loss
        )

        # --------------------------------------------------
        # Epoch Results
        # --------------------------------------------------

        print(
            f"\nEpoch [{epoch + 1}/"
            f"{config['training']['epochs']}]"
        )

        print(
            f"Train Loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Val Loss  : "
            f"{val_loss:.4f}"
        )

        # --------------------------------------------------
        # Save Last Checkpoint
        # --------------------------------------------------

        save_checkpoint(
            model,
            epoch,
            val_loss,
            checkpoint_dir,
            optimizer=optimizer,
            checkpoint_name="last_checkpoint.pth",
            metric_name="val_loss",
        )

        # --------------------------------------------------
        # Best Model
        # --------------------------------------------------

        if (
            val_loss
            < best_val_loss - min_delta
        ):

            best_val_loss = val_loss

            early_stopping_counter = 0

            save_checkpoint(
                model,
                epoch,
                val_loss,
                checkpoint_dir,
                optimizer=optimizer,
                checkpoint_name="best_model.pth",
                metric_name="val_loss",
            )

            print(
                "✅ New best model saved."
            )

        else:

            early_stopping_counter += 1

            print(
                f"Early stopping counter: "
                f"{early_stopping_counter}/"
                f"{patience}"
            )

        # --------------------------------------------------
        # Save History
        # --------------------------------------------------

        output_dir = Path(
            experiment["outputs"]
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        history_path = (
            output_dir
            / "segmentation_history.pt"
        )

        torch.save(
            history,
            history_path,
        )

        # --------------------------------------------------
        # Early Stopping
        # --------------------------------------------------

        if (
            early_stopping_counter
            >= patience
        ):

            print(
                "\n🛑 Early stopping triggered."
            )

            break

    print(
        "\n========== TRAINING COMPLETE =========="
    )

    print(
        f"Best Validation Loss: "
        f"{best_val_loss:.4f}"
    )

    return model


# --------------------------------------------------
# Main
# --------------------------------------------------

if __name__ == "__main__":

    train(
        "unet.yaml"
    )