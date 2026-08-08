import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from src.models.builder import build_model
from src.training.dataloader import get_dataloaders
from src.training.trainer import Trainer
from src.utils.history import save_history
from src.utils.logger import save_training_log
from src.utils.plots import plot_training_curves
from src.evaluation.evaluator import evaluate
from src.utils.load_checkpoint import load_best_model
from src.utils.experiment import create_experiment

from src.utils.config import load_config
from src.utils.device import get_device
from src.utils.seed import set_seed


def main():

    # -------------------------
    # Load Config
    # -------------------------
    parser = argparse.ArgumentParser(
        description="Train a classification model"
    )

    parser.add_argument(
        "--config",
        default="resnet18.yaml",
        help="Configuration file inside configs/"
    )

    args = parser.parse_args()

    config = load_config(args.config)

    experiment = create_experiment(config)

    # -------------------------
    # Seed
    # -------------------------
    set_seed(config["seed"])

    # -------------------------
    # Device
    # -------------------------
    device = get_device()

    print(f"\nUsing Device: {device}")

    # -------------------------
    # Data
    # -------------------------
    train_loader, val_loader, test_loader = get_dataloaders(
        batch_size=config["training"]["batch_size"]
    )

    # -------------------------
    # Model
    # -------------------------
    model = build_model(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
    )

    # -------------------------
    # Loss
    # -------------------------
    criterion = nn.CrossEntropyLoss()

    # -------------------------
    # Optimizer
    # -------------------------
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    # -------------------------
    # Scheduler
    # -------------------------
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=config["scheduler"]["step_size"],
        gamma=config["scheduler"]["gamma"],
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        experiment=experiment,
    )

    history = trainer.fit(
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=config["training"]["epochs"],
    )

    model = load_best_model(model, device)

    test_loss, test_acc = evaluate(
        model,
        test_loader,
        criterion,
        device,
    )

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Test Loss : {test_loss:.4f}")
    print(f"Test Acc  : {test_acc:.4f}")


if __name__ == "__main__":
    main()

