from pathlib import Path

import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.models.builder import build_model
from src.training.dataloader import get_dataloaders
from src.utils.config import load_config
from src.utils.device import get_device


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS = [
    "resnet18",
    "resnet50",
    "convnext_tiny",
    "efficientnet_b0",
]


def main():
    device = get_device()
    print(f"Using device: {device}")

    # Load the test dataset once and reuse it for all models.
    _, _, test_loader = get_dataloaders(batch_size=32)

    results = {}

    for model_name in MODELS:
        print(f"\nEvaluating {model_name}...")

        config = load_config(str(PROJECT_ROOT / "configs" / f"{model_name}.yaml"))

        model = build_model(
            model_name=config["model"]["name"],
            num_classes=config["model"]["num_classes"],
            pretrained=False,
        ).to(device)

        checkpoint_path = (
            PROJECT_ROOT
            / "experiments"
            / model_name
            / "checkpoints"
            / "best_model.pth"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        y_true = []
        y_pred = []

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)

                outputs = model(images)
                predictions = outputs.argmax(dim=1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())

        class_names = test_loader.dataset.classes

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
        )

        results[model_name] = (cm, class_names)

        accuracy = (
            sum(
                actual == predicted
                for actual, predicted in zip(y_true, y_pred)
            )
            / len(y_true)
        ) * 100

        print(f"{model_name} accuracy: {accuracy:.2f}%")

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Create one figure containing all four confusion matrices.
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))
    axes = axes.flatten()

    for ax, model_name in zip(axes, MODELS):
        cm, class_names = results[model_name]

        # Normalize each row to percentages for easier comparison.
        row_totals = cm.sum(axis=1, keepdims=True)

        cm_percent = (
            cm.astype(float)
            / row_totals.clip(min=1)
        ) * 100

        sns.heatmap(
            cm_percent,
            annot=cm,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            ax=ax,
            cbar=True,
        )

        ax.set_title(model_name.replace("_", " ").title(), fontsize=14)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        "EuroSAT Classification — Confusion Matrix Comparison",
        fontsize=20,
        fontweight="bold",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    output_dir = PROJECT_ROOT / "experiments" / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "classification_confusion_matrix.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nConfusion matrix saved to:\n{output_path}")

    plt.show()


if __name__ == "__main__":
    main()