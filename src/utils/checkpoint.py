from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)


def save_checkpoint(model, epoch, val_acc, checkpoint_dir):

    checkpoint_path = checkpoint_dir / "best_model.pth"

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "val_accuracy": val_acc,
        },
        checkpoint_path,
    )

    print(
        f"\n✅ Best model saved "
        f"(Epoch {epoch+1}, Val Acc: {val_acc:.4f})"
    )

    print(f"Saved to:\n{checkpoint_path}")


def load_checkpoint(model, checkpoint_dir, device):
    """
    Load the best saved model checkpoint.
    """

    checkpoint_path = checkpoint_dir / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        f"\n✅ Loaded checkpoint from Epoch "
        f"{checkpoint['epoch'] + 1}"
    )

    print(
        f"Validation Accuracy: "
        f"{checkpoint['val_accuracy']:.4f}"
    )

    return model