from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = PROJECT_ROOT / "experiments" / "resnet18" / "checkpoints" / "best_model.pth"


def load_best_model(model, device):

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        f"\nLoaded Best Model "
        f"(Epoch {checkpoint['epoch']+1})"
    )

    return model