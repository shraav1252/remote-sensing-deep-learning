
import time
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

from src.models.builder import build_model
from src.training.dataloader import get_dataloaders
from src.evaluation.evaluator import evaluate
from src.utils.config import load_config
from src.utils.device import get_device


def main():
    project_root = Path(__file__).resolve().parents[2]
    device = get_device()

    print(f"Using device: {device}")

    _, _, test_loader = get_dataloaders(batch_size=32)
    criterion = nn.CrossEntropyLoss()

    model_names = [
        "resnet18",
        "resnet50",
        "convnext_tiny",
        "efficientnet_b0",
    ]

    results = []

    for name in model_names:
        print(f"\nEvaluating {name}...")

        config = load_config(f"{name}.yaml")
        checkpoint_path = (
            project_root / "experiments" / name
            / "checkpoints" / "best_model.pth"
        )

        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            continue

        model = build_model(
            model_name=config["model"]["name"],
            num_classes=config["model"]["num_classes"],
            pretrained=False,
        )

        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        all_true = []
        all_pred = []
        elapsed = 0.0
        total_images = 0

        with torch.inference_mode():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)

                # Warm up the GPU before timing.
                if device.type == "cuda":
                    for _ in range(2):
                        model(images)
                    torch.cuda.synchronize()

                start = time.perf_counter()
                outputs = model(images)

                if device.type == "cuda":
                    torch.cuda.synchronize()

                elapsed += time.perf_counter() - start

                predictions = outputs.argmax(dim=1)
                all_true.extend(labels.cpu().tolist())
                all_pred.extend(predictions.cpu().tolist())
                total_images += images.size(0)

        precision = precision_score(
            all_true, all_pred, average="weighted", zero_division=0
        )
        recall = recall_score(
            all_true, all_pred, average="weighted", zero_division=0
        )
        f1 = f1_score(
            all_true, all_pred, average="weighted", zero_division=0
        )

        avg_ms = elapsed / total_images * 1000
        throughput = total_images / elapsed if elapsed else 0

        results.append({
            "model": name,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "weighted_precision": precision,
            "weighted_recall": recall,
            "weighted_f1": f1,
            "avg_inference_ms_per_image": avg_ms,
            "images_per_second": throughput,
        })

        print(f"Test accuracy: {test_acc * 100:.2f}%")
        print(f"Weighted F1:   {f1:.4f}")
        print(f"Avg inference: {avg_ms:.3f} ms/image")
        print(f"Throughput:    {throughput:.2f} images/sec")

    if results:
        output_dir = project_root / "experiments" / "benchmark"
        output_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame(results)
        output_file = output_dir / "classification_benchmark.csv"
        df.to_csv(output_file, index=False)

        print("\n========== FINAL BENCHMARK ==========")
        print(df.to_string(index=False))
        print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
