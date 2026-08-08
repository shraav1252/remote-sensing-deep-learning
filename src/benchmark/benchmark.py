"""
Benchmark Runner
"""

from src.utils.config import load_config
from src.utils.device import get_device

from src.models.builder import build_model
from src.training.dataloader import get_dataloaders

from src.utils.experiment import create_experiment
from src.utils.checkpoint import load_checkpoint

from src.evaluation.evaluator import evaluate_model
from src.benchmark.model_stats import get_model_statistics
from src.benchmark.inference import measure_inference_time
from src.benchmark.csv_report import save_benchmark_results
from src.benchmark.plots import create_benchmark_plots


def benchmark(config_name):

    # -------------------------
    # Config
    # -------------------------

    config = load_config(config_name)

    # -------------------------
    # Device
    # -------------------------

    device = get_device()

    # -------------------------
    # Experiment
    # -------------------------

    experiment = create_experiment(config)

    # -------------------------
    # Data
    # -------------------------

    _, _, test_loader = get_dataloaders(
        batch_size=config["training"]["batch_size"]
    )

    # -------------------------
    # Model
    # -------------------------

    model = build_model(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
    )

    # -------------------------
    # Load Best Checkpoint
    # -------------------------

    model = load_checkpoint(
        model,
        experiment["checkpoints"],
        device,
    )

    # -------------------------
    # Evaluation
    # -------------------------

    metrics = evaluate_model(
        model,
        test_loader,
        device,
    )

    # -------------------------
    # Model Statistics
    # -------------------------

    stats = get_model_statistics(
        model
    )

    # -------------------------
    # Inference Time
    # -------------------------

    inference_time = measure_inference_time(
        model,
        device,
    )

    # -------------------------
    # Print Results
    # -------------------------

    print("\n========== Benchmark ==========")

    print(f"Model      : {config['model']['name']}")
    print(f"Accuracy   : {metrics['accuracy']:.4f}")
    print(f"Precision  : {metrics['precision']:.4f}")
    print(f"Recall     : {metrics['recall']:.4f}")
    print(f"F1 Score   : {metrics['f1_score']:.4f}")

    print(f"Parameters : {stats['total_parameters']:,}")
    print(f"Model Size : {stats['model_size_mb']:.2f} MB")

    print(f"Inference  : {inference_time:.2f} ms")

    return {
        "model": config["model"]["name"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "parameters": stats["total_parameters"],
        "model_size": stats["model_size_mb"],
        "inference_time": inference_time,
    }


if __name__ == "__main__":

    configs = [
        "resnet18.yaml",
        "resnet50.yaml",
        "efficientnet_b0.yaml",
        "convnext_tiny.yaml",
    ]

    results = []

    for config in configs:

        print("\n" + "=" * 70)

        result = benchmark(config)

        results.append(result)

    from pathlib import Path

    output_dir = Path("benchmark")
    output_dir.mkdir(exist_ok=True)

    save_benchmark_results(
        results,
        output_dir,
    )

    create_benchmark_plots(
        results,
        output_dir,
    )