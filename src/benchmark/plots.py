from pathlib import Path
import matplotlib.pyplot as plt


COLORS = [
    "#4C78A8",   # ResNet18
    "#F58518",   # ResNet50
    "#54A24B",   # EfficientNet
    "#E45756",   # ConvNeXt
]


DISPLAY_NAMES = {
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def create_bar_plot(
    models,
    values,
    ylabel,
    title,
    output_file,
    value_format="{:.2f}",
):

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        models,
        values,
        color=COLORS,
        edgecolor="black",
    )

    plt.title(title, fontsize=15, fontweight="bold")
    plt.xlabel("Model", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)

    plt.grid(axis="y", linestyle="--", alpha=0.3)

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            value_format.format(value),
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
    )

    plt.close()


def create_benchmark_plots(results, output_dir):

    output_dir.mkdir(exist_ok=True)

    models = [
        DISPLAY_NAMES[r["model"]]
        for r in results
    ]

    create_bar_plot(
        models,
        [r["accuracy"] * 100 for r in results],
        "Accuracy (%)",
        "Model Accuracy Comparison",
        output_dir / "accuracy_comparison.png",
    )

    create_bar_plot(
        models,
        [r["f1_score"] * 100 for r in results],
        "F1 Score (%)",
        "Model F1 Score Comparison",
        output_dir / "f1_comparison.png",
    )

    create_bar_plot(
        models,
        [r["parameters"] / 1_000_000 for r in results],
        "Parameters (Millions)",
        "Model Parameters",
        output_dir / "parameter_comparison.png",
    )

    create_bar_plot(
        models,
        [r["model_size"] for r in results],
        "Model Size (MB)",
        "Model Size Comparison",
        output_dir / "model_size_comparison.png",
    )

    create_bar_plot(
        models,
        [r["inference_time"] for r in results],
        "Inference Time (ms)",
        "Inference Speed Comparison",
        output_dir / "inference_time_comparison.png",
    )

    print("\n✅ Publication-quality benchmark plots generated.")