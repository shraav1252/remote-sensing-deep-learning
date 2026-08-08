"""
Benchmark CSV Report
"""

from pathlib import Path
import csv


def save_benchmark_results(results, output_dir):

    output_file = output_dir / "benchmark_results.csv"

    with open(output_file, "w", newline="") as csvfile:

        writer = csv.writer(csvfile)

        writer.writerow([
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "Parameters",
            "Model Size (MB)",
            "Inference Time (ms)",
        ])

        for result in results:

            writer.writerow([
                result["model"],
                result["accuracy"],
                result["precision"],
                result["recall"],
                result["f1_score"],
                result["parameters"],
                result["model_size"],
                result["inference_time"],
            ])

    print(
        f"\n✅ Benchmark CSV saved to:\n{output_file}"
    )