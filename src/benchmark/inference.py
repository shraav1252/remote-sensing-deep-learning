"""
Inference Speed Benchmark
"""

import time
import torch


@torch.no_grad()
def measure_inference_time(
    model,
    device,
    input_size=(1, 3, 64, 64),
    repetitions=100,
):
    """
    Measure average inference time in milliseconds.
    """

    model.to(device)
    model.eval()

    dummy_input = torch.randn(input_size).to(device)

    # Warm-up
    for _ in range(10):
        _ = model(dummy_input)

    start = time.perf_counter()

    for _ in range(repetitions):
        _ = model(dummy_input)

    end = time.perf_counter()

    avg_time = (end - start) / repetitions

    return avg_time * 1000