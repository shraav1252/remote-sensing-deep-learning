from src.models.builder import build_model
from src.benchmark.inference import measure_inference_time
from src.utils.device import get_device


device = get_device()

model = build_model(
    model_name="resnet50",
    num_classes=10,
)

time_ms = measure_inference_time(
    model,
    device,
)

print(f"\nAverage Inference Time: {time_ms:.2f} ms")