from src.models.builder import build_model
from src.benchmark.model_stats import get_model_statistics


model = build_model(
    model_name="resnet50",
    num_classes=10,
)

stats = get_model_statistics(model)

print(stats)