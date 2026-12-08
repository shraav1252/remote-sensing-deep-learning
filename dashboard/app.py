
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.builder import build_model
from src.models.unet import UNet


# =========================================================
# Configuration
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = [
    "Annual Crop",
    "Forest",
    "Herbaceous Vegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "Permanent Crop",
    "Residential",
    "River",
    "Sea Lake",
]

SEGMENTATION_CLASSES = [
    "Water",
    "Dense forest",
    "Built-up",
    "Agriculture",
    "Barren land",
    "Fallow land",
    "Sparse forest",
]

# Consistent colors for segmentation masks
COLORS = np.array([
    [31, 119, 180],
    [44, 160, 44],
    [214, 39, 40],
    [255, 215, 0],
    [160, 120, 80],
    [255, 127, 14],
    [148, 103, 189],
    [80, 80, 80],  # ignored pixels
], dtype=np.uint8)

CLASSIFICATION_MODELS = {
    "EfficientNet-B0": "efficientnet_b0",
    "ConvNeXt-Tiny": "convnext_tiny",
    "ResNet50": "resnet50",
    "ResNet18": "resnet18",
}

MODEL_INFO = {
    "efficientnet_b0": {
        "accuracy": 98.5679,
        "f1": 0.985659,
    },
    "convnext_tiny": {
        "accuracy": 98.2469,
        "f1": 0.982475,
    },
    "resnet50": {
        "accuracy": 97.8272,
        "f1": 0.978300,
    },
    "resnet18": {
        "accuracy": 97.1852,
        "f1": 0.971864,
    },
}


# =========================================================
# Cached model loading
# =========================================================

@st.cache_resource
def load_classifier(model_key):
    config_path = ROOT / "configs" / f"{model_key}.yaml"
    checkpoint_path = (
        ROOT / "experiments" / model_key
        / "checkpoints" / "best_model.pth"
    )

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    import yaml

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    model = build_model(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


@st.cache_resource
def load_segmenter():
    checkpoint_path = (
        ROOT / "checkpoints" / "segmentation"
        / "best_unet_sen2_lulc.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {checkpoint_path}"
        )

    model = UNet(
        in_channels=3,
        num_classes=7,
        base_channels=32,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict"),
    )

    if state_dict is None:
        raise KeyError("Model weights not found in U-Net checkpoint.")

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# =========================================================
# Utilities
# =========================================================

def colorize_mask(mask):
    mask = np.asarray(mask)
    output = np.zeros((*mask.shape, 3), dtype=np.uint8)

    for class_id in range(7):
        output[mask == class_id] = COLORS[class_id]

    output[mask == 255] = COLORS[7]
    return output
def _png_bytes(image):
    import io
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def load_benchmark_results():
    path = (
        ROOT / "experiments" / "benchmark"
        / "classification_benchmark.csv"
    )

    if not path.exists():
        return None

    return pd.read_csv(path)


def load_unet_results():
    path = (
        ROOT / "experiments" / "benchmark"
        / "unet_test_results.json"
    )

    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def classification_transform(image):
    # Matches the project's 64x64 RGB input size.
    # If training used additional normalization, use that same
    # preprocessing here before relying on prediction scores.
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])

    return transform(image.convert("RGB")).unsqueeze(0)


# =========================================================
# Page layout
# =========================================================

st.set_page_config(
    page_title="Remote Sensing AI",
    page_icon="🛰️",
    layout="wide",
)

st.title("🛰️ Remote Sensing Image Intelligence")
st.caption(
    "Deep learning for satellite scene classification "
    "and pixel-level land-cover segmentation."
)

page = st.sidebar.radio(
    "Navigation",
    ["Home", "Classification", "Segmentation", "Evaluation"],
)

st.sidebar.divider()
st.sidebar.write(f"**Device:** {DEVICE.type.upper()}")
st.sidebar.caption("Models load from saved checkpoints.")


# =========================================================
# Home
# =========================================================

if page == "Home":
    st.header("Project Overview")

    st.write(
        "This project combines scene classification and semantic "
        "segmentation to analyze remote sensing imagery."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Scene Classification")
        st.write(
            "Predict one land-cover category for an entire image "
            "using a trained CNN model."
        )
        st.write(
            "**Available models:** ResNet18, ResNet50, "
            "ConvNeXt-Tiny and EfficientNet-B0."
        )

    with col2:
        st.subheader("Semantic Segmentation")
        st.write(
            "Predict a land-cover class for each pixel using "
            "the trained U-Net model."
        )
        st.write("**Output:** A color-coded seven-class mask.")

    st.divider()
    st.subheader("Classification benchmark")

    benchmark = load_benchmark_results()

    if benchmark is not None:
        st.dataframe(benchmark, use_container_width=True)
    else:
        st.info("The saved classification benchmark CSV was not found.")

    st.info(
        "Upload images on the Classification or Segmentation page "
        "to run inference with a saved model."
    )


# =========================================================
# Classification
# =========================================================

elif page == "Classification":
    st.header("Satellite Scene Classification")

    model_label = st.selectbox(
        "Choose a classification model",
        list(CLASSIFICATION_MODELS.keys()),
    )
    model_key = CLASSIFICATION_MODELS[model_label]

    uploaded_file = st.file_uploader(
        "Upload an RGB satellite image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="classification_upload",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        with left:
            st.image(image, caption="Uploaded image", use_container_width=True)

        if st.button("Classify image", type="primary"):
            try:
                with st.spinner("Running classification..."):
                    model = load_classifier(model_key)
                    tensor = classification_transform(image).to(DEVICE)

                    with torch.inference_mode():
                        logits = model(tensor)
                        probabilities = F.softmax(logits, dim=1)[0]

                    predicted_id = int(probabilities.argmax().item())
                    confidence = float(
                        probabilities[predicted_id].item()
                    )

                with right:
                    st.subheader("Prediction")
                    st.success(CLASS_NAMES[predicted_id])
                    st.metric("Model confidence", f"{confidence:.2%}")

                ranking = torch.topk(
                    probabilities,
                    k=min(5, len(CLASS_NAMES)),
                )

                probability_df = pd.DataFrame({
                    "Class": [
                        CLASS_NAMES[int(i)]
                        for i in ranking.indices.cpu()
                    ],
                    "Probability": [
                        float(v)
                        for v in ranking.values.cpu()
                    ],
                })

                st.subheader("Top predicted classes")
                st.bar_chart(
                    probability_df.set_index("Class")
                )

                st.caption(
                    "Confidence scores are model outputs, not "
                    "guaranteed probabilities of correctness."
                )

            except Exception as error:
                st.error(f"Classification failed: {error}")


# =========================================================
# Segmentation
# =========================================================

elif page == "Segmentation":
    st.header("Land-Cover Semantic Segmentation")

    st.write(
        "The U-Net model predicts one of seven land-cover classes "
        "for each pixel."
    )

    uploaded_file = st.file_uploader(
        "Upload an RGB satellite image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="segmentation_upload",
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded satellite image",
            width=350,
        )

        if st.button("Generate segmentation mask", type="primary"):
            try:
                with st.spinner("Generating segmentation..."):
                    model = load_segmenter()

                    # Match the training dataset's RGB tensor conversion.
                    resized = image.resize((64, 64))
                    image_array = np.asarray(
                        resized,
                        dtype=np.uint8,
                    )

                    tensor = (
                        torch.from_numpy(
                            image_array.transpose(2, 0, 1).copy()
                        ).float() / 255.0
                    ).unsqueeze(0).to(DEVICE)

                    with torch.inference_mode():
                        logits = model(tensor)
                        prediction = logits.argmax(dim=1)[0].cpu().numpy()

                mask_image = Image.fromarray(
                    colorize_mask(prediction)
                )

                original_display, mask_display = st.columns(2)

                with original_display:
                    st.image(
                        resized,
                        caption="Model input (64 × 64)",
                        use_container_width=True,
                    )

                with mask_display:
                    st.image(
                        mask_image,
                        caption="Predicted segmentation",
                        use_container_width=True,
                    )

                st.subheader("Class legend")

                legend_columns = st.columns(4)

                for i, class_name in enumerate(SEGMENTATION_CLASSES):
                    with legend_columns[i % 4]:
                        st.markdown(
                            f"<span style='display:inline-block;"
                            f"width:13px;height:13px;"
                            f"background:rgb{tuple(COLORS[i])};"
                            f"margin-right:7px;'></span>{class_name}",
                            unsafe_allow_html=True,
                        )


                        st.download_button(
                            "Download segmentation mask",
                            data=_png_bytes(mask_image),
                            file_name="segmentation_mask.png",
                            mime="image/png",
                            key=f"segmentation_mask_download_{i}"
                        )


                st.caption(
                    "The model operates on 64 × 64 pixels. "
                    "Predictions on arbitrary uploaded images may be "
                    "less reliable than predictions on the training "
                    "dataset distribution."
                )

            except Exception as error:
                st.error(f"Segmentation failed: {error}")


# =========================================================
# Evaluation
# =========================================================

elif page == "Evaluation":
    st.header("Model Evaluation")

    st.subheader("Scene classification benchmark")

    benchmark = load_benchmark_results()

    if benchmark is not None:
        st.dataframe(benchmark, use_container_width=True)

        if "test_accuracy" in benchmark.columns:
            chart_df = benchmark[["model", "test_accuracy"]].copy()
            chart_df["test_accuracy"] *= 100
            st.bar_chart(
                chart_df.set_index("model"),
                y="test_accuracy",
            )
    else:
        st.warning(
            "Classification benchmark results were not found. "
            "Run the existing benchmark script if needed."
        )

    st.divider()
    st.subheader("U-Net held-out test results")

    unet_results = load_unet_results()

    if unet_results is not None:
        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Pixel accuracy",
            f"{unet_results['pixel_accuracy']:.2%}",
        )
        metric2.metric(
            "Mean IoU",
            f"{unet_results['mean_iou']:.2%}",
        )
        metric3.metric(
            "Test loss",
            f"{unet_results['test_loss']:.6f}",
        )

        st.write("**Per-class IoU**")

        iou_df = pd.DataFrame(
            list(unet_results["per_class_iou"].items()),
            columns=["Class", "IoU"],
        )
        iou_df["IoU (%)"] = iou_df["IoU"] * 100
        st.dataframe(
            iou_df[["Class", "IoU (%)"]],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.warning(
            "U-Net test results were not found. "
            "Run the separate evaluation script first."
        )

    st.caption(
        "Classification and segmentation metrics use different "
        "evaluation tasks and should not be compared directly."
    )
