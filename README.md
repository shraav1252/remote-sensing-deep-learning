# 🛰️ Deep Learning-Based Scene Classification and Segmentation for Remote Sensing Imagery

<p align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Torchvision](https://img.shields.io/badge/Torchvision-Latest-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Status](https://img.shields.io/badge/Status-Active-success)
![License](https://img.shields.io/badge/License-MIT-green)

</p>

---

## 📖 Project Overview

This project presents a modular deep learning framework for **remote sensing image analysis**, focusing on both **scene classification** and **semantic segmentation**.

The framework has been designed with research reproducibility and scalability in mind. It supports multiple deep learning architectures, automated benchmarking, experiment management, checkpointing, visualization, and deployment through an interactive dashboard.

Current implementation focuses on **scene classification**, while the segmentation pipeline is under active development.

---

# ✨ Features

## 🛰 Scene Classification

- ResNet18
- ResNet50
- EfficientNet-B0
- ConvNeXt-Tiny

---

## 📊 Automatic Benchmarking

The framework automatically computes:

- Accuracy
- Precision
- Recall
- F1 Score
- Parameter Count
- Model Size
- Inference Time

---

## 📈 Visualization

Automatic generation of:

- Training Loss Curves
- Validation Accuracy Curves
- Benchmark Comparison Charts
- CSV Benchmark Reports

---

## ⚙ Experiment Management

- YAML-based configuration
- Automatic experiment folders
- Checkpoint saving
- Training history
- CSV logging
- Model benchmarking

---

## 🔍 Explainability

- Grad-CAM
- Captum

---

## 🚀 Deployment

Interactive dashboard built using **Streamlit**.

---

# 🏗 Project Architecture

```
Dataset
      │
      ▼
Preprocessing
      │
      ▼
Data Augmentation
      │
      ▼
Model Training
      │
      ▼
Checkpointing
      │
      ▼
Evaluation
      │
      ▼
Benchmarking
      │
      ▼
Visualization
      │
      ▼
Dashboard
```

---

# 📂 Project Structure

```
remote-sensing-deep-learning
│
├── benchmark/
│   ├── benchmark_results.csv
│   ├── accuracy_comparison.png
│   ├── f1_comparison.png
│   ├── parameter_comparison.png
│   ├── model_size_comparison.png
│   └── inference_time_comparison.png
│
├── configs/
│
├── dashboard/
│
├── src/
│   ├── benchmark/
│   ├── datasets/
│   ├── evaluation/
│   ├── explainability/
│   ├── inference/
│   ├── models/
│   ├── preprocessing/
│   ├── training/
│   └── utils/
│
├── requirements.txt
└── README.md
```

---

# 🗂 Dataset

Current dataset:

- **EuroSAT**

Dataset contains **27,000+** satellite images across **10 land-use classes**:

- Annual Crop
- Forest
- Herbaceous Vegetation
- Highway
- Industrial
- Pasture
- Permanent Crop
- Residential
- River
- Sea/Lake

---

# 🤖 Classification Models

| Model | Status |
|--------|--------|
| ResNet18 | ✅ |
| ResNet50 | ✅ |
| EfficientNet-B0 | ✅ |
| ConvNeXt-Tiny | ✅ |

---

# 🧩 Segmentation Models (Upcoming)

| Model | Status |
|--------|--------|
| U-Net | 🚧 |
| DeepLabV3+ | 🚧 |
| SegFormer | 🚧 |

---

# 📊 Benchmark Results

| Model | Accuracy | Precision | Recall | F1 Score | Parameters | Size (MB) |
|--------|----------|-----------|--------|-----------|------------|-----------|
| ResNet18 | 94.02% | 94.30% | 94.02% | 93.98% | 11.18M | 42.73 |
| ResNet50 | 95.60% | 95.68% | 95.60% | 95.63% | 23.53M | 90.05 |
| EfficientNet-B0 | **97.01%** | **97.10%** | **97.01%** | **97.03%** | **4.02M** | **15.62** |
| ConvNeXt-Tiny | 94.67% | 94.79% | 94.67% | 94.67% | 27.83M | 106.22 |

---

# 📈 Benchmark Visualizations

The framework automatically generates:

- Accuracy Comparison
- F1 Score Comparison
- Parameter Comparison
- Model Size Comparison
- Inference Time Comparison

Generated figures are stored inside:

```
benchmark/
```

---

# ⚙ Installation

Clone the repository:

```bash
git clone https://github.com/shraav1252/remote-sensing-deep-learning.git
```

Move into the project:

```bash
cd remote-sensing-deep-learning
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate:

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🚀 Training

Example:

```bash
python -m src.training.train_classification --config resnet18.yaml
```

Train another model:

```bash
python -m src.training.train_classification --config efficientnet_b0.yaml
```

---

# 📊 Benchmark

Run:

```bash
python -m src.benchmark.benchmark
```

Outputs:

- CSV report
- Benchmark plots
- Performance metrics

---

# 🖥 Dashboard

Launch the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

---

# 🛠 Tech Stack

### Languages

- Python

### Deep Learning

- PyTorch
- Torchvision

### Data Processing

- NumPy
- Pandas

### Visualization

- Matplotlib

### Dashboard

- Streamlit

### Configuration

- YAML

### Explainability

- Grad-CAM
- Captum

---

# 🚀 Future Work

- Semantic Segmentation Pipeline
- U-Net
- DeepLabV3+
- SegFormer
- ONNX Export
- Docker Deployment
- TensorBoard Integration
- Mixed Precision Training
- Hyperparameter Optimization
- Model Quantization
- Web Deployment

---

# 📚 Research

This repository accompanies the research project:

**Deep Learning-Based Scene Classification and Segmentation for Remote Sensing Imagery**

The framework is being developed as part of an undergraduate research project focusing on scalable and reproducible deep learning workflows for satellite imagery analysis.

---

# 👩‍💻 Author

**Mallaram Shraavya**

B.Tech Computer Science & Engineering (Data Science)

Institute of Aeronautical Engineering, Hyderabad

GitHub: https://github.com/shraav1252

---

# ⭐ Support

If you find this project useful:

⭐ Star the repository

🍴 Fork the repository

🐛 Open an issue for suggestions or bug reports.
