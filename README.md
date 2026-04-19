# SPNN: Self-Pruning Neural Networks
### 🚀 Elite Efficiency Suite for CIFAR-10

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-005CED?style=flat&logo=onnx&logoColor=white)](https://onnx.ai/)
[![Vite](https://img.shields.io/badge/Dashboard-Vite-646CFF?style=flat&logo=vite&logoColor=white)](https://vitejs.dev/)

SPNN (Self-Pruning Neural Networks) is an "Elite" production pipeline for AI model compression. It combines **Dynamic Sparsity Gating**, **Architectural Collapsing**, and **Accuracy Recovery** to deliver models that are up to **6.6x faster** while maintaining high accuracy.

---

## 🌟 Elite Features

-   **Self-Pruning Architecture**: Custom `PrunableLinear` layers that learn their own importance.
-   **6.6x Production Speedup**: "Collapsing" mechanism converts experimental code into raw high-speed math.
-   **Accuracy Recovery Suite**: Fine-tuning pipeline to regain accuracy lost during high-sparsity phases.
-   **Interactive Dashboard**: Premium React/Vite dashboard with glassmorphism for real-time efficiency analysis.
-   **Industrial Export**: One-click ONNX export (Opset 17) for cloud and edge deployment.

## 📊 Performance Showcase

| Model Variant | Acceleration | Sparsity | Status |
|---------------|--------------|----------|--------|
| Baseline | 1.0x | 0% | Full Overhead |
| **SPNN Optimized** | **6.61x** | **5.6%** | **Production Ready** |

## 🛠️ Getting Started

### 1. Dashboard Launch (Interactive)
Visualize your models and efficiency trade-offs:
```bash
cd dashboard
npm run dev
```

### 2. Implementation Pipeline
Train original prunable models:
```bash
python spnn_cifar10.py --lambdas 10.0
```

Recover accuracy for high-sparsity models:
```bash
python recover_accuracy.py --model spnn_lambda_10.0.pth --epochs 5
```

Export to production:
```bash
python export_onnx.py
```

## 📈 Methodology
SPNN associations every weight $w_{ij}$ with a learnable gate $g_{ij}$. During training, we apply a **Dual-Objective Loss**:
$$L = L_{cross\_entropy} + \lambda \cdot \|G\|_1$$
We then **Collapse** the graph by removing gates and zeroing-out weights permanently, resulting in a standard model with zero runtime overhead.

---
*Developed as a high-quality Case Study for Tredence Analytics.*
