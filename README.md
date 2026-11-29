# CS6886W Assignment 2 — MobileNetV2 Compression

## Setup (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If CUDA-enabled PyTorch and Torchvision are already installed and working, retain them and install only the remaining dependencies.

## Baseline
```powershell
python -m training.train --config configs/baseline.yaml
```

The starter uses CIFAR-10, random crop, horizontal flip, resize to 96x96, and CIFAR-10 normalization. The compression module provides hand-written symmetric uniform fake quantization and a weight-storage estimator. It is a starting implementation: activation quantization still needs to be inserted into the model forward path, and actual packed in-memory storage must be distinguished from FP32 fake-quantized tensors. Complete at least 8 distinct experiments and create the W&B Parallel Coordinates chart required by the assignment. Report only measured results.
