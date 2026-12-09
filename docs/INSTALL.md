# Installation

Use Python 3.10, a C++ compiler, CMake, Ninja, and a CUDA toolkit providing
`nvcc`. NeRF/Flying and Angelo use separate environments because they require
different nerfacc APIs.

## NeRF and Flying

```bash
conda create -n spor-nerf python=3.10 -y
conda activate spor-nerf
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r environments/nerf/requirements-runtime.txt
python -m pip install -r environments/flying/requirements-runtime.txt
python -m pip install torch-scatter==2.1.2 --only-binary=torch-scatter \
  --find-links https://data.pyg.org/whl/torch-2.7.0+cu118.html
python -m pip install setuptools wheel ninja
export TCNN_CUDA_ARCHITECTURES=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/tiny-cuda-nn@749dd70c5afc5a9dadb85e5652ed65d55e0ba187#subdirectory=bindings/torch'
python tools/check_environment.py --method nerf --gpu 0 --require-gpu
python tools/check_environment.py --method flying --gpu 0 --require-gpu
```

The `cu118` profile above is for CUDA 11.8-capable NVIDIA hardware, including
RTX 30-series GPUs. Check `nvcc --version` and use the matching CUDA toolkit
when building the extensions.

## Angelo

```bash
conda create -n spor-angelo python=3.10 -y
conda activate spor-angelo
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r environments/angelo/requirements-runtime.txt
python -m pip install torch-scatter==2.1.2 --only-binary=torch-scatter \
  --find-links https://data.pyg.org/whl/torch-2.7.0+cu118.html
python -m pip install setuptools wheel ninja
export TCNN_CUDA_ARCHITECTURES=$(python -c 'import torch; print("%d%d" % torch.cuda.get_device_capability(0))')
python -m pip install --no-build-isolation \
  'git+https://github.com/NVlabs/tiny-cuda-nn@749dd70c5afc5a9dadb85e5652ed65d55e0ba187#subdirectory=bindings/torch'
python tools/check_environment.py --method angelo --gpu 0 --require-gpu
```

## Evaluation

```bash
conda create -n spor-eval python=3.10 -y
conda activate spor-eval
python -m pip install -r environments/evaluation_cpu.txt
python -m unittest discover -s tests -v
```

LPIPS uses the pretrained VGG network and its LPIPS weights. Its first
initialization downloads the model weights through torchvision/LPIPS.
Subsequent evaluations reuse the local weight cache.

## Windows with WSL2

Run the Linux commands inside WSL2. Keep the repository, environments, caches,
and training outputs in the WSL Linux filesystem. Dataset ZIPs on a Windows
drive can be read using a path such as `/mnt/e/SPOR`.
Use the Windows NVIDIA driver exposed to WSL; do not install a Linux NVIDIA
display driver inside WSL. The CUDA toolkit inside WSL provides the compiler.

Installation references:

- [Microsoft WSL installation](https://learn.microsoft.com/en-us/windows/wsl/install)
- [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)
- [PyTorch versioned installation commands](https://pytorch.org/get-started/previous-versions/)
- [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn)
