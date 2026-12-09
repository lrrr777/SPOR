Training environment
====================

Use Linux and Python 3.10. Create separate environments for Angelo and the
other two methods: they require different nerfacc APIs. Install a compiler
and a CUDA toolkit compatible with the selected PyTorch build; tiny-cuda-nn
requires nvcc, not only a CUDA-enabled PyTorch wheel.

RTX3080 example (run from the code repository root)::

  conda create -n spor-nerf python=3.10 -y
  conda activate spor-nerf
  python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
  python -m pip install -r environments/nerf/requirements-runtime.txt
  python -m pip install torch-scatter==2.1.2 --only-binary=torch-scatter --find-links https://data.pyg.org/whl/torch-2.7.0+cu118.html
  python -m pip install setuptools wheel ninja
  TCNN_CUDA_ARCHITECTURES=86 python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/tiny-cuda-nn@749dd70c5afc5a9dadb85e5652ed65d55e0ba187#subdirectory=bindings/torch'

For Flying, use environments/flying/requirements-runtime.txt. For Angelo,
create a separate environment and use environments/angelo/requirements-runtime.txt
instead of the NeRF requirements; install the same matching PyTorch,
torch-scatter, and tiny-cuda-nn build. Do not install both nerfacc versions
into the same environment.

The pin above comes from the retained RTX3080 tiny-cuda-nn installation, not a
moving upstream branch. This is an installation recipe derived from retained
environments; a fresh installation has not yet been end-to-end certified.
The older upstream requirements.txt files are provenance copies, not these
SPOR runtime installation instructions.

RTX5090 requires an appropriate newer CUDA profile, such as the retained
PyTorch 2.7.1+cu128 environment, and extensions built for sm120. Do not install
the cu118/sm86 wheel profile above for that GPU. The local 5090 tiny-cuda-nn
installation came from a local source tree; its clean public build remains
to be validated. See environments/installed_version_snapshots.json.

Checks without starting training::

  python -c 'import torch, tinycudann, nerfacc; print(torch.__version__, torch.cuda.is_available())'
  python tools/check_configs.py

Upstream installation references:

* https://pytorch.org/get-started/previous-versions/ (PyTorch 2.7.1 profiles)
* https://github.com/rusty1s/pytorch_scatter (matching torch/CUDA wheels)
* https://github.com/NVlabs/tiny-cuda-nn (CUDA extension build)
