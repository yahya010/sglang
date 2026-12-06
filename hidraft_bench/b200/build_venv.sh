#!/bin/bash
set -e
source /data/ml4/hidraft/env.sh
cd $H
export SGLANG_BUILD_RUST_EXTS=mem_cache
rm -rf venv-sgl venv-bench
python3 -m venv venv-sgl
venv-sgl/bin/pip install -q -U pip uv
export VIRTUAL_ENV=$H/venv-sgl
venv-sgl/bin/uv pip install -e "sglang/python[all]" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu130
# CUDA 13 toolkit (nvcc + headers) from pip so JIT (flashinfer/tvm-ffi) matches torch's CUDA
venv-sgl/bin/uv pip install "nvidia-cuda-nvcc==13.0.*" "nvidia-cuda-runtime==13.0.*" "nvidia-cuda-cccl==13.0.*" "nvidia-cuda-crt==13.0.*" "nvidia-nvvm==13.0.*" pytest || true
venv-sgl/bin/python -c "import torch,triton,sglang,flashinfer;print('OK',torch.__version__,torch.version.cuda,triton.__version__,flashinfer.__version__)"
# bench venv (AIPerf + SPEED-Bench prep)
python3 -m venv venv-bench
venv-bench/bin/pip install -q -U pip uv
VIRTUAL_ENV=$H/venv-bench venv-bench/bin/uv pip install "aiperf==0.13.0" -r modelopt/examples/specdec_bench/requirements.txt matplotlib pandas
echo BUILD_DONE
