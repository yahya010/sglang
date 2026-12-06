# Source before any HiDraft work: keeps every cache and temp file off the root disk.
export H=/data/ml4/hidraft
export TMPDIR=$H/tmp PIP_CACHE_DIR=$H/pipcache XDG_CACHE_HOME=$H/homecache
export HF_HOME=$H/hf TRITON_CACHE_DIR=$H/cache/triton TORCHINDUCTOR_CACHE_DIR=$H/cache/inductor
export FLASHINFER_WORKSPACE_BASE=$H/cache/flashinfer SGLANG_CACHE_DIR=$H/cache/sglang CUDA_CACHE_PATH=$H/cache/nv
export TVM_FFI_CACHE_DIR=$H/cache/tvmffi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export CARGO_HOME=$H/cargo RUSTUP_HOME=$H/rustup PATH=$H/cargo/bin:$PATH
export CUDA_HOME=$H/cudahome PATH=$H/venv-sgl/bin:$PATH
