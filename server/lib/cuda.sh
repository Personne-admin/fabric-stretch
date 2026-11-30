# shellcheck shell=bash

tracker_cuda_paths() {
	TRACKER_CUDA_LIBS="${TRACKER_LD_LIBRARY_PATH:-}"
	if [[ -n ${TRACKER_CUDNN_PREFIX:-} && -d $TRACKER_CUDNN_PREFIX/nvidia/cudnn/lib ]]; then
		TRACKER_CUDA_LIBS="$TRACKER_CUDNN_PREFIX/nvidia/cudnn/lib${TRACKER_CUDA_LIBS:+:$TRACKER_CUDA_LIBS}"
	fi
	if [[ -n $TRACKER_CUDA_LIBS ]]; then
		export LD_LIBRARY_PATH="$TRACKER_CUDA_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
	fi
}

tracker_cuda_run() (
	local log rc
	log="$(mktemp)" || return 1
	trap 'rm -f -- "$log"' EXIT
	set -o pipefail
	if "$@" 2>&1 | tee "$log"; then return 0; else rc=$?; fi
	if ! tracker_cudnn_mismatch "$log"; then return "$rc"; fi

	if [[ ${LD_LIBRARY_PATH:-} != "${TRACKER_CUDA_LIBS:-}" ]]; then
		echo "cuDNN version mismatch. Retrying without inherited LD_LIBRARY_PATH." >&2
		if [[ -n ${TRACKER_CUDA_LIBS:-} ]]; then
			export LD_LIBRARY_PATH="$TRACKER_CUDA_LIBS"
		else
			unset LD_LIBRARY_PATH
		fi
		if "$@" 2>&1 | tee "$log"; then return 0; else rc=$?; fi
		if ! tracker_cudnn_mismatch "$log"; then return "$rc"; fi
	fi

	if [[ ${TORCH_CUDNN_V8_API_DISABLED:-0} != 1 ]]; then
		echo "cuDNN version mismatch persists. Retrying with PyTorch's cuDNN v7 API." >&2
		export TORCH_CUDNN_V8_API_DISABLED=1
		if "$@"; then return 0; else rc=$?; fi
	fi
	echo "Check for mixed cuDNN installations. Point TRACKER_CUDNN_PREFIX at a complete cuDNN build compatible with this PyTorch/CUDA environment." >&2
	return "$rc"
)

tracker_cudnn_mismatch() {
	grep -Eiq 'CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH|cuDNN version incompatibility' "$1"
}

tracker_cuda_probe() {
	tracker_cuda_run "$1" -c '
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
x = torch.randn(1, 3, 32, 32, device="cuda")
w = torch.randn(16, 3, 3, 3, device="cuda")
torch.nn.functional.conv2d(x, w)
torch.cuda.synchronize()
print(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}, "
      f"CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}")
'
}
