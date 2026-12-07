# shellcheck shell=bash

# Exit status of tracker_cuda_run when a cuDNN sublibrary mismatch survived every retry.
TRACKER_CUDNN_MISMATCH_RC=42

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
	echo "cuDNN version mismatch: the environment mixes its own cuDNN with a system-wide one. Run 'server/fabsim-track setup' on this host to repair it." >&2
	return "$TRACKER_CUDNN_MISMATCH_RC"
)

# tracker_cudnn_repair PYTHON [VERSION]: make the environment's cuDNN self-contained.
#
# cuDNN opens its sublibraries by name: first libcudnn_<part>.so.<x.y.z>, then
# libcudnn_<part>.so.9. PyTorch's cuDNN wheel may lack optional parts (for example
# libcudnn_engines_tensor_ir), so on a host with a system-wide cuDNN the loader
# takes that part from the system, and a different system version fails with
# CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH. The repair installs a complete cuDNN
# wheel into the environment and adds fully versioned names, so every lookup is
# answered inside the environment and the system copy is never opened.
tracker_cudnn_repair() {
	local py="$1" version="${2:-${TRACKER_CUDNN_REPAIR_VERSION:-9.28.0.42}}" dist libdir
	dist="$(
		"$py" - <<'PYDIST'
import importlib.metadata as md
names = sorted({d.metadata["Name"] for d in md.distributions()
                if (d.metadata["Name"] or "").lower().startswith("nvidia-cudnn-")})
print(names[0] if names else "")
PYDIST
	)" || return 1
	if [[ -z $dist ]]; then
		echo "no nvidia-cudnn wheel in this environment: cannot repair cuDNN automatically" >&2
		return 1
	fi
	echo "  installing $dist==$version (complete cuDNN) into the environment"
	"$py" -m pip install --quiet --no-deps "$dist==$version" || return 1
	libdir="$("$py" -c 'import os, nvidia.cudnn as c; print(os.path.join(list(c.__path__)[0], "lib"))')" || return 1
	tracker_cudnn_link_versions "$libdir" "$version"
}

# tracker_cudnn_link_versions LIBDIR VERSION: libcudnn*.so.9.x.y -> libcudnn*.so.9
tracker_cudnn_link_versions() {
	local libdir="$1" triple lib
	triple="$(printf '%s' "$2" | cut -d. -f1-3)"
	[[ $triple =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || return 1
	for lib in "$libdir"/libcudnn*.so."${triple%%.*}"; do
		[[ -e $lib ]] || continue
		ln -sfn -- "${lib##*/}" "$libdir/${lib##*/}.${triple#*.}"
	done
	echo "  cuDNN $triple is self-contained in $libdir"
}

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
