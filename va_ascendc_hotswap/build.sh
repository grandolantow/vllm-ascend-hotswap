#!/bin/bash
set -eu
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
p=$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
c="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}"
if [ -z "$c" ]; then
    echo "ERROR: Set ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME (source CANN set_env.sh first)" >&2
    exit 1
fi
arch="${NPU_ARCH:-dav-3510}"
mkdir -p "$1"
set -- "$(realpath "$1")"
: > "$1/manifest"
for spec in v1_exact:256:37:0 v2_causal_scale:256:37:1 v3_retiled_exact:128:64:0; do
    IFS=: read -r name tile blocks scale <<< "$spec"
    d="$1/$name"
    mkdir -p "$d"
    start=$(date +%s.%N)
    bisheng -x asc --npu-arch="$arch" -O2 -fPIC -DTILE=$tile -DBLOCKS=$blocks -DHALF_SCALE=$scale \
        -I"$c/asc/include" -I"$c/include" -c "$SCRIPT_DIR/swiglu.asc" -o "$d/k.o"
    g++ -std=c++17 -O1 -fPIC -fvisibility=hidden -shared "$SCRIPT_DIR/binding.cpp" "$d/k.o" \
        -I"$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')" -I"$p/torch/include" -I"$p/torch/include/torch/csrc/api/include" \
        -I"$p/torch_npu/include" -I"$c/include" -L"$p/torch/lib" -L"$p/torch_npu/lib" -L"$c/lib64" \
        -ltorch_python -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendc_runtime -lascendcl -lruntime -lprofapi -lascendalog -lmmpa -lc_sec -Wl,-Bsymbolic-functions \
        -o "$d/va_native.so"
    chmod a-w "$d/va_native.so"
    echo "$name $tile $blocks $scale $start $(date +%s.%N) $(sha256sum "$d/va_native.so")" | tee -a "$1/manifest"
done
