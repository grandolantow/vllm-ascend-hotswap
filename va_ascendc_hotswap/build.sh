#!/bin/bash
set -eu
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES=""
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
p=$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
c=""
for root in "${ASCEND_HOME_PATH:-}" "${ASCEND_TOOLKIT_HOME:-}" /usr/local/Ascend/cann /usr/local/Ascend/cann-* /usr/local/Ascend/ascend-toolkit/latest; do
    [[ -n "$root" && -d "$root" ]] || continue
    if [[ -x "$root/bin/bisheng" || ( -n "${BISHENG:-}" && -x "$BISHENG" && -d "$root/include" ) ]]; then
        c="$root"
        break
    fi
done
if [ -z "$c" ]; then
    echo "ERROR: Set ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME (source CANN set_env.sh first)" >&2
    exit 1
fi
export ASCEND_HOME_PATH="$c"
arch="${VAHS_NPU_ARCH:-${NPU_ARCH:-dav-3510}}"
export NPU_ARCH="$arch"
includes=()
for inc in "$c/asc/include" "$c/aarch64-linux/asc/include" "$c/include/ascendc" \
    "$c/aarch64-linux/include/ascendc" "$c/include" "$c/aarch64-linux/include" \
    "$c"/{,aarch64-linux/}include/ascendc/{basic_api,highlevel_api,impl} \
    "$c"/{,aarch64-linux/}{asc/include/,include/ascendc/,include/,}ops_nn/ascendc \
    "$c"/opp/built-in/op_impl/ai_core/tbe/{impl,impl/ops_nn}/ascendc; do
    [[ ! -d "$inc" ]] || includes+=("-I$inc")
done
mkdir -p "$1"
private=${2:-}
set -- "$(realpath "$1")"
export PYTHONPATH="$SCRIPT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"
abi_output=$(python3 -c 'from vllm_ascend_hotswap.adapters.native import compute_runtime_abi_tag; print(compute_runtime_abi_tag(offline=True))')
abi=$(grep -m1 '^vahs1-[^[:space:]]*$' <<< "$abi_output") || {
    echo "ERROR: missing VAHS runtime ABI tag" >&2
    exit 1
}
cxx=$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
if [[ "$private" != --private-build ]]; then
    compiler_status=0
    compiler_version=$("${BISHENG:-$c/bin/bisheng}" --version "${includes[@]}") || compiler_status=$?
    if ((compiler_status)); then
        echo "$compiler_version"
        exit "${compiler_status:-1}"
    fi
    exec python3 -m vllm_ascend_hotswap.adapters.native_build "$SCRIPT_DIR/build.sh" "$1" "$abi" "$cxx" "$compiler_version" "$arch"
fi
tmp=$(mktemp -d "$1/.build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
for spec in v1_exact:256:37:0 v2_causal_scale:256:37:1 v3_retiled_exact:128:64:0; do
    IFS=: read -r name tile blocks scale <<< "$spec"
    d="$tmp/$name"
    mkdir -p "$d"
    python3 - "$abi" "$spec" "$d" "$SCRIPT_DIR" <<'PYABI'
import sys,json,hashlib,pathlib
abi,spec,d,src=sys.argv[1:]
tag="0x"+hashlib.sha256(spec.encode()+pathlib.Path(src,"swiglu.asc").read_bytes()).hexdigest()[:16]
note=dict(abi_version=1,abi_tag=abi,witness_capable=True,artifact_tag_u64=tag,init_symbol="PyInit_va_native",entry_symbol="run")
pathlib.Path(d,"abi.h").write_text("#define VAHS_NOTE "+json.dumps(json.dumps(note))+"\n#define VAHS_TAG "+tag+"ULL\n")
PYABI
    "${BISHENG:-$c/bin/bisheng}" -x asc --npu-arch="$arch" -O2 -fPIC -DTILE=$tile -DBLOCKS=$blocks -DHALF_SCALE=$scale \
        "${includes[@]}" -c "$SCRIPT_DIR/swiglu.asc" -o "$d/k.o"
    g++ -I"$d" -DTILE="$tile" -D_GLIBCXX_USE_CXX11_ABI="$cxx" -std=c++17 -O1 -fPIC -fvisibility=hidden -shared "$SCRIPT_DIR/binding.cpp" "$d/k.o" \
        -I"$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')" -I"$p/torch/include" -I"$p/torch/include/torch/csrc/api/include" \
        -I"$p/torch_npu/include" -I"$c/include" -L"$p/torch/lib" -L"$p/torch_npu/lib" -L"$c/lib64" \
        -ltorch_python -ltorch -ltorch_cpu -lc10 -ltorch_npu -lascendc_runtime -lascendcl -lruntime -lprofapi -lascendalog -lmmpa -lc_sec -Wl,-Bsymbolic-functions -Wl,--version-script="$SCRIPT_DIR/exports.map" -Wl,-rpath,"$p/torch/lib:$p/torch_npu/lib:$c/lib64" \
        -o "$d/va_native.so"
    sha=$(sha256sum "$d/va_native.so" | cut -d' ' -f1)
    mkdir -p "$1/$sha"
    path="$1/$sha/ext_${sha:0:16}.so"
    chmod 0444 "$d/va_native.so"
    mv -n "$d/va_native.so" "$path"
    python3 - "$name" "$path" "$sha" "$abi" >> "$tmp/refs" <<'PYREF'
import sys,json
from vllm_ascend_hotswap.core import NativeArtifactRef
from vllm_ascend_hotswap.adapters.native import NativeArtifactVerifier
ref=NativeArtifactRef(*sys.argv[1:],target_symbol="vllm_ascend.ops.activation:AscendSiluAndMul.forward_oot")
NativeArtifactVerifier(ref.abi_tag).verify_static(ref)
print(json.dumps(vars(ref)))
PYREF
done
python3 -c 'import json,sys; print(json.dumps([json.loads(x) for x in sys.stdin],indent=2))' < "$tmp/refs" > "$tmp/manifest.json"
mv "$tmp/manifest.json" "$1/manifest.json"
