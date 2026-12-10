#!/bin/bash
# Build the two-card split engine for Vega 10 with the gfx900 ROCm toolchain.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
engine=$root/engine
port=$root/hip-gfx900
model=${MODEL:-fnx}
case "$model" in
  fnx) q35=0; default_build=$root/build-gfx900 ;;
  q35) q35=1; default_build=$root/build-gfx900-q35 ;;
  *) echo "MODEL must be fnx or q35" >&2; exit 2 ;;
esac

build=${BUILD:-$default_build}
jobs=${JOBS:-6}
rocm=${ROCM_PATH:-/opt/rocm}
strata=${STRATA:?Set STRATA to a Strata v0.2.9 checkout}
llama=${LLAMA_CPP:-$build/llama-pin}
llama_pin=3cf03257f219afbe7334045ff7c6a06ac68c627d

for compiler in "$rocm/bin/hipcc" "$rocm/llvm/bin/clang++"; do
  if [ ! -x "$compiler" ]; then
    echo "Missing compiler: $compiler (set ROCM_PATH to the gfx900 toolchain)" >&2
    exit 1
  fi
done

mkdir -p "$build"/{obj,logs,tu,strata-inc}
build=$(cd "$build" && pwd)
if [ ! -f "$llama/ggml/src/ggml-cuda/vecdotq.cuh" ]; then
  if [ -n "${LLAMA_CPP:-}" ]; then
    echo "Missing pinned llama.cpp headers in $llama" >&2
    exit 1
  fi
  git init -q "$llama"
  git -C "$llama" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$llama_pin"
  git -C "$llama" checkout -q --detach FETCH_HEAD
fi

# Work on a copy of Strata's headers so this build can be repeated.
cp -r "$strata/include" "$build/strata-inc/"
patch -s -p1 -d "$build/strata-inc" < "$port/strata-intrinsics-wave64.patch"

ggml=$llama/ggml
common=(-std=c++17 -O3 -c "-I$build/strata-inc/include/strata/hip_compat"
  "-I$build/strata-inc/include" "-I$port/shim" "-I$engine/src/hip" "-I$engine/src" "-I$engine/tools"
  "-I$ggml/src" "-I$ggml/include" -DFNX_NCARD=2 -DFNX_ARCH=60 -DFNX_27B=0 "-DFNX_Q35=$q35"
  -DFNX_HOSTRING=1 -DFNX_HIP=1 -DGGML_USE_HIP=1 "-DFNX_DIR=\"$engine\"")
# Qwen4-35B on the MI25: hc in 64 blocks (32 slices x 2), one per CU (56 fits a P100's SMs): edits +3 %, 9 Dec 2026
if [ "$q35" = 1 ]; then common+=(-DFNX_HC_NS=32); fi
# two cards through host memory: each card's own finished half of a sum stays on the card (FNX_RING_OWNX, kernels.cu):
# a third less ring traffic, the same bits; reading +10 %, writing +2-3 %, 9 Dec 2026
common+=(-DFNX_RING_OWNX=1)
# Qwen4-35B on the MI25: dense q8 projections one row a warp up to 8 rows (FNX_Q8S_G9, dense.cuh) and the router's chunk loop
# rolled from 5 rows (FNX_RR_G9, moe.cuh): fewer VGPRs, no spills, the same bits; writing +10 %, edits +23-27 %, 10 Dec 2026
if [ "$q35" = 1 ]; then common+=(-DFNX_Q8S_G9=1 -DFNX_RR_G9=1 -DFNX_RR_G9_T=5); fi
common+=(${FNX_DEFS:-})   # extra -D flags for test builds, e.g. FNX_DEFS="-DFNX_HC_NS=28" (a later -D wins)
hip_flags=(-x hip --offload-arch=gfx900 "${common[@]}"
  "-I$ggml/src/ggml-cuda" -DHIPBLAS_V2=1 -DFNX_PF_JOB=96 -Wno-unused-result
  -include "$engine/p100_compat.h" -include "$engine/src/hip/fnx_hip.h" -include "$port/shim/fnx_gfx900.h")

sources=("$engine"/src/{moe_mma,p100_moe,engine,engine_common,prefill,selftest}.cu
  "$engine"/src/{gguf,model,store,elastic,session,batch}.cpp "$engine/tools/sfnx.cpp")
if [ "$q35" = 1 ]; then
  sources+=("$engine/src/dflash2.cu")
fi
for part in {0..8}; do
  source=$build/tu/kernels_p$part.cu
  printf '#define FNX_KPART %s\n#include "%s/src/kernels.cu"\n' "$part" "$engine" > "$source"
  sources+=("$source")
done

printf '%s\0' "${sources[@]}" |
  xargs -0 -P "$jobs" -I '{}' bash -c '
    hipcc=$1 build=$2 source=$3
    shift 3
    name=${source##*/}
    log=$build/logs/$name.log
    if "$hipcc" "$@" "$source" -o "$build/obj/$name.o" > "$log" 2>&1; then
      printf "  OK   %s\n" "$name"
    else
      printf "  FAIL %s (see %s)\n" "$name" "$log" >&2
      exit 1
    fi
  ' bash "$rocm/bin/hipcc" "$build" '{}' "${hip_flags[@]}"

cpu_object=$build/obj/cpu_experts.cpp.o
"$rocm/llvm/bin/clang++" "${common[@]}" "-I$rocm/include" -D__HIP_PLATFORM_AMD__=1 \
  "$engine/src/cpu_experts.cpp" -o "$cpu_object"

objects=("$cpu_object")
for source in "${sources[@]}"; do
  objects+=("$build/obj/${source##*/}.o")
done
"$rocm/bin/hipcc" --offload-arch=gfx900 "${objects[@]}" "-L$rocm/lib" \
  -lhipblas -lamdhip64 -lpthread -ldl -o "$build/strata-split-2"
printf 'Built %s\n' "$build/strata-split-2"
