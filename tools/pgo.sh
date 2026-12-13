#!/usr/bin/env bash
# PGO（profile-guided optimization）构建：用真实样本跑一遍，按实际分支频率重排
# 优化。**不改输出字节**（同一份输入 + 同一份参数 → 同样的产物），纯提速。
#
# 为什么值得：编解码器内部是海量小幅分支（量化判决、VLC 走表、宏块类型），
# PGO 让热分支落成顺序代码、冷分支甩到远端。实测见 README §10.8。
#
# 用法：
#   tools/pgo.sh <样本1> [样本2 ...]
#
# 样本要能 `v2v convert` 读进来（.wmv / .avi / .mp4 / .mpg / .ogg）。**样本不入库**
# （版权 + 体积，见 AGENTS.md），所以训练语料由你自己给 —— 越接近你的实际用途，
# PGO 越准。产物是 `target/release/v2v`（PGO 版）。
#
# 依赖 `llvm-profdata`：macOS 用 `xcrun -f llvm-profdata` 就有；其它平台装
# `llvm-tools` 组件（`rustup component add llvm-tools`）后它在 rustlib 的 bin 下。
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "用法： $0 <样本1> [样本2 ...]" >&2
    exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

jobs=${V2V_PGO_JOBS:-4}

profdata=$(command -v llvm-profdata 2>/dev/null || true)
if [ -z "$profdata" ]; then
    profdata=$(xcrun -f llvm-profdata 2>/dev/null || true)
fi
if [ -z "$profdata" ]; then
    echo "找不到 llvm-profdata。macOS 用 xcrun（自带）；其它平台装 llvm-tools 组件。" >&2
    exit 1
fi

prof=$(mktemp -d)
out=$(mktemp -d)
trap 'rm -rf "$prof" "$out"' EXIT

echo "==> 1/3 插桩构建（-Cprofile-generate）"
CARGO_INCREMENTAL=0 RUSTFLAGS="-Cprofile-generate=$prof" \
    cargo build --release -p v2v-cli -j "$jobs"

echo "==> 2/3 用样本训练"
trained=0
for s in "$@"; do
    if [ ! -f "$s" ]; then
        echo "    跳过（不是文件）：$s" >&2
        continue
    fi
    echo "    $s"
    # 两种工作负载：常规编码（q6 有 P 帧）+ 高码率/细 GOP（解码与量化都更重）。
    # 单/多线程各跑一次，让并行与串行的热路都被采到。
    ./target/release/v2v convert --mp4 --no-audio --no-verify \
        -q 6 -g 50 --threads 1 -o "$out" "$s" >/dev/null
    ./target/release/v2v convert --mp4 --no-audio --no-verify \
        -q 2 -g 12 --threads 4 -o "$out" "$s" >/dev/null
    rm -rf "${out:?}"/* 2>/dev/null || true
    trained=$((trained + 1))
done
if [ "$trained" -eq 0 ]; then
    echo "没有可训练的样本，退出。" >&2
    exit 1
fi

echo "==> 3/3 合并 profile 并重建（-Cprofile-use）"
# shellcheck disable=SC2086
"$profdata" merge -o "$prof/merged.profdata" "$prof"/*.profraw
CARGO_INCREMENTAL=0 \
    RUSTFLAGS="-Cprofile-use=$prof/merged.profdata -Cllvm-args=-pgo-warn-missing-function" \
    cargo build --release -p v2v-cli -j "$jobs"

echo "完成： target/release/v2v 现在是 PGO 版（用 $trained 个样本训练）。"
