#!/usr/bin/env bash
# Train a KenLM model from lowercase, whitespace-tokenized sentences (no IDs).
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --help || $# -gt 3 ]]; then
    echo "Usage: $0 [sentences.txt [output-prefix [order]]]"
    echo "Defaults: build/asr/lm_sentences.txt, build/asr/stringtruth, 3 (repository-relative)"
    echo "Set LMPLZ and BUILD_BINARY to KenLM executable paths if needed."
    exit 0
fi
sentences=${1:-$repo_root/build/asr/lm_sentences.txt}
prefix=${2:-$repo_root/build/asr/stringtruth}
order=${3:-3}
lmplz=${LMPLZ:-lmplz}
build_binary=${BUILD_BINARY:-build_binary}
[[ -s "$sentences" ]] || { echo "Missing or empty sentence file: $sentences" >&2; exit 1; }
[[ $order =~ ^[1-9][0-9]*$ ]] || { echo "Order must be a positive integer" >&2; exit 1; }
command -v "$lmplz" >/dev/null || { echo "Install KenLM or set LMPLZ" >&2; exit 1; }
command -v "$build_binary" >/dev/null || { echo "Install KenLM or set BUILD_BINARY" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$prefix")"
work_dir=$(mktemp -d "$(dirname -- "$prefix")/.train-lm.XXXXXX")
trap 'rm -rf -- "$work_dir"' EXIT
# Synthetic/small corpora may lack counts needed to estimate all discounts.
"$lmplz" -o "$order" --discount_fallback -S 256M -T "$work_dir" \
    < "$sentences" > "$work_dir/model.arpa"
"$build_binary" "$work_dir/model.arpa" "$work_dir/model.binary"
mv -- "$work_dir/model.arpa" "$prefix.arpa"
mv -- "$work_dir/model.binary" "$prefix.binary"
printf 'Wrote %s.arpa and %s.binary\n' "$prefix" "$prefix"
