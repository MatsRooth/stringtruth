#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo_root"
mkdir -p build/asr
cat benchmark/[0-9][0-9]/text \
  | sort -u \
  | tr '[:upper:]' '[:lower:]' \
  | grep -Ev '(blue)|(fishermen)|(sailor)|(day)' \
  | tr -d '\r' \
  | tr -d ',.!?;:' \
  | perl -pe 'BEGIN { @number = qw(zero one two three four five six seven eight nine ten) } s/(?<=\s)(10|[0-9])(?=\s|$)/$number[$1]/g' \
  | perl -pe 's/\bprocede\b/precede/g' \
  | perl -pe 's/\bcapitalzed\b/capitalized/g; s/[ \t]+$//' > build/asr/lm_text.txt
cut -d' ' -f2- build/asr/lm_text.txt > build/asr/lm_sentences.txt
