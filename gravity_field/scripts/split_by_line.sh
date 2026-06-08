#!/usr/bin/env bash
# 将 source/{年龄段}/{full|summarized}.txt 按非空行切分为 text_segments/{年龄段}/{variant}/NNN.txt
#
# 用法:
#   bash split_by_line.sh all              # 三个年龄段 × full + summarized
#   bash split_by_line.sh 6_to_12 all
#   bash split_by_line.sh over_40 full
#   bash split_by_line.sh all summarized   # 三个年龄段仅 summarized
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GF_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../config/paths.env
source "${GF_ROOT}/config/paths.env"

SRC_DIR="${GF_SOURCE_ROOT}"
OUT_BASE="${GF_TEXT_ROOT}"

AGE_ARG="${1:-all}"
VARIANT_ARG="${2:-all}"

resolve_ages() {
  case "${AGE_ARG}" in
    all) echo "${GF_AGE_GROUPS}" ;;
    6_to_12|12_to_20|over_40) echo "${AGE_ARG}" ;;
    *)
      echo "错误: 未知年龄段 ${AGE_ARG}，可选: all | 6_to_12 | 12_to_20 | over_40" >&2
      exit 1
      ;;
  esac
}

resolve_variants() {
  case "${VARIANT_ARG}" in
    all) echo "full summarized" ;;
    full|summarized) echo "${VARIANT_ARG}" ;;
    *)
      echo "错误: 未知文稿类型 ${VARIANT_ARG}，可选: all | full | summarized" >&2
      exit 1
      ;;
  esac
}

split_one() {
  local age="$1"
  local variant="$2"
  local src="${SRC_DIR}/${age}/${variant}.txt"
  local dst="${OUT_BASE}/${age}/${variant}"

  if [[ ! -f "${src}" ]]; then
    echo "跳过（无源文件）: ${src}" >&2
    return 0
  fi

  mkdir -p "${dst}"
  rm -f "${dst}"/[0-9][0-9][0-9].txt

  python3 - "${src}" "${dst}" "${age}" "${variant}" <<'PY'
import sys
from pathlib import Path
src, dst, age, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
lines = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
manifest = ["id\ttext\n"]
for i, text in enumerate(lines, 1):
    fid = f"{i:03d}"
    (dst / f"{fid}.txt").write_text(text + "\n", encoding="utf-8")
    manifest.append(f"{fid}\t{text.replace(chr(9), ' ')}\n")
(dst / "manifest.tsv").write_text("".join(manifest), encoding="utf-8")
print(f"  {age}/{variant}: {len(lines)} segments -> {dst}")
PY
}

echo "=== split_by_line: age=${AGE_ARG} variant=${VARIANT_ARG} ==="
for age in $(resolve_ages); do
  for variant in $(resolve_variants); do
    split_one "${age}" "${variant}"
  done
done
echo "完成 -> ${OUT_BASE}"
