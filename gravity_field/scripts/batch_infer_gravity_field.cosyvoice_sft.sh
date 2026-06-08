#!/usr/bin/env bash
# 批量合成 gravity_field/over_40 下按行切分的 txt（001.txt, 002.txt, …）
#
# 用法:
#   cd /222042021/hehongkai/tts_personalization/cosyVoice/examples/principal_sft
#   source path.sh
#   bash batch_infer_gravity_field.sh full          # 仅 full（84 段）
#   bash batch_infer_gravity_field.sh summarized    # 仅 summarized（59 段）
#   bash batch_infer_gravity_field.sh all           # 两个都跑
#
# 环境变量（可选）:
#   CUDA_VISIBLE_DEVICES=0
#   SKIP_MERGE=1          # 第二次及以后若 merged 目录已就绪，可跳过 merge 加速
#   START=1 END=84        # 只跑编号区间（含 END）
#   PROMPT_WAV=...        # 参考音频
#   OUT_ROOT=...          # 输出根目录

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
# shellcheck source=path.sh
source ./path.sh

VARIANT="${1:-full}"
TEXT_ROOT="/222042021/hehongkai/tts_personalization/local_exp/text_input/gravity_field/over_40"
OUT_ROOT="${OUT_ROOT:-/222042021/hehongkai/tts_personalization/inference/gravity_field}"
PROMPT_WAV="${PROMPT_WAV:-/222042021/hehongkai/tts_personalization/audios/split_chunks/chunk_14.wav}"
LLM_CKPT="${LLM_CKPT:-epoch_1_whole}"
FLOW_CKPT="${FLOW_CKPT:-epoch_99_whole}"
START="${START:-1}"
END="${END:-9999}"

SKIP_MERGE_FLAG=(--skip_merge)

merge_weights_once() {
  echo "=== 整理 merged 权重（批量前仅一次，约需数分钟）==="
  python infer_finetuned.py \
    --llm_ckpt "${LLM_CKPT}" \
    --flow_ckpt "${FLOW_CKPT}" \
    --use_pretrained_hift \
    --prompt_wav "${PROMPT_WAV}" \
    --tts_text "." \
    --out_wav "${OUT_ROOT}/.merge_probe.wav" \
    --merge_only
  rm -f "${OUT_ROOT}/.merge_probe.wav"
}

if [[ "${SKIP_MERGE:-0}" != "1" ]]; then
  mkdir -p "${OUT_ROOT}"
  merge_weights_once
fi

run_variant() {
  local name="$1"
  local text_dir="${TEXT_ROOT}/${name}"
  local out_dir="${OUT_ROOT}/${name}"
  local manifest="${out_dir}/generated_manifest.tsv"

  if [[ ! -d "${text_dir}" ]]; then
    echo "错误: 找不到文本目录 ${text_dir}" >&2
    exit 1
  fi

  mkdir -p "${out_dir}"
  echo -e "id\tout_wav\ttext" > "${manifest}"

  shopt -s nullglob
  local files=( "${text_dir}"/[0-9][0-9][0-9].txt )
  shopt -u nullglob

  if [[ ${#files[@]} -eq 0 ]]; then
    echo "错误: ${text_dir} 下没有 001.txt 这类文件" >&2
    exit 1
  fi

  for f in "${files[@]}"; do
    local base id out_wav tts_text
    base="$(basename "${f}" .txt)"
    id="${base}"

    # 编号过滤
    if (( 10#${id} < START || 10#${id} > END )); then
      continue
    fi

    out_wav="${out_dir}/${id}.wav"
    tts_text="$(tr -d '\r' < "${f}" | sed '/./,$!d' | tr '\n' ' ' | sed 's/[[:space:]]*$//')"

    if [[ -z "${tts_text}" ]]; then
      echo "跳过空文件: ${f}"
      continue
    fi

    echo "=== [${name}] ${id} -> ${out_wav}"
    printf '%s\t%s\t%s\n' "${id}" "${out_wav}" "${tts_text}" >> "${manifest}"

    python infer_finetuned.py \
      --llm_ckpt "${LLM_CKPT}" \
      --flow_ckpt "${FLOW_CKPT}" \
      --use_pretrained_hift \
      --prompt_wav "${PROMPT_WAV}" \
      --tts_text "${tts_text}" \
      --out_wav "${out_wav}" \
      --skip_merge
  done

  echo "完成 ${name}: 输出目录 ${out_dir}"
  echo "对照表: ${manifest}"
}

case "${VARIANT}" in
  full) run_variant full ;;
  summarized) run_variant summarized ;;
  all)
    run_variant full
    run_variant summarized
    ;;
  *)
    echo "用法: $0 {full|summarized|all}" >&2
    exit 1
    ;;
esac
