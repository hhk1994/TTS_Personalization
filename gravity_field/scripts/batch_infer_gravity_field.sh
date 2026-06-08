#!/usr/bin/env bash
# 按年龄段 + 文稿类型批量合成（同一校长参考音，不同 instruct）
#
# 用法:
#   cd .../gravity_field/scripts
#   bash batch_infer_gravity_field.sh all all          # 一键：6_to_12 + 12_to_20 + over_40，full+summarized
#   bash batch_infer_gravity_field.sh 6_to_12 full
#   bash batch_infer_gravity_field.sh over_40 summarized
#
# 环境变量: ../config/paths.env
#   SKIP_MERGE=1   START=1 END=10   CUDA_VISIBLE_DEVICES=0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GF_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../config/paths.env
source "${GF_ROOT}/config/paths.env"

COSYVOICE_SFT="${COSYVOICE_SFT:-/222042021/hehongkai/tts_personalization/cosyVoice/examples/principal_sft}"
export WORK PRETRAINED_DIR

cd "${COSYVOICE_SFT}"
# shellcheck source=/dev/null
source ./path.sh

AGE_ARG="${1:-all}"
VARIANT_ARG="${2:-all}"
TEXT_ROOT="${GF_TEXT_ROOT}"
OUT_ROOT="${GF_OUT_ROOT}"
START="${START:-1}"
END="${END:-9999}"

resolve_ages() {
  case "${AGE_ARG}" in
    all) echo "${GF_AGE_GROUPS}" ;;
    6_to_12|12_to_20|over_40) echo "${AGE_ARG}" ;;
    *)
      echo "用法: $0 {all|6_to_12|12_to_20|over_40} {all|full|summarized}" >&2
      exit 1
      ;;
  esac
}

resolve_variants() {
  case "${VARIANT_ARG}" in
    all) echo "full summarized" ;;
    full|summarized) echo "${VARIANT_ARG}" ;;
    *)
      echo "用法: $0 {all|6_to_12|12_to_20|over_40} {all|full|summarized}" >&2
      exit 1
      ;;
  esac
}

instruct_for_age() {
  # 默认用训练同款 instruct，避免中文长指令被读出；若要用年龄段 instruct：export USE_AGE_INSTRUCT=1
  if [[ "${USE_AGE_INSTRUCT:-0}" != "1" ]]; then
    echo "${INSTRUCT_FOR_BATCH}"
    return
  fi
  case "$1" in
    6_to_12) echo "${INSTRUCT_6_TO_12}" ;;
    12_to_20) echo "${INSTRUCT_12_TO_20}" ;;
    over_40) echo "${INSTRUCT_OVER_40}" ;;
    *) echo "错误: 无 instruct: $1" >&2; exit 1 ;;
  esac
}

merge_weights_once() {
  echo "=== 整理 merged 权重（批量前仅一次）==="
  python infer_finetuned.py \
    --work "${WORK}" \
    --pretrained_dir "${PRETRAINED_DIR}" \
    --merged_dir "${MERGED_DIR}" \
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

run_job() {
  local age="$1"
  local variant="$2"
  local text_dir="${TEXT_ROOT}/${age}/${variant}"
  local out_dir="${OUT_ROOT}/${age}/${variant}"
  local manifest="${GF_ROOT}/output/manifests/${age}_${variant}_generated_manifest.tsv"
  local instruct
  instruct="$(instruct_for_age "${age}")"

  if [[ ! -d "${text_dir}" ]]; then
    echo "错误: 找不到 ${text_dir}，请先运行: bash split_by_line.sh ${age} ${variant}" >&2
    exit 1
  fi

  mkdir -p "${out_dir}" "$(dirname "${manifest}")"
  echo -e "age\tvariant\tid\tout_wav\tinstruct_preview\ttext" > "${manifest}"

  shopt -s nullglob
  local files=( "${text_dir}"/[0-9][0-9][0-9].txt )
  shopt -u nullglob

  if [[ ${#files[@]} -eq 0 ]]; then
    echo "错误: ${text_dir} 下无 001.txt 等文件" >&2
    exit 1
  fi

  echo ">>> 合成 [${age}] [${variant}] instruct=${instruct:0:40}..."

  for f in "${files[@]}"; do
    local id out_wav tts_text
    id="$(basename "${f}" .txt)"
    if (( 10#${id} < START || 10#${id} > END )); then
      continue
    fi

    out_wav="${out_dir}/${id}.wav"
    tts_text="$(tr -d '\r' < "${f}" | sed '/./,$!d' | tr '\n' ' ' | sed 's/[[:space:]]*$//')"
    [[ -z "${tts_text}" ]] && continue

    echo "    ${id} -> ${out_wav}"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
      "${age}" "${variant}" "${id}" "${out_wav}" "${instruct:0:60}" "${tts_text}" >> "${manifest}"

    local extra_flags=()
    if [[ "${NO_TEXT_SPLIT:-0}" == "1" ]]; then
      extra_flags+=(--no_text_split)
    fi

    python infer_finetuned.py \
      --work "${WORK}" \
      --pretrained_dir "${PRETRAINED_DIR}" \
      --merged_dir "${MERGED_DIR}" \
      --llm_ckpt "${LLM_CKPT}" \
      --flow_ckpt "${FLOW_CKPT}" \
      --use_pretrained_hift \
      --prompt_wav "${PROMPT_WAV}" \
      --instruct_text "${instruct}" \
      --tts_text "${tts_text}" \
      --out_wav "${out_wav}" \
      --skip_merge \
      "${extra_flags[@]}"
  done

  echo "完成 ${age}/${variant}: ${out_dir}"
  echo "对照表: ${manifest}"
}

echo "=== batch_infer: age=${AGE_ARG} variant=${VARIANT_ARG} ==="
for age in $(resolve_ages); do
  for variant in $(resolve_variants); do
    run_job "${age}" "${variant}"
  done
done
echo "全部完成。"
