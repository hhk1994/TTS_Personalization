#!/usr/bin/env bash
# 创建新项目（从 templates/project 复制，交互选择模型）
# 用法:
#   bash scripts/init_project.sh <project_id>
#   bash scripts/init_project.sh <project_id> --model cosyvoice3
#   MODEL_CHOICE=2 bash scripts/init_project.sh <project_id>
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID="${1:?用法: $0 <project_id> [--model cosyvoice3|gpt_sovits]}"
shift || true

MODEL_ARG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model|-m)
      MODEL_ARG="${2:?--model 需要参数}"
      shift 2
      ;;
    *)
      echo "未知参数: $1" >&2
      exit 1
      ;;
  esac
done

choose_model() {
  if [[ -n "${MODEL_ARG}" ]]; then
    case "${MODEL_ARG}" in
      cosyvoice3|gpt_sovits) echo "${MODEL_ARG}"; return ;;
      *)
        echo "无效 --model: ${MODEL_ARG}（可选: cosyvoice3, gpt_sovits）" >&2
        exit 1
        ;;
    esac
  fi
  if [[ -n "${MODEL_CHOICE:-}" ]]; then
    case "${MODEL_CHOICE}" in
      2|gpt|gpt_sovits|GPT*) echo "gpt_sovits"; return ;;
      *) echo "cosyvoice3"; return ;;
    esac
  fi
  if [[ ! -t 0 ]]; then
    echo "cosyvoice3"
    return
  fi
  echo ""
  echo "选择模型后端:"
  echo "  1) cosyvoice3  — Fun-CosyVoice3（推荐，本仓库已配置 CosyVoice）"
  echo "  2) gpt_sovits   — GPT-SoVITS v2（需克隆 GPT-SoVITS + 预训练权重）"
  local choice=""
  read -r -p "请输入 [1/2]（默认 1）: " choice
  choice="${choice:-1}"
  case "${choice}" in
    2|gpt|gpt_sovits|GPT*) echo "gpt_sovits" ;;
    *) echo "cosyvoice3" ;;
  esac
}

DEST="${ROOT}/projects/${PID}"
if [[ -e "${DEST}" ]]; then
  echo "已存在: ${DEST}" >&2
  exit 1
fi

MODEL="$(choose_model)"
cp -a "${ROOT}/templates/project" "${DEST}"
sed -i "s/CHANGE_ME/${PID}/g" "${DEST}/project.yaml"
sed -i "s/CHANGE_MODEL/${MODEL}/g" "${DEST}/project.yaml"

echo "已创建项目: ${DEST}"
echo "  模型: ${MODEL}"
echo ""
echo "下一步:"
echo "  1. 放入 projects/${PID}/raw_audio/*.wav + 同名 *.txt"
echo "  2. 设置 projects/${PID}/project.yaml 中的 prompt_wav"
if [[ "${MODEL}" == "gpt_sovits" ]]; then
  echo "  3. 安装 GPT-SoVITS 并设置 TTS_GPT_SOVITS_ROOT（见 docs/QUICKSTART.md § GPT-SoVITS）"
  echo "  4. bash scripts/run.sh run --project ${PID} --stages validate,prepare,train,merge"
else
  echo "  3. bash scripts/run.sh run --project ${PID} --stages validate,prepare,train,merge"
fi
echo "文档: docs/QUICKSTART.md"
