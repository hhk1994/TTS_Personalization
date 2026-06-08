#!/usr/bin/env python3
"""用预训练 Fun-CosyVoice3-0.5B + 参考音做对比试听（不加载微调权重）。

示例:
  cd .../cosyVoice && source ../venv/bin/activate
  python ../local_exp/gravity_field/scripts/infer_pretrained_compare.py \\
    --text_file ../local_exp/gravity_field/text_segments/6_to_12/full/002.txt \\
    --prompt_wav /222042021/hehongkai/tts_personalization/audios/split_chunks/chunk_14.wav \\
    --out_dir ../local_exp/gravity_field/output/wav/compare_pretrained
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torchaudio

# CosyVoice 根目录
COSYVOICE_ROOT = os.environ.get(
    "COSYVOICE_ROOT",
    "/222042021/hehongkai/tts_personalization/cosyVoice",
)
MATCHA = os.path.join(COSYVOICE_ROOT, "third_party", "Matcha-TTS")
for p in (COSYVOICE_ROOT, MATCHA):
    if p not in sys.path:
        sys.path.insert(0, p)

from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402

PRETRAINED_DIR = os.path.join(COSYVOICE_ROOT, "pretrained_models", "Fun-CosyVoice3-0.5B")

INSTRUCT_VARIANTS = {
    "default": "You are a helpful assistant.<|endofprompt|>",
    "child": "You are a helpful assistant. 请用亲切、活泼、适合小学生的语气朗读。<|endofprompt|>",
    "happy": "You are a helpful assistant. 请非常开心地说一句话。<|endofprompt|>",
    "slow": "You are a helpful assistant. 请用尽可能慢地语速说一句话。<|endofprompt|>",
}


def load_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        t = f.read()
    return " ".join(ln.strip() for ln in t.splitlines() if ln.strip())


def synthesize(cosy, tts_text: str, instruct: str, prompt_wav: str) -> torch.Tensor:
    chunks = []
    for out in cosy.inference_instruct2(
        tts_text,
        instruct,
        prompt_wav,
        zero_shot_spk_id="",
        stream=False,
        speed=1.0,
        text_frontend=True,
    ):
        chunks.append(out["tts_speech"])
    if not chunks:
        raise RuntimeError("未生成音频")
    return torch.cat(chunks, dim=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="预训练 CosyVoice3 instruct2 对比")
    ap.add_argument("--text_file", required=True)
    ap.add_argument("--prompt_wav", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--variants",
        default="default,child,happy",
        help="逗号分隔: default,child,happy,slow 或 all",
    )
    ap.add_argument("--model_dir", default=PRETRAINED_DIR)
    args = ap.parse_args()

    if not os.path.isfile(args.prompt_wav):
        sys.exit(f"找不到参考音频: {args.prompt_wav}")
    if not os.path.isdir(args.model_dir):
        sys.exit(f"找不到预训练模型目录: {args.model_dir}")

    tts_text = load_text(args.text_file)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.text_file))[0]

    if args.variants.strip().lower() == "all":
        names = list(INSTRUCT_VARIANTS.keys())
    else:
        names = [v.strip() for v in args.variants.split(",") if v.strip()]

    print("加载预训练 CosyVoice3:", args.model_dir)
    cosy = AutoModel(model_dir=args.model_dir)

    for name in names:
        if name not in INSTRUCT_VARIANTS:
            sys.exit(f"未知 variant: {name}, 可选 {list(INSTRUCT_VARIANTS)}")
        instruct = INSTRUCT_VARIANTS[name]
        out_wav = os.path.join(args.out_dir, f"{stem}_pretrained_{name}.wav")
        print(f"\n=== [{name}] ===")
        print("instruct:", instruct[:80], "...")
        wav = synthesize(cosy, tts_text, instruct, args.prompt_wav)
        torchaudio.save(out_wav, wav.cpu(), cosy.sample_rate)
        print("已保存:", out_wav, f"({wav.shape[1] / cosy.sample_rate:.1f}s)")

    print("\n完成。请与微调版 002_fixed.wav 对比音色与语气。")


if __name__ == "__main__":
    main()
