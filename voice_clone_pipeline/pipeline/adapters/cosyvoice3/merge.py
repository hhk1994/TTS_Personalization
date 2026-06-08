"""整理 merged 推理目录。"""
from __future__ import annotations

import subprocess
from pathlib import Path

from pipeline.context import RunContext


def run_merge(ctx: RunContext) -> Path:
    sft = ctx.principal_sft_dir
    py = str(ctx.python)
    merge_cfg = ctx.model_cfg().get("merge", {})
    infer_script = sft / "infer_finetuned.py"

    merged = ctx.merged_dir
    merged.mkdir(parents=True, exist_ok=True)

    cmd = [
        py,
        str(infer_script),
        "--work",
        str(ctx.work_dir),
        "--pretrained_dir",
        str(ctx.pretrained_dir),
        "--merged_dir",
        str(merged),
        "--llm_ckpt",
        merge_cfg.get("llm_ckpt", "epoch_99_whole"),
        "--flow_ckpt",
        merge_cfg.get("flow_ckpt", "epoch_99_whole"),
        "--hifigan_ckpt",
        merge_cfg.get("hifigan_ckpt", "epoch_79_whole"),
        "--prompt_wav",
        str(ctx.prompt_wav),
        "--tts_text",
        ".",
        "--out_wav",
        str(merged / ".probe.wav"),
        "--merge_only",
    ]
    if merge_cfg.get("use_pretrained_hift", True):
        cmd.append("--use_pretrained_hift")

    subprocess.run(cmd, check=True, cwd=str(sft))
    probe = merged / ".probe.wav"
    if probe.is_file():
        probe.unlink()

    print(f"merged 目录: {merged}")
    return merged
