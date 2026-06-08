"""单条 / 批量推理。"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pipeline.adapters.base import InferRequest
from pipeline.context import RunContext


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _read_text(path: Path) -> str:
    t = path.read_text(encoding="utf-8")
    return " ".join(ln.strip() for ln in t.splitlines() if ln.strip())


def infer_one(ctx: RunContext, req: InferRequest) -> Path:
    sft = ctx.principal_sft_dir
    py = str(ctx.python)
    merge_cfg = ctx.model_cfg().get("merge", {})
    infer_cfg = ctx.model_cfg().get("infer", {})
    project_infer = ctx.cfg.get("infer") or {}

    prompt = req.prompt_wav or ctx.prompt_wav
    instruct = req.instruct or ctx.instruct
    merged = ctx.merged_dir

    cmd = [
        py,
        str(sft / "infer_finetuned.py"),
        "--work",
        str(ctx.work_dir),
        "--pretrained_dir",
        str(ctx.pretrained_dir),
        "--merged_dir",
        str(merged),
        "--llm_ckpt",
        str(merge_cfg.get("llm_ckpt", infer_cfg.get("llm_ckpt", "epoch_1_whole"))),
        "--flow_ckpt",
        str(merge_cfg.get("flow_ckpt", infer_cfg.get("flow_ckpt", "epoch_99_whole"))),
        "--prompt_wav",
        str(prompt),
        "--instruct_text",
        instruct,
        "--tts_text",
        req.text,
        "--out_wav",
        str(req.out_wav),
    ]
    if merge_cfg.get("use_pretrained_hift", True) or infer_cfg.get("use_pretrained_hift"):
        cmd.append("--use_pretrained_hift")

    skip = project_infer.get("skip_merge", infer_cfg.get("skip_merge_if_exists"))
    if skip and (merged / "llm.pt").is_file():
        cmd.append("--skip_merge")

    if project_infer.get("no_text_split") or infer_cfg.get("no_text_split"):
        cmd.append("--no_text_split")

    req.out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, cwd=str(sft))
    return req.out_wav


def _collect_segments(text_dir: Path) -> list[tuple[Path, Path]]:
    """返回 (txt_path, 相对 out_dir 的 wav 路径)。"""
    flat = sorted(text_dir.glob("[0-9][0-9][0-9].txt"), key=lambda p: _natural_key(p.name))
    if flat:
        return [(f, Path(f"{f.stem}.wav")) for f in flat]
    nested = sorted(text_dir.rglob("[0-9][0-9][0-9].txt"), key=lambda p: _natural_key(str(p)))
    if not nested:
        raise FileNotFoundError(f"{text_dir} 下无 001.txt（含子目录）")
    return [(f, f.relative_to(text_dir).with_suffix(".wav")) for f in nested]


def infer_batch(
    ctx: RunContext,
    text_dir: Path | None = None,
    out_dir: Path | None = None,
    *,
    start: int = 1,
    end: int = 99999,
) -> Path:
    text_dir = text_dir or ctx.synthesis_lines_dir
    out_dir = out_dir or ctx.output_wav_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ctx.output_dir / "manifests" / "generated_manifest.tsv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    segments = _collect_segments(text_dir)
    lines = ["id\tout_wav\ttext\n"]
    for txt_path, rel_wav in segments:
        seg_id = txt_path.stem
        if int(seg_id) < start or int(seg_id) > end:
            continue
        text = _read_text(txt_path)
        if not text:
            continue
        out_wav = out_dir / rel_wav
        rel_id = str(rel_wav.with_suffix(""))
        print(f"合成 {rel_id} -> {out_wav}")
        infer_one(ctx, InferRequest(text=text, out_wav=out_wav))
        lines.append(f"{rel_id}\t{out_wav}\t{text}\n")

    manifest_path.write_text("".join(lines), encoding="utf-8")
    print(f"对照表: {manifest_path}")
    return manifest_path
