"""GPT-SoVITS 推理（inference_cli）。"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

from pipeline.adapters.base import InferRequest
from pipeline.adapters.gpt_sovits import _paths as gp
from pipeline.context import RunContext


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _read_text(path: Path) -> str:
    return " ".join(ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())


def _merged_weights(ctx: RunContext) -> tuple[Path, Path]:
    merged = ctx.merged_dir
    manifest = merged / "manifest.json"
    if manifest.is_file():
        import json

        m = json.loads(manifest.read_text(encoding="utf-8"))
        return Path(m["gpt"]), Path(m["sovits"])
    gpt = merged / "gpt.ckpt"
    sov = merged / "sovits.pth"
    if gpt.is_file() and sov.is_file():
        return gpt, sov
    return gp.pretrained_path(ctx, "s1"), gp.pretrained_path(ctx, "s2G")


def infer_one(ctx: RunContext, req: InferRequest) -> Path:
    root = gp.gpt_root(ctx)
    infer_cfg = ctx.section("infer")
    gpt_ckpt, sov_ckpt = _merged_weights(ctx)

    prompt = req.prompt_wav or ctx.prompt_wav
    if not prompt.is_file():
        raise FileNotFoundError(f"缺少参考音频: {prompt}")

    ref_lang = infer_cfg.get("ref_language", "中文")
    tgt_lang = infer_cfg.get("target_language", "中文")

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        ref_text = tdir / "ref.txt"
        tgt_text = tdir / "tgt.txt"
        if infer_cfg.get("ref_text"):
            ref_content = str(infer_cfg["ref_text"])
        elif prompt.with_suffix(".txt").is_file():
            ref_content = _read_text(prompt.with_suffix(".txt"))
        else:
            ref_content = "参考文本。"
        ref_text.write_text(ref_content, encoding="utf-8")
        tgt_text.write_text(req.text, encoding="utf-8")
        out_dir = tdir / "out"
        out_dir.mkdir()

        cmd = [
            str(ctx.python),
            str(root / "GPT_SoVITS" / "inference_cli.py"),
            "--gpt_model",
            str(gpt_ckpt),
            "--sovits_model",
            str(sov_ckpt),
            "--ref_audio",
            str(prompt),
            "--ref_text",
            str(ref_text),
            "--ref_language",
            ref_lang,
            "--target_text",
            str(tgt_text),
            "--target_language",
            tgt_lang,
            "--output_path",
            str(out_dir),
        ]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(root))

        produced = out_dir / "output.wav"
        if not produced.is_file():
            raise FileNotFoundError(f"推理未生成 output.wav: {out_dir}")

        req.out_wav.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copy2(produced, req.out_wav)

    print(f"已保存: {req.out_wav}")
    return req.out_wav


def _collect_segments(text_dir: Path) -> list[tuple[Path, Path]]:
    flat = sorted(text_dir.glob("[0-9][0-9][0-9].txt"), key=lambda p: _natural_key(p.name))
    if flat:
        return [(f, Path(f"{f.stem}.wav")) for f in flat]
    nested = sorted(text_dir.rglob("[0-9][0-9][0-9].txt"), key=lambda p: _natural_key(str(p)))
    if not nested:
        raise FileNotFoundError(f"{text_dir} 下无 001.txt")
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

    lines = ["id\tout_wav\ttext\n"]
    for txt_path, rel_wav in _collect_segments(text_dir):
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
