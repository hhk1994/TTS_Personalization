"""整理 GPT / SoVITS 权重到 artifacts/merged。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from pipeline.adapters.gpt_sovits import _paths as gp
from pipeline.context import RunContext


def _latest_file(directory: Path, pattern: str) -> Path | None:
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def run_merge(ctx: RunContext) -> Path:
    root = gp.gpt_root(ctx)
    train_cfg = ctx.section("train")
    ver = train_cfg.get("version", "v2")
    ed = gp.exp_dir(ctx)
    merged = ctx.merged_dir
    merged.mkdir(parents=True, exist_ok=True)

    gpt_weights = root / train_cfg.get("gpt_weights_dir", f"GPT_weights_{ver}")
    sovits_weights = root / train_cfg.get("sovits_weights_dir", f"SoVITS_weights_{ver}")

    gpt_ckpt = _latest_file(gpt_weights, f"{gp.exp_name(ctx)}*.ckpt")
    if not gpt_ckpt:
        gpt_ckpt = _latest_file(ed / f"logs_s1_{ver}" / "ckpt", "*.ckpt")
    sovits_pth = _latest_file(sovits_weights, f"{gp.exp_name(ctx)}*.pth")
    if not sovits_pth:
        sovits_pth = _latest_file(ed / f"logs_s2_{ver}", "G_*.pth")

    manifest = {"gpt": None, "sovits": None, "version": ver, "exp_dir": str(ed)}
    if gpt_ckpt:
        dst = merged / "gpt.ckpt"
        shutil.copy2(gpt_ckpt, dst)
        manifest["gpt"] = str(dst)
        print(f"GPT 权重: {gpt_ckpt} -> {dst}")
    else:
        manifest["gpt"] = str(gp.pretrained_path(ctx, "s1"))
        print(f"[warn] 未找到微调 GPT，使用预训练: {manifest['gpt']}")

    if sovits_pth:
        dst = merged / "sovits.pth"
        shutil.copy2(sovits_pth, dst)
        manifest["sovits"] = str(dst)
        print(f"SoVITS 权重: {sovits_pth} -> {dst}")
    else:
        manifest["sovits"] = str(gp.pretrained_path(ctx, "s2G"))
        print(f"[warn] 未找到微调 SoVITS，使用预训练: {manifest['sovits']}")

    (merged / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"merged 目录: {merged}")
    return merged
