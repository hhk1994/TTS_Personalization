"""GPT-SoVITS 路径与实验目录。"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from pipeline.context import RunContext


def gpt_root(ctx: RunContext) -> Path:
    root = ctx.cfg.get("gpt_sovits_root") or ctx.cfg.get("paths", {}).get("root")
    if not root:
        raise FileNotFoundError(
            "未配置 gpt_sovits_root。请克隆 GPT-SoVITS 并设置 TTS_GPT_SOVITS_ROOT 或 defaults.yaml"
        )
    p = Path(str(root)).expanduser().resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"GPT-SoVITS 根目录不存在: {p}")
    return p


def exp_name(ctx: RunContext) -> str:
    prep = ctx.section("prepare")
    return prep.get("exp_name") or ctx.project_id


def exp_dir(ctx: RunContext) -> Path:
    """对应上游 logs/<exp_name>。"""
    prep = ctx.section("prepare")
    sub = prep.get("exp_subdir", "logs")
    return (ctx.work_dir / sub / exp_name(ctx)).resolve()


def wav_dir(ctx: RunContext) -> Path:
    return exp_dir(ctx) / "wavs"


def list_path(ctx: RunContext) -> Path:
    return exp_dir(ctx) / "train.list"


def pretrained_path(ctx: RunContext, key: str) -> Path:
    pt = ctx.cfg.get("pretrained") or ctx.section("pretrained")
    rel = pt.get(key)
    if not rel:
        raise FileNotFoundError(f"配置缺少 pretrained.{key}")
    p = Path(rel)
    if not p.is_absolute():
        p = gpt_root(ctx) / rel
    return p.resolve()


def s2_config_path(ctx: RunContext) -> Path:
    ver = ctx.section("train").get("version", "v2")
    name = "s2.json" if ver not in {"v2Pro", "v2ProPlus"} else f"s2{ver}.json"
    return gpt_root(ctx) / "GPT_SoVITS" / "configs" / name


def merge_part_files(opt_dir: Path, pattern: str, out_name: str, *, header: str | None = None) -> Path:
    """合并多 GPU 分片产出（与 webui 一致）。"""
    parts = sorted(opt_dir.glob(pattern))
    lines: list[str] = []
    if header:
        lines.append(header)
    for part in parts:
        text = part.read_text(encoding="utf-8").strip()
        if text:
            lines.extend(text.split("\n"))
        part.unlink(missing_ok=True)
    out = opt_dir / out_name
    out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out
