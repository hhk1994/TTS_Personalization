"""将 synthesis/sources 下 txt 按非空行切分为 synthesis/lines/NNN.txt。"""
from __future__ import annotations

import re
from pathlib import Path

from pipeline.context import RunContext


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def split_file(src: Path, dst_dir: Path) -> int:
    lines = [ln.strip() for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dst_dir.mkdir(parents=True, exist_ok=True)
    for old in dst_dir.glob("[0-9][0-9][0-9].txt"):
        old.unlink()
    manifest = ["id\ttext\n"]
    for i, text in enumerate(lines, 1):
        fid = f"{i:03d}"
        (dst_dir / f"{fid}.txt").write_text(text + "\n", encoding="utf-8")
        manifest.append(f"{fid}\t{text.replace(chr(9), ' ')}\n")
    (dst_dir / "manifest.tsv").write_text("".join(manifest), encoding="utf-8")
    return len(lines)


def run_split_text(ctx: RunContext, source: str | None = None) -> dict:
    syn = ctx.synthesis_root
    sources_dir = syn / "sources"
    out_dir = syn / "lines"
    out_dir.mkdir(parents=True, exist_ok=True)

    if source:
        src_path = Path(source)
        if not src_path.is_absolute():
            src_path = syn / source
        if not src_path.is_file():
            raise FileNotFoundError(src_path)
        n = split_file(src_path, out_dir)
        print(f"切分 {src_path.name} -> {out_dir}: {n} 段")
        return {"files": 1, "segments": n, "out_dir": str(out_dir)}

    if not sources_dir.is_dir():
        raise FileNotFoundError(
            f"请指定 --source-file，或在 {sources_dir} 下放置 .txt 源稿"
        )

    files = sorted(sources_dir.glob("*.txt"), key=lambda p: _natural_key(p.name))
    if not files:
        raise FileNotFoundError(f"{sources_dir} 下无 txt")

    total = 0
    for f in files:
        sub = out_dir / f.stem
        n = split_file(f, sub)
        total += n
        print(f"  {f.name} -> {sub}: {n} 段")

    return {"files": len(files), "segments": total, "out_dir": str(out_dir)}
