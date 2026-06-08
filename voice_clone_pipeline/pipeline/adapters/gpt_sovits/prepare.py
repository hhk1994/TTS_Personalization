"""GPT-SoVITS 数据准备：train.list → 1/2/3-get-*。"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from pipeline.adapters.gpt_sovits import _paths as gp
from pipeline.context import RunContext

_PREP_SCRIPTS = (
    ("1-get-text.py", "2-name2text"),
    ("2-get-hubert-wav32k.py", None),
    ("3-get-semantic.py", "6-name2semantic"),
)


def _build_list(ctx: RunContext) -> Path:
    prep = ctx.section("prepare")
    audio_dir = ctx.raw_audio_dir
    ed = gp.exp_dir(ctx)
    wd = gp.wav_dir(ctx)
    wd.mkdir(parents=True, exist_ok=True)

    spk = prep.get("spk_id") or ctx.cfg.get("speaker_id", "SPEAKER01")
    lang = prep.get("language", "zh")

    lines: list[str] = []
    wavs = sorted(audio_dir.glob("*.wav"), key=lambda p: _natural_key(p.name))
    for wav in wavs:
        txt = wav.with_suffix(".txt")
        if not txt.is_file():
            continue
        text = txt.read_text(encoding="utf-8").strip().replace("|", " ")
        if not text:
            continue
        dest = wd / wav.name
        if not dest.exists() or dest.stat().st_size != wav.stat().st_size:
            shutil.copy2(wav, dest)
        lines.append(f"{wav.name}|{spk}|{lang}|{text}")

    if not lines:
        raise FileNotFoundError(f"{audio_dir} 无有效 wav+txt 配对")

    lp = gp.list_path(ctx)
    lp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已生成 {lp} ({len(lines)} 条)")
    return lp


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _gpu_parts(ctx: RunContext) -> list[str]:
    cuda = str(ctx.cfg.get("cuda_visible_devices", os.environ.get("CUDA_VISIBLE_DEVICES", "0")))
    return [x.strip() for x in cuda.replace(",", "-").split("-") if x.strip()] or ["0"]


def _run_prepare_script(
    ctx: RunContext,
    script: str,
    extra_env: dict[str, str],
) -> None:
    root = gp.gpt_root(ctx)
    py = str(ctx.python)
    gpus = _gpu_parts(ctx)
    ed = gp.exp_dir(ctx)
    lp = gp.list_path(ctx)
    prep = ctx.section("prepare")

    for i_part, gpu in enumerate(gpus):
        env = os.environ.copy()
        env.update(
            {
                "inp_text": str(lp),
                "inp_wav_dir": str(gp.wav_dir(ctx)),
                "exp_name": gp.exp_name(ctx),
                "opt_dir": str(ed),
                "i_part": str(i_part),
                "all_parts": str(len(gpus)),
                "_CUDA_VISIBLE_DEVICES": gpu,
                "is_half": str(prep.get("is_half", True)),
                "version": str(prep.get("version", ctx.section("train").get("version", "v2"))),
            }
        )
        env.update(extra_env)
        cmd = [py, "-s", str(root / "GPT_SoVITS" / "prepare_datasets" / script)]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=str(root), env=env)


def run_prepare(ctx: RunContext) -> None:
    lp = _build_list(ctx)
    ed = gp.exp_dir(ctx)
    prep = ctx.section("prepare")

    _run_prepare_script(
        ctx,
        "1-get-text.py",
        {"bert_pretrained_dir": str(gp.pretrained_path(ctx, "bert"))},
    )
    gp.merge_part_files(ed, "2-name2text-*.txt", "2-name2text.txt")

    _run_prepare_script(
        ctx,
        "2-get-hubert-wav32k.py",
        {"cnhubert_base_dir": str(gp.pretrained_path(ctx, "cnhubert"))},
    )

    _run_prepare_script(
        ctx,
        "3-get-semantic.py",
        {
            "pretrained_s2G": str(gp.pretrained_path(ctx, "s2G")),
            "s2config_path": str(gp.s2_config_path(ctx)),
        },
    )
    gp.merge_part_files(
        ed,
        "6-name2semantic-*.tsv",
        "6-name2semantic.tsv",
        header="item_name\tsemantic_audio",
    )
    print(f"GPT-SoVITS 数据就绪: {ed}")
