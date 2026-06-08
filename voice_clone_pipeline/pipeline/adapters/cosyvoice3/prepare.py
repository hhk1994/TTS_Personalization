"""CosyVoice3 数据准备：Kaldi 清单 → parquet。"""
from __future__ import annotations

import os
import subprocess
import sys

from pipeline.context import RunContext


def _run(cmd: list[str], *, cwd: str | None = None, env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=cwd, env=env)


def run_prepare(ctx: RunContext) -> None:
    prep = ctx.section("prepare")
    work = ctx.work_dir
    pretrained = ctx.pretrained_dir
    cosy = ctx.cosyvoice_root
    sft = ctx.principal_sft_dir
    py = str(ctx.python)

    for sub in ("all", "train", "dev", "train/parquet", "dev/parquet"):
        (work / "data" / sub).mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{cosy}:{cosy}/third_party/Matcha-TTS:{env.get('PYTHONPATH', '')}"

    spk = prep.get("spk_id") or ctx.cfg.get("speaker_id", "SPEAKER01")
    instruct = ctx.instruct

    _run(
        [
            py,
            str(sft / "prepare_kaldi_from_dir.py"),
            "--audio_dir",
            str(ctx.raw_audio_dir),
            "--out_dir",
            str(work / "data" / "all"),
            "--spk_id",
            spk,
            "--instruct",
            instruct,
        ],
        cwd=str(sft),
        env=env,
    )

    dev_ratio = prep.get("dev_ratio", 0.05)
    _run(
        [
            py,
            str(sft / "split_train_dev.py"),
            "--src_dir",
            str(work / "data" / "all"),
            "--train_dir",
            str(work / "data" / "train"),
            "--dev_dir",
            str(work / "data" / "dev"),
            "--dev_ratio",
            str(dev_ratio),
        ],
        cwd=str(sft),
        env=env,
    )

    for split in ("train", "dev"):
        d = work / "data" / split
        _run(
            [py, str(cosy / "tools/extract_embedding.py"), "--dir", str(d), "--onnx_path", str(pretrained / "campplus.onnx")],
            env=env,
        )
        _run(
            [
                py,
                str(cosy / "tools/extract_speech_token.py"),
                "--dir",
                str(d),
                "--onnx_path",
                str(pretrained / "speech_tokenizer_v3.onnx"),
            ],
            env=env,
        )
        _run(
            [
                py,
                str(cosy / "tools/make_parquet_list.py"),
                "--num_utts_per_parquet",
                str(prep.get("utts_per_parquet", 500)),
                "--num_processes",
                str(prep.get("num_processes", 4)),
                "--src_dir",
                str(d),
                "--des_dir",
                str(d / "parquet"),
            ],
            env=env,
        )

    (work / "data/train.data.list").write_text(
        (work / "data/train/parquet/data.list").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (work / "data/dev.data.list").write_text(
        (work / "data/dev/parquet/data.list").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    print(f"数据就绪: {work / 'data/train.data.list'}")
