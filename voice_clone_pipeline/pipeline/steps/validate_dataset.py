"""校验 raw_audio：配对、采样率、时长，并写出 manifest / 报告。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from pipeline.context import RunContext
from pipeline.util.audio import probe_wav
from pipeline.util.manifest import write_tsv


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def _validate_cfg(ctx: RunContext) -> dict:
    model_v = ctx.model_cfg().get("validate") or {}
    project_v = ctx.cfg.get("validate") or {}
    prep = ctx.model_cfg().get("prepare") or {}
    cfg = {**model_v, **project_v}
    cfg.setdefault("strict_pairs", prep.get("strict_pairs", True))
    cfg.setdefault("expected_sample_rate", ctx.model_cfg().get("sample_rate", 24000))
    cfg.setdefault("min_duration_sec", 1.0)
    cfg.setdefault("max_duration_sec", 30.0)
    cfg.setdefault("fail_on_sample_rate", True)
    cfg.setdefault("fail_on_duration", True)
    cfg.setdefault("allow_orphan_txt", False)
    cfg.setdefault("min_pairs", 1)
    cfg.setdefault("exclude_utts", [])
    return cfg


def run_validate(ctx: RunContext) -> dict:
    if ctx.project_type == "inference_only":
        print("inference_only 项目跳过数据集校验（仅 adapter.validate_env）")
        return {"skipped": True, "reason": "inference_only"}

    vcfg = _validate_cfg(ctx)
    audio_dir = ctx.raw_audio_dir
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"raw_audio 目录不存在: {audio_dir}")

    wavs = sorted(audio_dir.glob("*.wav"), key=lambda p: _natural_key(p.name))
    txts = sorted(audio_dir.glob("*.txt"), key=lambda p: _natural_key(p.name))
    if not wavs:
        raise FileNotFoundError(f"未找到 wav 文件: {audio_dir}")

    expected_sr = int(vcfg["expected_sample_rate"])
    min_dur = float(vcfg["min_duration_sec"])
    max_dur = float(vcfg["max_duration_sec"])
    exclude = {str(x) for x in (vcfg.get("exclude_utts") or [])}

    missing_txt: list[str] = []
    excluded: list[str] = []
    empty_txt: list[str] = []
    bad_sr: list[str] = []
    bad_duration: list[str] = []
    corrupt_wav: list[str] = []
    rows: list[list[str]] = []
    total_duration = 0.0

    for wav in wavs:
        utt_id = wav.stem
        if utt_id in exclude:
            excluded.append(utt_id)
            continue
        txt = wav.with_suffix(".txt")
        text = ""
        text_chars = 0

        if not txt.is_file():
            missing_txt.append(wav.name)
            continue

        text = txt.read_text(encoding="utf-8").strip()
        text_chars = len(text)
        if not text:
            empty_txt.append(txt.name)
            continue

        try:
            info = probe_wav(wav)
        except Exception as e:
            corrupt_wav.append(f"{wav.name}: {e}")
            continue

        dur = info.duration_sec
        total_duration += dur
        sr_ok = info.sample_rate == expected_sr
        dur_ok = (min_dur - 1e-3) <= dur <= (max_dur + 1e-3)

        if vcfg["fail_on_sample_rate"] and not sr_ok:
            bad_sr.append(f"{wav.name}({info.sample_rate}Hz)")
        if vcfg["fail_on_duration"] and not dur_ok:
            bad_duration.append(f"{wav.name}({dur:.2f}s)")

        rows.append(
            [
                utt_id,
                str(wav.resolve()),
                str(txt.resolve()),
                f"{dur:.3f}",
                str(info.sample_rate),
                str(info.channels),
                str(text_chars),
                "ok" if sr_ok and dur_ok else "warn",
            ]
        )

    orphan_txt = []
    if not vcfg.get("allow_orphan_txt"):
        wav_stems = {w.stem for w in wavs}
        orphan_txt = [t.name for t in txts if t.stem not in wav_stems]

    checked = len(wavs) - len(excluded)
    ok_count = len(rows)
    pair_rate = ok_count / checked if checked else 0.0

    report = {
        "project_id": ctx.project_id,
        "audio_dir": str(audio_dir),
        "wav_count": len(wavs),
        "txt_count": len(txts),
        "ok_count": ok_count,
        "pair_rate": round(pair_rate, 4),
        "total_duration_sec": round(total_duration, 2),
        "total_duration_hours": round(total_duration / 3600, 3),
        "expected_sample_rate": expected_sr,
        "duration_range_sec": [min_dur, max_dur],
        "missing_txt": missing_txt,
        "empty_txt": empty_txt,
        "orphan_txt": orphan_txt,
        "bad_sample_rate": bad_sr,
        "bad_duration": bad_duration,
        "corrupt_wav": corrupt_wav,
        "excluded_utts": excluded,
    }

    manifest_path = ctx.logs_dir / "dataset_manifest.tsv"
    report_path = ctx.logs_dir / "validate_report.json"

    write_tsv(
        manifest_path,
        [
            "utt_id",
            "wav_path",
            "txt_path",
            "duration_sec",
            "sample_rate",
            "channels",
            "text_chars",
            "status",
        ],
        rows,
    )
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"校验 {audio_dir}")
    print(f"  有效配对: {ok_count}/{len(wavs)} ({pair_rate * 100:.1f}%)")
    print(f"  总时长: {report['total_duration_hours']:.2f} h ({total_duration:.0f} s)")
    print(f"  manifest: {manifest_path}")
    print(f"  报告:     {report_path}")

    errors: list[str] = []
    if missing_txt:
        errors.append(f"缺少 txt ({len(missing_txt)}): {missing_txt[:5]}")
    if empty_txt:
        errors.append(f"空 txt ({len(empty_txt)}): {empty_txt[:5]}")
    if orphan_txt:
        errors.append(f"孤立 txt ({len(orphan_txt)}): {orphan_txt[:5]}")
    if corrupt_wav:
        errors.append(f"损坏 wav ({len(corrupt_wav)}): {corrupt_wav[:3]}")
    if bad_sr:
        errors.append(f"采样率非 {expected_sr}Hz ({len(bad_sr)}): {bad_sr[:5]}")
    if bad_duration:
        errors.append(
            f"时长不在 [{min_dur}, {max_dur}]s ({len(bad_duration)}): {bad_duration[:5]}"
        )
    if ok_count < int(vcfg.get("min_pairs", 1)):
        errors.append(f"有效样本不足: {ok_count} < {vcfg['min_pairs']}")
    if vcfg.get("strict_pairs") and ok_count != checked:
        errors.append("strict_pairs: 存在无效或未配对样本")

    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        raise SystemExit("数据集校验未通过，见 logs/validate_report.json")

    print("  数据集校验通过")
    return report
