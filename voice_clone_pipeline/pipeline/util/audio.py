"""WAV 元数据探测（仅依赖标准库 wave）。"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path


@dataclass
class WavInfo:
    path: Path
    sample_rate: int
    channels: int
    n_frames: int
    sample_width: int

    @property
    def duration_sec(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return self.n_frames / self.sample_rate


def probe_wav(path: Path) -> WavInfo:
    with wave.open(str(path), "rb") as w:
        return WavInfo(
            path=path,
            sample_rate=w.getframerate(),
            channels=w.getnchannels(),
            n_frames=w.getnframes(),
            sample_width=w.getsampwidth(),
        )
