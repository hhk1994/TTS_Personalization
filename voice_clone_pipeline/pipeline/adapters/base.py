"""模型后端抽象接口 — 新模型实现此模块中的协议即可接入。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class InferRequest:
    text: str
    out_wav: Path
    prompt_wav: Path | None = None
    instruct: str | None = None
    extra: dict[str, Any] | None = None


class ModelAdapter(ABC):
    """音色克隆模型适配器。"""

    model_id: str

    @abstractmethod
    def validate_env(self, ctx: Any) -> None:
        """检查依赖路径、预训练权重、子模块是否可用。"""

    @abstractmethod
    def prepare_data(self, ctx: Any) -> None:
        """数据准备：清单、特征、parquet 等。"""

    @abstractmethod
    def train(self, ctx: Any, stages: list[str]) -> None:
        """微调指定子模块（llm / flow / hifigan 等）。"""

    @abstractmethod
    def merge_for_infer(self, ctx: Any) -> Path:
        """整理推理用权重目录，返回 merged 路径。"""

    @abstractmethod
    def infer_one(self, ctx: Any, req: InferRequest) -> Path:
        """单条文本合成。"""

    def infer_batch(self, ctx: Any, text_dir: Path, out_dir: Path) -> None:
        """批量合成：text_dir 下 001.txt … → out_dir/001.wav …"""
        raise NotImplementedError(f"{self.model_id} infer_batch not implemented")
