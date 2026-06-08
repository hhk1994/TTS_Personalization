"""占位模型适配器基类 — 未实现阶段统一报错。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.adapters.base import InferRequest, ModelAdapter

_DOC = "docs/ADDING_MODEL.md"


class StubModelAdapter(ModelAdapter):
    """第二模型接入前的占位实现。"""

    model_id: str = "stub"
    status: str = "stub"

    def _nyi(self, stage: str) -> None:
        raise NotImplementedError(
            f"[{self.model_id}] stage `{stage}` 尚未实现。"
            f" 当前为占位适配器（status={self.status}）。"
            f" 实现指南: {_DOC}"
        )

    def validate_env(self, ctx: Any) -> None:
        print(f"[{self.model_id}] 占位适配器 — 环境检查（status={self.status}）")
        root_key = f"{self.model_id}_root"
        root = ctx.cfg.get(root_key) or (ctx.section("paths") or {}).get("root")
        if root and "${" not in str(root):
            p = Path(str(root)).expanduser()
            if p.is_dir():
                print(f"  根目录: {p.resolve()}")
            else:
                print(f"  [warn] 根目录不存在（占位可忽略）: {p}")
                print(f"         实现后设置 TTS_{root_key.upper()} 或 defaults.yaml")
        print(f"  prepare / train / merge / infer 均未接入，见 {_DOC}")

    def prepare_data(self, ctx: Any) -> None:
        self._nyi("prepare")

    def train(self, ctx: Any, stages: list[str]) -> None:
        self._nyi("train")

    def merge_for_infer(self, ctx: Any) -> Path:
        self._nyi("merge")
        return Path(".")

    def infer_one(self, ctx: Any, req: InferRequest) -> Path:
        self._nyi("infer")
