"""GPT-SoVITS 模型适配器。"""
from __future__ import annotations

from pathlib import Path

from pipeline.adapters.base import InferRequest, ModelAdapter
from pipeline.adapters.gpt_sovits import infer, merge, prepare, train
from pipeline.adapters.gpt_sovits import _paths as gp
from pipeline.context import RunContext


class GptSovitsAdapter(ModelAdapter):
    model_id = "gpt_sovits"
    status = "ready"

    def validate_env(self, ctx: RunContext) -> None:
        root = gp.gpt_root(ctx)
        required = [
            root / "GPT_SoVITS" / "s1_train.py",
            root / "GPT_SoVITS" / "s2_train.py",
            root / "GPT_SoVITS" / "inference_cli.py",
            root / "GPT_SoVITS" / "prepare_datasets" / "1-get-text.py",
        ]
        for p in required:
            if not p.is_file():
                raise FileNotFoundError(f"缺少 GPT-SoVITS 文件: {p}")
        for key in ("bert", "cnhubert", "s2G", "s1"):
            pt = gp.pretrained_path(ctx, key)
            if not pt.exists():
                raise FileNotFoundError(f"缺少预训练 {key}: {pt}")
        if not ctx.prompt_wav.is_file():
            raise FileNotFoundError(f"缺少 prompt_wav: {ctx.prompt_wav}")
        print(f"GPT-SoVITS 环境检查通过: {root}")

    def prepare_data(self, ctx: RunContext) -> None:
        prepare.run_prepare(ctx)

    def train(self, ctx: RunContext, stages: list[str]) -> None:
        train.run_train(ctx, stages)

    def merge_for_infer(self, ctx: RunContext) -> Path:
        return merge.run_merge(ctx)

    def infer_one(self, ctx: RunContext, req: InferRequest) -> Path:
        return infer.infer_one(ctx, req)

    def infer_batch(
        self,
        ctx: RunContext,
        text_dir: Path,
        out_dir: Path,
        *,
        start: int = 1,
        end: int = 99999,
    ) -> None:
        infer.infer_batch(ctx, text_dir, out_dir, start=start, end=end)
