"""CosyVoice3 模型适配器。"""
from __future__ import annotations

from pathlib import Path

from pipeline.adapters.base import InferRequest, ModelAdapter
from pipeline.adapters.cosyvoice3 import infer, merge, prepare, train
from pipeline.context import RunContext


class CosyVoice3Adapter(ModelAdapter):
    model_id = "cosyvoice3"

    def validate_env(self, ctx: RunContext) -> None:
        pre = ctx.pretrained_dir
        for name in ("llm.pt", "cosyvoice3.yaml", "campplus.onnx", "speech_tokenizer_v3.onnx"):
            p = pre / name
            if not p.is_file():
                raise FileNotFoundError(f"缺少预训练文件: {p}")
        if not (ctx.principal_sft_dir / "infer_finetuned.py").is_file():
            raise FileNotFoundError(f"缺少 infer_finetuned.py: {ctx.principal_sft_dir}")
        if not ctx.prompt_wav.is_file():
            raise FileNotFoundError(f"缺少 prompt_wav: {ctx.prompt_wav}")
        print("CosyVoice3 环境检查通过")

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
