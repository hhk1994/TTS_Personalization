"""按 stage 调度 pipeline。"""
from __future__ import annotations

from pipeline.context import RunContext
from pipeline.registry import get_adapter
from pipeline.steps import split_text, validate_dataset

ALL_STAGES = (
    "validate",
    "prepare",
    "train",
    "merge",
    "split_text",
    "infer",
)


def run_stages(
    ctx: RunContext,
    stages: list[str],
    *,
    source_file: str | None = None,
    infer_start: int = 1,
    infer_end: int = 99999,
    dry_run: bool = False,
) -> None:
    adapter = get_adapter(ctx.model_id)
    print(f"项目: {ctx.project_id} ({ctx.project_type}) 模型: {ctx.model_id}")
    print(f"阶段: {', '.join(stages)}")

    if dry_run:
        print("[dry-run] 仅打印配置，不执行")
        print(f"  raw_audio: {ctx.raw_audio_dir}")
        print(f"  work:      {ctx.work_dir}")
        print(f"  merged:    {ctx.merged_dir}")
        print(f"  lines:     {ctx.synthesis_lines_dir}")
        print(f"  output:    {ctx.output_wav_dir}")
        print(f"  logs:      {ctx.logs_dir}")
        if ctx.project_type == "voice_clone":
            print(f"  validate:  {ctx.section('validate')}")
            print(f"  train:     stages={ctx.train_stages()} cfg={ctx.section('train')}")
        return

    adapter.validate_env(ctx)

    for stage in stages:
        print(f"\n========== stage: {stage} ==========")
        if stage == "validate":
            validate_dataset.run_validate(ctx)
        elif stage == "prepare":
            if ctx.project_type != "voice_clone":
                print("跳过 prepare（非 voice_clone 项目）")
                continue
            adapter.prepare_data(ctx)
        elif stage == "train":
            if ctx.project_type != "voice_clone":
                print("跳过 train（非 voice_clone 项目）")
                continue
            adapter.train(ctx, ctx.train_stages())
        elif stage == "merge":
            adapter.merge_for_infer(ctx)
        elif stage == "split_text":
            split_text.run_split_text(ctx, source=source_file)
        elif stage == "infer":
            text_dir = ctx.synthesis_lines_dir
            has_txt = (text_dir / "001.txt").is_file() or bool(
                list(text_dir.glob("[0-9][0-9][0-9].txt"))
            ) or bool(list(text_dir.rglob("[0-9][0-9][0-9].txt")))
            if has_txt:
                adapter.infer_batch(
                    ctx,
                    text_dir,
                    ctx.output_wav_dir,
                    start=infer_start,
                    end=infer_end,
                )
            else:
                print(
                    f"未找到切分文本，请先 split_text 或设置 synthesis_lines_dir: {text_dir}"
                )
        else:
            raise ValueError(f"未知 stage: {stage}，可选: {ALL_STAGES}")

    print("\n全部阶段完成。")
