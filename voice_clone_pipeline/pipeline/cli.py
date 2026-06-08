#!/usr/bin/env python3
"""voice_clone_pipeline CLI."""
from __future__ import annotations

import argparse
import sys

from pipeline.context import RunContext
from pipeline.registry import get_adapter, model_meta, registered_models
from pipeline.runner import ALL_STAGES, run_stages


def _parse_stages(s: str) -> list[str]:
    return [x.strip() for x in s.replace(",", " ").split() if x.strip()]


def cmd_run(args: argparse.Namespace) -> None:
    stages = _parse_stages(args.stages)
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise SystemExit(f"未知 stage: {unknown}，可选: {ALL_STAGES}")

    ctx = RunContext(args.project, model_override=args.model)
    run_stages(
        ctx,
        stages,
        source_file=args.source_file,
        infer_start=args.start,
        infer_end=args.end,
        dry_run=args.dry_run,
    )


def cmd_list_models(_args: argparse.Namespace) -> None:
    print("已注册模型后端:\n")
    for mid in registered_models():
        meta = model_meta(mid)
        print(f"  {mid}")
        print(f"    状态: {meta.get('status', '?')}")
        print(f"    说明: {meta.get('description', '')}")
        print()


def cmd_model_info(args: argparse.Namespace) -> None:
    mid = args.model
    if mid not in registered_models():
        raise SystemExit(f"未知模型: {mid}，可选: {registered_models()}")
    meta = model_meta(mid)
    adapter = get_adapter(mid)
    print(f"model_id:   {mid}")
    print(f"status:     {meta.get('status')}")
    print(f"adapter:    {adapter.__class__.__module__}.{adapter.__class__.__name__}")
    print(f"description: {meta.get('description', '')}")
    if getattr(adapter, "status", None) == "stub":
        print("\n此为占位实现，train/infer 将抛出 NotImplementedError。")
        print("接入指南: docs/ADDING_MODEL.md")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="音色克隆流程 pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
        "  run -p my_speaker -s validate,prepare,train,merge\n"
        "  run -p gravity_field -s infer --start 1 --end 3\n"
        "  list-models\n",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="运行指定阶段")
    run_p.add_argument("--project", "-p", required=True, help="projects/<id>")
    run_p.add_argument(
        "--stages",
        "-s",
        required=True,
        help=f"逗号或空格分隔: {','.join(ALL_STAGES)}",
    )
    run_p.add_argument("--model", "-m", help="覆盖 project.yaml 中的 model")
    run_p.add_argument("--source-file", help="split_text 源文件（相对 synthesis/）")
    run_p.add_argument("--start", type=int, default=1, help="infer 起始编号")
    run_p.add_argument("--end", type=int, default=99999, help="infer 结束编号")
    run_p.add_argument("--dry-run", action="store_true", help="只打印路径不执行")
    run_p.set_defaults(func=cmd_run)

    sub.add_parser("list-models", help="列出已注册模型").set_defaults(func=cmd_list_models)

    info_p = sub.add_parser("model-info", help="查看模型详情")
    info_p.add_argument("model", help="模型 id，如 cosyvoice3")
    info_p.set_defaults(func=cmd_model_info)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
