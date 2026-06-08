"""CosyVoice3 微调训练（llm / flow / hifigan）— 完全由 YAML 驱动。"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from pipeline.context import RunContext

_VALID_STAGES = frozenset({"llm", "flow", "hifigan"})


def _normalize_stages(stages: list[str]) -> list[str]:
    out: list[str] = []
    for s in stages:
        for token in str(s).replace(",", " ").split():
            t = token.strip()
            if not t:
                continue
            if t not in _VALID_STAGES:
                raise ValueError(f"无效 train stage: {t}，可选: {sorted(_VALID_STAGES)}")
            if t not in out:
                out.append(t)
    if not out:
        raise ValueError("train_stages 为空")
    return out


def _train_cfg(ctx: RunContext) -> dict:
    return ctx.section("train")


def _cosy_env(ctx: RunContext) -> dict:
    cosy = ctx.cosyvoice_root
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{cosy}:{cosy}/third_party/Matcha-TTS:{env.get('PYTHONPATH', '')}"
    cuda = ctx.cfg.get("cuda_visible_devices", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    env["CUDA_VISIBLE_DEVICES"] = str(cuda)
    return env


def _checkpoint_for(model_name: str, ctx: RunContext, train_cfg: dict) -> str:
    # project 级 checkpoints.llm / flow / hifigan
    cks = ctx.cfg.get("checkpoints") or {}
    if model_name in cks and cks[model_name]:
        return str(Path(cks[model_name]).resolve())

    # train.stages.<name>.checkpoint
    stage_cfg = (train_cfg.get("stages") or {}).get(model_name) or {}
    if stage_cfg.get("checkpoint"):
        return str(Path(stage_cfg["checkpoint"]).resolve())

    pretrained = ctx.pretrained_dir
    if model_name == "hifigan":
        return str(pretrained / "hift.pt")
    return str(pretrained / f"{model_name}.pt")


def _build_train_cmd(
    ctx: RunContext,
    model_name: str,
    train_cfg: dict,
    env: dict,
) -> list[str]:
    work = ctx.work_dir
    cosy = ctx.cosyvoice_root
    sft = ctx.principal_sft_dir
    pretrained = ctx.pretrained_dir

    conf = train_cfg.get("config_file", "cosyvoice3_principal.yaml")
    conf_path = sft / "conf" / conf
    if not conf_path.is_file():
        raise FileNotFoundError(f"训练配置不存在: {conf_path}")

    job_id = str(train_cfg.get("job_id", 1986))
    cuda = env.get("CUDA_VISIBLE_DEVICES", "0")
    ngpus = max(1, len(str(cuda).split(",")))

    exp_sub = train_cfg.get("exp_subdir", "exp/cosyvoice3")
    tb_sub = train_cfg.get("tensorboard_subdir", "tensorboard/cosyvoice3")
    qwen_sub = train_cfg.get("qwen_pretrain_subdir", "CosyVoice-BlankEN")

    train_list = work / "data/train.data.list"
    dev_list = work / "data/dev.data.list"
    if not train_list.is_file():
        raise FileNotFoundError(f"请先运行 prepare: {train_list}")

    rdzv = train_cfg.get("rdzv_endpoint", "localhost:29501")
    stage_cfg = (train_cfg.get("stages") or {}).get(model_name) or {}

    cmd = [
        "torchrun",
        "--nnodes=1",
        f"--nproc_per_node={stage_cfg.get('nproc_per_node', ngpus)}",
        f"--rdzv_id={stage_cfg.get('rdzv_id', job_id)}",
        "--rdzv_backend",
        str(stage_cfg.get("rdzv_backend", train_cfg.get("rdzv_backend", "c10d"))),
        f"--rdzv_endpoint={stage_cfg.get('rdzv_endpoint', rdzv)}",
        str(cosy / "cosyvoice/bin/train.py"),
        "--train_engine",
        str(stage_cfg.get("train_engine", train_cfg.get("train_engine", "torch_ddp"))),
        "--config",
        str(conf_path),
        "--train_data",
        str(train_list),
        "--cv_data",
        str(dev_list),
        "--qwen_pretrain_path",
        str(pretrained / qwen_sub),
        "--onnx_path",
        str(pretrained),
        "--model",
        model_name,
        "--checkpoint",
        _checkpoint_for(model_name, ctx, train_cfg),
        "--model_dir",
        str(work / exp_sub / model_name),
        "--tensorboard_dir",
        str(work / tb_sub / model_name),
        "--ddp.dist_backend",
        str(stage_cfg.get("ddp_backend", train_cfg.get("ddp_backend", "nccl"))),
        "--num_workers",
        str(stage_cfg.get("num_workers", train_cfg.get("num_workers", 2))),
        "--prefetch",
        str(stage_cfg.get("prefetch", train_cfg.get("prefetch", 50))),
    ]

    if stage_cfg.get("pin_memory", train_cfg.get("pin_memory", True)):
        cmd.append("--pin_memory")
    if stage_cfg.get("use_amp", train_cfg.get("use_amp", True)):
        cmd.append("--use_amp")

    return cmd


def run_train(ctx: RunContext, stages: list[str] | None = None) -> None:
    stages = _normalize_stages(stages or ctx.train_stages())
    train_cfg = _train_cfg(ctx)
    env = _cosy_env(ctx)
    work = ctx.work_dir

    plan_path = ctx.log_file("train_plan.json")
    import json

    plan_path.write_text(
        json.dumps(
            {
                "project_id": ctx.project_id,
                "stages": stages,
                "work_dir": str(work),
                "config_file": train_cfg.get("config_file"),
                "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"训练计划: {plan_path}")

    log_to_console = train_cfg.get("log_to_console", True)

    for model_name in stages:
        cmd = _build_train_cmd(ctx, model_name, train_cfg, env)
        log_path = ctx.log_file(f"train_{model_name}.log")
        print(f"训练模块: {model_name} -> {work / 'exp/cosyvoice3' / model_name}")
        print(f"  日志: {log_path}")
        print("+", " ".join(cmd), flush=True)

        with open(log_path, "w", encoding="utf-8") as logf:
            logf.write("+ " + " ".join(cmd) + "\n\n")
            logf.flush()
            proc = subprocess.run(
                cmd,
                check=False,
                env=env,
                stdout=logf,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            print(tail, file=sys.stderr)
            raise subprocess.CalledProcessError(proc.returncode, cmd)

        if log_to_console:
            print(log_path.read_text(encoding="utf-8", errors="replace")[-2000:])

    print(f"训练完成: {work / 'exp/cosyvoice3'}")
