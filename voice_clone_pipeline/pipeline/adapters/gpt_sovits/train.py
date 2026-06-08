"""GPT-SoVITS 训练：s1 (GPT) + s2 (SoVITS)。"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import yaml

from pipeline.adapters.gpt_sovits import _paths as gp
from pipeline.context import RunContext

_VALID = frozenset({"s1", "s2"})


def _normalize(stages: list[str]) -> list[str]:
    out: list[str] = []
    for s in stages:
        for t in str(s).replace(",", " ").split():
            t = t.strip()
            if t not in _VALID:
                raise ValueError(f"GPT-SoVITS train stage 无效: {t}，可选: s1, s2")
            if t not in out:
                out.append(t)
    return out or ["s1", "s2"]


def _write_s1_config(ctx: RunContext, path: Path) -> None:
    root = gp.gpt_root(ctx)
    train_cfg = ctx.section("train")
    ed = gp.exp_dir(ctx)
    ver = train_cfg.get("version", "v2")
    tpl_name = train_cfg.get("s1_config_template", "s1longer-v2.yaml")
    tpl = yaml.safe_load((root / "GPT_SoVITS" / "configs" / tpl_name).read_text(encoding="utf-8"))

    s1 = train_cfg.get("s1") or {}
    tpl.setdefault("train", {})
    for k in ("epochs", "batch_size", "save_every_n_epoch", "precision"):
        if k in s1:
            tpl["train"][k] = s1[k]
    if train_cfg.get("batch_size"):
        tpl["train"]["batch_size"] = train_cfg["batch_size"]
    if train_cfg.get("epochs"):
        tpl["train"]["epochs"] = train_cfg["epochs"]

    tpl["train_semantic_path"] = str(ed / "6-name2semantic.tsv")
    tpl["train_phoneme_path"] = str(ed / "2-name2text.txt")
    tpl["output_dir"] = str(ed / f"logs_s1_{ver}")
    tpl["pretrained_s1"] = str(gp.pretrained_path(ctx, "s1"))
    tpl["train"]["half_weights_save_dir"] = train_cfg.get(
        "gpt_weights_dir", f"GPT_weights_{ver}"
    )
    tpl["train"]["exp_name"] = gp.exp_name(ctx)
    tpl["train"]["if_save_latest"] = s1.get("if_save_latest", True)
    tpl["train"]["if_save_every_weights"] = s1.get("if_save_every_weights", True)
    tpl["train"]["save_every_n_epoch"] = s1.get(
        "save_every_n_epoch", tpl["train"].get("save_every_n_epoch", 1)
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(tpl, allow_unicode=True, default_flow_style=False), encoding="utf-8")


def _write_s2_config(ctx: RunContext, path: Path) -> None:
    train_cfg = ctx.section("train")
    ed = gp.exp_dir(ctx)
    ver = train_cfg.get("version", "v2")
    data = json.loads(gp.s2_config_path(ctx).read_text(encoding="utf-8"))

    s2 = train_cfg.get("s2") or {}
    data.setdefault("train", {})
    for k in ("batch_size", "epochs", "save_every_epoch", "text_low_lr_rate"):
        if k in s2:
            data["train"][k] = s2[k]
    if train_cfg.get("batch_size"):
        data["train"]["batch_size"] = train_cfg["batch_size"]
    if train_cfg.get("epochs"):
        data["train"]["epochs"] = train_cfg["epochs"]

    data["train"]["pretrained_s2G"] = str(gp.pretrained_path(ctx, "s2G"))
    data["train"]["pretrained_s2D"] = str(gp.pretrained_path(ctx, "s2D"))
    data["train"]["gpu_numbers"] = str(
        ctx.cfg.get("cuda_visible_devices", "0")
    ).replace(",", "-")
    data["train"]["if_save_latest"] = s2.get("if_save_latest", True)
    data["train"]["if_save_every_weights"] = s2.get("if_save_every_weights", True)
    data["data"]["exp_dir"] = str(ed)
    data["s2_ckpt_dir"] = str(ed)
    data["save_weight_dir"] = train_cfg.get("sovits_weights_dir", f"SoVITS_weights_{ver}")
    data["name"] = gp.exp_name(ctx)
    data["model"]["version"] = ver
    data["version"] = ver

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _run_s1(ctx: RunContext, cfg_path: Path) -> None:
    root = gp.gpt_root(ctx)
    env = os.environ.copy()
    env["_CUDA_VISIBLE_DEVICES"] = str(ctx.cfg.get("cuda_visible_devices", "0")).replace(
        ",", "-"
    )
    env["hz"] = "25hz"
    cmd = [str(ctx.python), "-s", str(root / "GPT_SoVITS" / "s1_train.py"), "-c", str(cfg_path)]
    log = ctx.log_file("train_s1.log")
    print("+", " ".join(cmd), "->", log, flush=True)
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run(cmd, check=True, cwd=str(root), env=env, stdout=f, stderr=subprocess.STDOUT)


def _run_s2(ctx: RunContext, cfg_path: Path) -> None:
    root = gp.gpt_root(ctx)
    ver = ctx.section("train").get("version", "v2")
    script = (
        "s2_train.py"
        if ver in {"v1", "v2", "v2Pro", "v2ProPlus"}
        else "s2_train_v3_lora.py"
    )
    cmd = [str(ctx.python), "-s", str(root / "GPT_SoVITS" / script), "--config", str(cfg_path)]
    log = ctx.log_file("train_s2.log")
    print("+", " ".join(cmd), "->", log, flush=True)
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run(cmd, check=True, cwd=str(root), stdout=f, stderr=subprocess.STDOUT)


def run_train(ctx: RunContext, stages: list[str] | None = None) -> None:
    stages = _normalize(stages or ctx.train_stages())
    cfg_dir = ctx.logs_dir / "gpt_sovits_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    if not gp.list_path(ctx).is_file():
        raise FileNotFoundError(f"请先运行 prepare，缺少: {gp.list_path(ctx)}")

    for stage in stages:
        if stage == "s1":
            p = cfg_dir / "s1_train.yaml"
            _write_s1_config(ctx, p)
            _run_s1(ctx, p)
        elif stage == "s2":
            p = cfg_dir / "s2_train.json"
            _write_s2_config(ctx, p)
            _run_s2(ctx, p)

    print(f"GPT-SoVITS 训练完成，实验目录: {gp.exp_dir(ctx)}")
