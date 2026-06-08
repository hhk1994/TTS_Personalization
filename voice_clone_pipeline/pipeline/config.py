"""加载并合并 defaults / model / project 配置。"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

_PIPELINE_ROOT = Path(__file__).resolve().parent.parent
_CONFIGS = _PIPELINE_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _expand_vars(obj: Any, env: dict[str, str]) -> Any:
    if isinstance(obj, dict):
        return {k: _expand_vars(v, env) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_vars(x, env) for x in obj]
    if isinstance(obj, str):
        s = obj
        for _ in range(10):
            prev = s
            for key, val in env.items():
                s = s.replace(f"${{{key}}}", str(val))
            if s == prev:
                break
        return s
    return obj


def _load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_merged_config(project_id: str) -> dict[str, Any]:
    defaults = _load_yaml(_CONFIGS / "defaults.yaml")
    env: dict[str, str] = {
        "cosyvoice_root": os.environ.get(
            "TTS_COSYVOICE_ROOT", defaults.get("cosyvoice_root", "")
        ),
        "gpt_sovits_root": os.environ.get(
            "TTS_GPT_SOVITS_ROOT", defaults.get("gpt_sovits_root", "")
        ),
    }
    env["principal_sft_dir"] = (
        defaults.get("principal_sft_dir") or f"{env['cosyvoice_root']}/examples/principal_sft"
    ).replace("${cosyvoice_root}", env["cosyvoice_root"])
    pretrained = defaults.get("pretrained") or {}
    if isinstance(pretrained, dict):
        env["pretrained_cosyvoice3"] = str(pretrained.get("cosyvoice3", "")).replace(
            "${cosyvoice_root}", env["cosyvoice_root"]
        )
    gpt_root = defaults.get("gpt_sovits_root", "")
    if gpt_root:
        env["gpt_sovits_root"] = str(gpt_root).replace("${gpt_sovits_root}", env.get("gpt_sovits_root", gpt_root))

    defaults = _expand_vars(defaults, env)
    env.update(
        {
            "cosyvoice_root": defaults["cosyvoice_root"],
            "principal_sft_dir": defaults["principal_sft_dir"],
            "pretrained_cosyvoice3": defaults["pretrained"]["cosyvoice3"],
            "gpt_sovits_root": env.get("gpt_sovits_root") or defaults.get("gpt_sovits_root", ""),
        }
    )

    project_path = _PIPELINE_ROOT / "projects" / project_id / "project.yaml"
    if not project_path.is_file():
        raise FileNotFoundError(f"项目配置不存在: {project_path}")

    project = _expand_vars(_load_yaml(project_path), env)
    model_id = project.get("model", "cosyvoice3")
    model_path = _CONFIGS / "models" / f"{model_id}.yaml"
    if not model_path.is_file():
        raise FileNotFoundError(f"模型配置不存在: {model_path}")
    model = _expand_vars(_load_yaml(model_path), env)

    cfg = _deep_merge(_deep_merge(defaults, model), project)
    cfg["_pipeline_root"] = str(_PIPELINE_ROOT)
    cfg["_project_id"] = project_id
    cfg["_project_root"] = str(_PIPELINE_ROOT / "projects" / project_id)
    return cfg
