"""模型注册表。"""
from __future__ import annotations

from pipeline.adapters.base import ModelAdapter
from pipeline.adapters.cosyvoice3 import CosyVoice3Adapter
from pipeline.adapters.gpt_sovits import GptSovitsAdapter

_REGISTRY: dict[str, type[ModelAdapter]] = {
    "cosyvoice3": CosyVoice3Adapter,
    "gpt_sovits": GptSovitsAdapter,
}

# 模型元信息（CLI list-models 用）
_MODEL_META: dict[str, dict] = {
    "cosyvoice3": {
        "status": "ready",
        "description": "Fun-CosyVoice3 SFT + instruct2 推理（已接入）",
    },
    "gpt_sovits": {
        "status": "ready",
        "description": "GPT-SoVITS v2：prepare → s1/s2 训练 → inference_cli（需 TTS_GPT_SOVITS_ROOT）",
    },
}


def registered_models() -> list[str]:
    return list(_REGISTRY.keys())


def model_meta(model_id: str) -> dict:
    return _MODEL_META.get(model_id, {"status": "unknown", "description": ""})


def get_adapter(model_id: str) -> ModelAdapter:
    cls = _REGISTRY.get(model_id)
    if cls is None:
        raise KeyError(
            f"未知模型: {model_id}，已注册: {registered_models()}。"
            " 新增模型见 docs/ADDING_MODEL.md"
        )
    return cls()
