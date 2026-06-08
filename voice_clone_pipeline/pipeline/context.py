"""运行上下文：解析配置中的路径与常用属性。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.config import load_merged_config


class RunContext:
    def __init__(
        self,
        project_id: str,
        cfg: dict[str, Any] | None = None,
        *,
        model_override: str | None = None,
    ):
        self.cfg = cfg or load_merged_config(project_id)
        if model_override:
            self.cfg["model"] = model_override
        self.project_id = self.cfg.get("project_id", project_id)
        self.project_root = Path(self.cfg["_project_root"])
        self.pipeline_root = Path(self.cfg["_pipeline_root"])
        self.project_type = self.cfg.get("type", "voice_clone")
        self.model_id = self.cfg.get("model", "cosyvoice3")

        self.cosyvoice_root = Path(self.cfg.get("cosyvoice_root", ""))
        self.principal_sft_dir = Path(self.cfg.get("principal_sft_dir", ""))
        pretrained = self.cfg.get("pretrained") or {}
        pt_key = self.model_id if self.model_id in pretrained else "cosyvoice3"
        self.pretrained_dir = Path(pretrained.get(pt_key, pretrained.get("cosyvoice3", ".")))
        self.python = Path(self.cfg.get("python", "python3"))

        dirs = self.cfg.get("dirs") or {}
        self._rel = lambda key, default: self._resolve_path(
            self.cfg.get(key) or dirs.get(key) or default
        )

    def _resolve_path(self, p: str | Path) -> Path:
        path = Path(p)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    @property
    def raw_audio_dir(self) -> Path:
        return self._resolve_path(self.cfg.get("raw_audio_dir", "raw_audio"))

    @property
    def work_dir(self) -> Path:
        return self._resolve_path(self.cfg.get("work_dir", "work"))

    @property
    def artifacts_dir(self) -> Path:
        return self._resolve_path(self.cfg.get("dirs", {}).get("artifacts", "artifacts"))

    @property
    def merged_dir(self) -> Path:
        if self.cfg.get("merged_dir"):
            return Path(self.cfg["merged_dir"]).resolve()
        return (self.artifacts_dir / "merged").resolve()

    @property
    def prompt_wav(self) -> Path:
        return Path(self.cfg["prompt_wav"]).resolve()

    @property
    def instruct(self) -> str:
        return self.cfg.get("instruct") or self.cfg.get("default_instruct", "")

    @property
    def synthesis_root(self) -> Path:
        return self._resolve_path("synthesis")

    @property
    def synthesis_lines_dir(self) -> Path:
        if self.cfg.get("synthesis_lines_dir"):
            return Path(self.cfg["synthesis_lines_dir"]).resolve()
        p = self.synthesis_root / "lines"
        if p.is_dir():
            return p
        return self.synthesis_root

    @property
    def output_dir(self) -> Path:
        return self._resolve_path(self.cfg.get("dirs", {}).get("output", "output"))

    @property
    def output_wav_dir(self) -> Path:
        sub = self.cfg.get("infer", {}).get("output_subdir", "wav")
        return self.output_dir / sub

    @property
    def logs_dir(self) -> Path:
        rel = self.cfg.get("dirs", {}).get("logs", "logs")
        d = self._resolve_path(rel)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def section(self, name: str) -> dict:
        """合并 model 级与 project 级配置段（project 覆盖 model）。"""
        model = self.model_cfg().get(name) or {}
        project = self.cfg.get(name) or {}
        if not isinstance(model, dict) or not isinstance(project, dict):
            return project if project else (model if isinstance(model, dict) else {})
        return {**model, **project}

    def log_file(self, name: str) -> Path:
        return self.logs_dir / name

    def model_cfg(self) -> dict:
        return self.cfg

    def train_stages(self) -> list[str]:
        stages = self.cfg.get("train_stages")
        if stages:
            return list(stages)
        if self.model_id == "gpt_sovits":
            return ["s1", "s2"]
        return ["llm", "flow", "hifigan"]

    @property
    def gpt_sovits_root(self) -> Path:
        root = self.cfg.get("gpt_sovits_root") or (self.cfg.get("paths") or {}).get("root")
        return Path(str(root)).expanduser().resolve() if root else Path()
