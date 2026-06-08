# 音色克隆流程框架 — 架构设计

> 目标：在 `local_exp/voice_clone_pipeline` 下提供**可配置、可扩展**的端到端流程，让用户用自有 `wav + 文本` 定制音色，并支持**多模型后端**（首期 CosyVoice3，后续可插 GPT-SoVITS 等）。

---

## 1. 设计原则

| 原则 | 说明 |
|------|------|
| **项目与框架分离** | 框架代码固定；用户数据在 `projects/<name>/` |
| **配置驱动** | 模型、路径、训练阶段、推理参数均来自 YAML，少改代码 |
| **模型可插拔** | 统一 `ModelAdapter` 接口，CosyVoice3 为第一实现 |
| **阶段可组合** | `prepare → train → merge → infer`，每步可单独跑、可跳过 |
| **复用现有资产** | CosyVoice 训练/推理仍调用 `tts_personalization/cosyVoice`，不 fork 模型代码 |

---

## 2. 目录结构（建议）

```text
local_exp/
├── README.md                          # local_exp 总览 + 指向本框架
├── gravity_field/                     # 业务实验（合成任务），可逐步迁入 projects/
└── voice_clone_pipeline/              # ★ 流程框架本体
    ├── README.md
    ├── docs/
    │   ├── ARCHITECTURE.md            # 本文
    │   ├── QUICKSTART.md              # 用户上手（后续补）
    │   └── MIGRATION.md               # 从 principal_sft 迁移说明
    ├── configs/
    │   ├── defaults.yaml              # 全局默认路径（cosyvoice 根目录等）
    │   └── models/
    │       ├── cosyvoice3.yaml        # 模型后端配置
    │       └── _template.yaml         # 新模型配置模板
    ├── pipeline/                      # Python 包
    │   ├── __init__.py
    │   ├── cli.py                     # 统一入口: python -m pipeline.cli
    │   ├── config.py                  # 加载 defaults + model + project
    │   ├── context.py                 # RunContext（路径、日志、元数据）
    │   ├── registry.py                # 模型注册表 MODEL_REGISTRY
    │   ├── runner.py                  # 按 stage 调度 adapter
    │   ├── adapters/
    │   │   ├── base.py                # ModelAdapter 抽象类
    │   │   └── cosyvoice3/
    │   │       ├── adapter.py
    │   │       ├── prepare.py
    │   │       ├── train.py
    │   │       ├── merge.py
    │   │       └── infer.py
    │   └── steps/                     # 与模型无关的通用步骤（可选）
    │       ├── validate_dataset.py
    │       └── split_text.py
    ├── scripts/
    │   ├── init_project.sh            # 从 templates/project 复制新项目
    │   └── run.sh                     # 薄封装: pipeline run --project X --stage Y
    ├── templates/
    │   └── project/                   # 新项目脚手架
    │       ├── project.yaml
    │       ├── raw_audio/             # 用户放入 wav+同名 txt
    │       ├── synthesis/             # 推理用文本（可选）
    │       └── README.md
    └── projects/                      # 用户/业务项目（建议 git 跟踪 yaml，大数据 gitignore）
        ├── .gitignore
        ├── principal/                 # 示例：对应现有校长微调
        │   └── project.yaml
        └── gravity_field/             # 示例：仅推理、多版本文稿
            └── project.yaml
```

---

## 3. 两类「项目」

### 3.1 `voice_clone`（完整克隆）

用户自备 **成对** `xxx.wav` + `xxx.txt`（与现有 `split_chunks` 相同）。

```text
projects/<name>/
  project.yaml
  raw_audio/
    utt001.wav
    utt001.txt
  work/                    # 训练中间产物（kaldi、parquet、exp）
  artifacts/               # 对外交付物
    merged/                # 推理用 merged 目录
    checkpoints/           # 或软链到 work/exp
  synthesis/               # 可选：待合成文本
    lines/001.txt
  output/                  # 合成 wav
    wav/
    manifests/
```

### 3.2 `inference_only`（仅合成）

已有微调权重，只做文本切分 + 批量推理（类似当前 `gravity_field`）。

```text
projects/<name>/
  project.yaml             # 指向已有 work/merged、prompt_wav
  synthesis/
  output/
```

---

## 4. 配置分层

```yaml
# configs/defaults.yaml — 机器级
cosyvoice_root: /path/to/tts_personalization/cosyVoice
venv_python: /path/to/venv/bin/python
pretrained_cosyvoice3: ${cosyvoice_root}/pretrained_models/Fun-CosyVoice3-0.5B
```

```yaml
# configs/models/cosyvoice3.yaml — 模型级
model_id: cosyvoice3
adapter: pipeline.adapters.cosyvoice3.adapter.CosyVoice3Adapter
train_stages: [llm, flow, hifigan]
default_instruct: "You are a helpful assistant.<|endofprompt|>"
sample_rate: 24000
prepare:
  dev_ratio: 0.05
  utts_per_parquet: 500
train:
  config: cosyvoice3_principal.yaml   # 相对 principal_sft/conf
merge:
  use_pretrained_hift: true
infer:
  mode: instruct2
  llm_ckpt: epoch_1_whole
  flow_ckpt: epoch_99_whole
```

```yaml
# projects/principal/project.yaml — 项目级
project_id: principal
type: voice_clone
model: cosyvoice3
speaker_id: PRINCIPAL
raw_audio_dir: raw_audio
work_dir: work
prompt_wav: raw_audio/chunk_14.wav   # 推理默认参考句（可指定）
instruct: ${models.cosyvoice3.default_instruct}
train_stages: [llm, flow, hifigan]
```

配置合并顺序：`defaults.yaml` → `models/<model>.yaml` → `projects/<id>/project.yaml`（后者覆盖前者）。

---

## 5. Pipeline 阶段定义

```mermaid
flowchart LR
  A[init] --> B[validate]
  B --> C[prepare]
  C --> D[train]
  D --> E[merge]
  E --> F[infer]
  G[split_text] -.-> F
```

| Stage | 作用 | 模型相关 |
|-------|------|----------|
| `init` | 从 `templates/project` 创建 `projects/<name>` | 否 |
| `validate` | 检查 wav/txt 配对、采样率、时长、空文本 | 否 |
| `prepare` | Kaldi 清单 → train/dev → embedding → speech token → parquet | **是** |
| `train` | 按 `train_stages` 训练 llm/flow/hifigan | **是** |
| `merge` | 整理 `artifacts/merged` 供推理 | **是** |
| `split_text` | 长文本按行/规则切分为 `synthesis/lines/` | 否 |
| `infer` | 单条或批量合成 | **是** |

CLI 示例：

```bash
# 全流程（克隆新项目）
./scripts/run.sh --project my_voice --stage validate,prepare,train,merge

# 仅推理
./scripts/run.sh --project gravity_field --stage infer

# 指定模型后端（覆盖 project.yaml）
./scripts/run.sh --project my_voice --model cosyvoice3 --stage train
```

---

## 6. ModelAdapter 接口（扩展点）

```python
class ModelAdapter(ABC):
    model_id: str

    def validate_env(self, ctx: RunContext) -> None: ...
    def prepare_data(self, ctx: RunContext) -> None: ...
    def train(self, ctx: RunContext, stages: list[str]) -> None: ...
    def merge_for_infer(self, ctx: RunContext) -> Path: ...
    def infer_one(self, ctx: RunContext, req: InferRequest) -> Path: ...
    def infer_batch(self, ctx: RunContext, manifest_path: Path) -> None: ...
```

**新增模型**（如 `gpt_sovits`）只需：

1. 增加 `configs/models/gpt_sovits.yaml`
2. 实现 `pipeline/adapters/gpt_sovits/adapter.py`
3. 在 `registry.py` 注册

框架的 `runner.py` 只认 `model_id`，不关心具体训练命令。

---

## 7. CosyVoice3 适配层（与现网对齐）

首期 adapter **包装** 现有脚本，避免重复实现：

| 框架步骤 | 调用现有实现 |
|----------|----------------|
| prepare | `principal_sft/prepare_kaldi_from_dir.py` + `split_train_dev.py` + `cosyVoice/tools/*.py` |
| train | `principal_sft/run_finetune.sh` 中 train 段（或拆出 `train_one`） |
| merge | `infer_finetuned.py` 内 `merge_infer_dir`（可抽出为 `merge.py`） |
| infer | `infer_finetuned.py`（`instruct2` + `skip_merge`） |

路径通过 `RunContext` 注入，不再写死在脚本里。

---

## 8. 与 `gravity_field` 的关系

| 现有 | 迁移后 |
|------|--------|
| `gravity_field/source/` | `projects/gravity_field/synthesis/sources/` 或保留为业务子目录 |
| `gravity_field/text_segments/` | `split_text` 产出 → `projects/gravity_field/synthesis/lines/` |
| `gravity_field/output/wav/` | `projects/gravity_field/output/wav/` |
| `gravity_field/scripts/batch_infer_*.sh` | `stage infer` + `project.yaml` |
| 校长训练数据 `audios/split_chunks` | `projects/principal/raw_audio/` |

`gravity_field` 可保留为「展览导览」业务文档；通用能力收拢到 `voice_clone_pipeline`。

---

## 9. 实施路线图（建议分三期）

### Phase 1 — 骨架 + CosyVoice3 打通（MVP）

- [ ] 目录与 `configs/defaults.yaml`、`models/cosyvoice3.yaml`
- [ ] `config.py` + `RunContext`
- [ ] `CosyVoice3Adapter` 封装 prepare / merge / infer（train 可先 shell 调用 `run_finetune.sh`）
- [ ] `init_project.sh`、`run.sh`
- [ ] 示例项目 `projects/principal`、`projects/gravity_field`

### Phase 2 — 训练纳入 Python + 校验

- [x] `validate_dataset`（时长、采样率、配对率、manifest / report）
- [x] `train` 完全由 adapter + YAML 驱动（checkpoint、DDP、日志）
- [x] 统一 `logs/dataset_manifest.tsv` 与 `projects/<id>/logs/`

### Phase 3 — 第二模型 + 文档

- [x] `GptSovitsAdapter` 占位 stub + `list-models` / `model-info` CLI
- [x] [QUICKSTART.md](QUICKSTART.md)、[DATASET.md](DATASET.md)、[MIGRATION.md](MIGRATION.md)、[ADDING_MODEL.md](ADDING_MODEL.md)
- [ ] 可选 WebUI / Gradio 不在此仓库，保持 CLI 优先

---

## 10. 用户上手路径（目标体验）

1. `bash scripts/init_project.sh my_speaker`
2. 将 `wav` + 同名校本 `txt` 放入 `projects/my_speaker/raw_audio/`
3. 编辑 `projects/my_speaker/project.yaml`（参考音、instruct、训练阶段）
4. `bash scripts/run.sh --project my_speaker --stage validate,prepare,train,merge`
5. 文本放入 `synthesis/`，执行 `--stage split_text,infer`
6. 在 `output/wav/` 取结果

---

## 11. 非目标（当前版本不做）

- 不内置语音转换（Seed-VC 等）链路
- 不提供「无音频仅文本」自动生成语气
- 不替代 CosyVoice 官方训练代码，仅编排调用
- 不做多说话人混合数据集管理（仅单说话人 `spk_id`）

---

## 12. 开放问题（实现前可确认）

1. **大文件是否进 git**：`work/`、`output/` 默认 `.gitignore`，仅跟踪 `project.yaml` 与 `configs`
2. **cosyVoice 路径**：默认相对 `tts_personalization/cosyVoice`，支持环境变量 `TTS_COSYVOICE_ROOT` 覆盖
3. **推理是否强制默认 instruct**：建议项目级配置，文档写明 CosyVoice3 不要用纯中文长 instruct

---

*文档版本：v0.1 | 路径：`local_exp/voice_clone_pipeline/docs/ARCHITECTURE.md`*
