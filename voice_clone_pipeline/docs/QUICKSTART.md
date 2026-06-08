# 快速上手 — voice_clone_pipeline

本指南面向**最终用户**：用自有录音克隆音色，或对已有权重批量合成语音。

---

## 0. 前置条件

| 项 | 要求 |
|----|------|
| Python | 已配置 `/222042021/hehongkai/venv`（或自行设置 `PYTHON`） |
| GPU | 训练与推理建议 CUDA |
| CosyVoice3 | 预训练权重在 `cosyVoice/pretrained_models/Fun-CosyVoice3-0.5B` |
| 磁盘 | `work/` 训练产物、`output/` 合成结果 |

```bash
source /222042021/hehongkai/venv/bin/activate
cd /222042021/hehongkai/tts_personalization/local_exp/voice_clone_pipeline
```

查看已支持模型：

```bash
bash scripts/run.sh list-models
bash scripts/run.sh model-info cosyvoice3
```

---

## 1. 五分钟：仅推理（已有微调权重）

适合：已完成校长微调，只需合成导览稿。

**示例项目**：`gravity_field`（配置已指向现有 `text_segments` 与 `merged` 权重）。

```bash
# 合成第 2 段（路径见 project.yaml）
bash scripts/run.sh run --project gravity_field --stages infer --start 2 --end 2
```

输出目录（当前配置）：

```text
local_exp/gravity_field/output/wav/6_to_12/full/002.wav
```

修改合成范围：编辑 `projects/gravity_field/project.yaml` 中的 `synthesis_lines_dir`、`infer.output_subdir`。

---

## 2. 完整流程：新说话人音色克隆

### 2.1 创建项目（交互选择模型）

```bash
bash scripts/init_project.sh my_speaker
# 终端提示: 1) cosyvoice3  2) gpt_sovits

# 非交互 / 脚本中指定:
bash scripts/init_project.sh my_speaker --model cosyvoice3
MODEL_CHOICE=2 bash scripts/init_project.sh my_gsv
```

`project.yaml` 中会写入 `model: cosyvoice3` 或 `model: gpt_sovits`。

生成目录：

```text
projects/my_speaker/
  project.yaml
  raw_audio/      ← 放训练数据
  synthesis/      ← 放待合成文稿
  work/           ← 训练中间产物（可 gitignore）
  output/         ← 合成 wav
  logs/           ← 校验报告、训练日志
```

### 2.2 准备训练数据

在 `raw_audio/` 中成对放置：

```text
utt001.wav
utt001.txt
utt002.wav
utt002.txt
```

规范见 [DATASET.md](DATASET.md)（采样率、时长、配对）。

### 2.3 编辑配置

编辑 `projects/my_speaker/project.yaml`：

```yaml
project_id: my_speaker
type: voice_clone
model: cosyvoice3
speaker_id: MY_SPEAKER

prompt_wav: raw_audio/utt001.wav   # 推理默认参考句
instruct: "You are a helpful assistant.<|endofprompt|>"

train_stages: [llm, flow, hifigan]   # 可只训部分，如 [flow, hifigan]
```

### 2.4 校验 → 准备 → 训练 → 合并

```bash
# 1) 数据集校验（产出 logs/dataset_manifest.tsv）
bash scripts/run.sh run --project my_speaker --stages validate

# 2) 仅看路径，不执行
bash scripts/run.sh run --project my_speaker --stages validate,prepare,train --dry-run

# 3) 全流程（耗时长，需 GPU）
bash scripts/run.sh run --project my_speaker --stages validate,prepare,train,merge
```

训练日志：`projects/my_speaker/logs/train_llm.log` 等。

合并后推理权重默认在 `projects/my_speaker/artifacts/merged/`（或 `project.yaml` 的 `merged_dir`）。

### 2.5 切分文稿并批量合成

```bash
# 长稿放入 synthesis/sources/full.txt
bash scripts/run.sh run --project my_speaker --stages split_text --source-file sources/full.txt

# 批量合成 001～010
bash scripts/run.sh run --project my_speaker --stages infer --start 1 --end 10
```

结果：`projects/my_speaker/output/wav/001.wav` …

---

## 3. Pipeline 阶段一览

| Stage | 作用 | voice_clone | inference_only |
|-------|------|:-------------:|:----------------:|
| `validate` | 检查 wav/txt、时长、采样率 | ✓ | 跳过 |
| `prepare` | Kaldi → parquet | ✓ | 跳过 |
| `train` | 微调 llm/flow/hifigan | ✓ | 跳过 |
| `merge` | 整理推理权重 | ✓ | 可选 |
| `split_text` | 长文本 → 001.txt … | ✓ | ✓ |
| `infer` | 批量/单条合成 | ✓ | ✓ |

```bash
bash scripts/run.sh run --project <id> --stages <逗号分隔阶段>
```

---

## 4. 示例项目

| 项目 | 类型 | 用途 |
|------|------|------|
| `principal` | voice_clone | 校长数据；指向现有 `split_chunks` 与 `cosyvoice3_principal_work` |
| `gravity_field` | inference_only | 导览批量合成 |

从旧脚本迁移见 [MIGRATION.md](MIGRATION.md)。

---

## 5. 常用配置

### 环境变量

| 变量 | 作用 |
|------|------|
| `TTS_COSYVOICE_ROOT` | CosyVoice 仓库根目录 |
| `TTS_GPT_SOVITS_ROOT` | GPT-SoVITS 根目录（占位模型） |
| `CUDA_VISIBLE_DEVICES` | GPU 编号 |
| `PYTHON` | `run.sh` 使用的解释器 |

### 续训 checkpoint

```yaml
# projects/my_speaker/project.yaml
checkpoints:
  flow: /path/to/work/exp/cosyvoice3/flow/epoch_10_whole.pt
```

### 推理参数

```yaml
infer:
  skip_merge: true
  no_text_split: true    # 长句单段合成，避免切分导致 instruct 泄漏
```

---

## 6. 故障排查

| 现象 | 处理 |
|------|------|
| 校验失败：采样率 | 原始 44.1kHz 可设 `validate.fail_on_sample_rate: false`（prepare 会 resample） |
| 校验失败：时长 | 调整 `validate.min_duration_sec` / `max_duration_sec` |
| 合成读出 instruct 文案 | 使用默认英文 instruct；长句加 `no_text_split: true` |
| 音色不像目标说话人 | 确认 `prompt_wav` 与微调数据一致；勿误用纯预训练 CV3 |
| `未知模型` | `bash scripts/run.sh list-models` 查看已注册 id |

---

## 7. GPT-SoVITS 流程

### 安装上游（一次性）

```bash
git clone https://github.com/RVC-Boss/GPT-SoVITS.git /path/to/GPT-SoVITS
cd /path/to/GPT-SoVITS
pip install -r requirements.txt
# 按官方文档下载 GPT_SoVITS/pretrained_models/gsv-v2final-pretrained 等

export TTS_GPT_SOVITS_ROOT=/path/to/GPT-SoVITS
```

### 训练与合成

```bash
bash scripts/init_project.sh my_gsv --model gpt_sovits
# raw_audio: 建议每段 3～15 秒，中文 txt
bash scripts/run.sh run --project my_gsv --stages validate,prepare,train,merge
bash scripts/run.sh run --project my_gsv --stages infer --start 1 --end 3
```

权重：`artifacts/merged/gpt.ckpt`、`sovits.pth`（及 `manifest.json`）。

```bash
bash scripts/run.sh model-info gpt_sovits
```

---

## 8. Python API（单条推理）

```python
from pathlib import Path
from pipeline.context import RunContext
from pipeline.registry import get_adapter
from pipeline.adapters.base import InferRequest

ctx = RunContext("gravity_field")
adapter = get_adapter("cosyvoice3")
adapter.infer_one(
    ctx,
    InferRequest(
        text="大家好，欢迎来到美术馆。",
        out_wav=Path("output/test.wav"),
    ),
)
```

---

## 9. 更多文档

- [架构设计](ARCHITECTURE.md)
- [数据集规范](DATASET.md)
- [迁移说明](MIGRATION.md)
- [接入新模型](ADDING_MODEL.md)
