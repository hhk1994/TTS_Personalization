# 接入新模型后端

框架通过 `ModelAdapter` + `configs/models/<id>.yaml` 扩展。已接入：**cosyvoice3**、**gpt_sovits**。

## 1. 注册适配器

```python
# pipeline/registry.py
_REGISTRY["your_model"] = YourModelAdapter
```

## 2. 实现 Adapter

继承 `pipeline.adapters.base.ModelAdapter`，实现：

| 方法 | 说明 |
|------|------|
| `validate_env` | 检查权重、依赖、路径 |
| `prepare_data` | 数据清单 / 特征 |
| `train` | 按 `train_stages` 微调 |
| `merge_for_infer` | 整理推理目录 |
| `infer_one` | 单条合成 |
| `infer_batch` | 可选；或复用 CosyVoice3 的批量逻辑 |

占位实现可继承 `StubModelAdapter`（见 `pipeline/adapters/stub_base.py`）。

## 3. 模型配置

复制 `configs/models/_template.yaml` → `configs/models/your_model.yaml`，填写 `sample_rate`、`train`、`infer` 等段。

项目 `project.yaml` 中指定：

```yaml
model: your_model
```

## 4. 路径与环境变量

在 `configs/defaults.yaml` 增加根路径，并在 `pipeline/config.py` 的 `env` 中支持 `TTS_*` 环境变量展开。

## 5. 验证

```bash
bash scripts/run.sh model-info your_model
bash scripts/run.sh run --project my_speaker --model your_model --stages validate --dry-run
```

## GPT-SoVITS（已实现）

包装上游 `GPT_SoVITS/prepare_datasets/*`、`s1_train.py`、`s2_train.py`、`inference_cli.py`，通过环境变量与临时配置调用，与 WebUI 流程对齐。

需设置 `TTS_GPT_SOVITS_ROOT` 指向克隆的 GPT-SoVITS 仓库。
