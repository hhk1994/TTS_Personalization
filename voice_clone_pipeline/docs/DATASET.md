# 训练数据集规范

## 目录结构

```text
projects/<id>/raw_audio/
  utt001.wav
  utt001.txt
  utt002.wav
  utt002.txt
```

- 每个 `wav` 必须有**同名** `txt`（仅扩展名不同）
- 文本为 UTF-8，单行或多行均可（校验时合并为空行后检查非空）

## 音频要求（默认，可在 `project.yaml` → `validate` 覆盖）

| 项 | 默认值 |
|----|--------|
| 采样率 | 24000 Hz |
| 时长 | 1～30 秒 |
| 格式 | PCM WAV（标准 `wave` 模块可读） |

校长 `split_chunks` 等长片段可在项目中放宽 `max_duration_sec`（见 `projects/principal/project.yaml`）。

## 校验命令

```bash
bash scripts/run.sh run --project my_speaker --stages validate
```

产出：

| 文件 | 说明 |
|------|------|
| `logs/dataset_manifest.tsv` | 每条 utt 的路径、时长、采样率、字数 |
| `logs/validate_report.json` | 汇总统计与失败列表 |

## 配置示例

```yaml
validate:
  expected_sample_rate: 24000
  min_duration_sec: 1.0
  max_duration_sec: 60.0
  min_pairs: 10
  strict_pairs: true
  fail_on_sample_rate: true
  fail_on_duration: true
  allow_orphan_txt: false
```

## 训练配置

训练参数在 `configs/models/cosyvoice3.yaml` → `train`，项目级可覆盖：

```yaml
train_stages: [llm, flow]          # 跳过 hifigan
cuda_visible_devices: "0,1"

checkpoints:                       # 续训
  flow: /path/to/epoch_10_whole.pt

train:
  job_id: 1986
  num_workers: 4
  log_to_console: false
```

日志：`logs/train_<stage>.log`、`logs/train_plan.json`。
