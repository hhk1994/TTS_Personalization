# 从旧脚本迁移到 voice_clone_pipeline

## 概念对照

| 旧路径 / 脚本 | 新框架 |
|---------------|--------|
| `audios/split_chunks/` | `projects/<id>/raw_audio/` 或 `raw_audio_dir` 绝对路径 |
| `cosyvoice3_principal_work/` | `work_dir` |
| `cosyvoice3_infer_merged/` | `merged_dir` |
| `principal_sft/run_finetune.sh` | `--stages validate,prepare,train,merge` |
| `principal_sft/infer_finetuned.py` | `--stages infer` |
| `gravity_field/scripts/batch_infer_*.sh` | `projects/gravity_field` + `--stages infer` |
| `gravity_field/text_segments/` | `synthesis_lines_dir` 或 `split_text` 产出 |

## 校长音色（principal）

已提供 `projects/principal/project.yaml`，指向现有数据与权重，无需搬文件：

```bash
cd local_exp/voice_clone_pipeline
bash scripts/run.sh run --project principal --stages validate
bash scripts/run.sh run --project gravity_field --stages infer --start 2 --end 2
```

## 导览合成（gravity_field）

业务目录 `local_exp/gravity_field/` 仍保留文稿与输出；pipeline 项目 `projects/gravity_field/project.yaml` 通过绝对路径引用：

- `synthesis_lines_dir` → `text_segments/...`
- `output` → `gravity_field/output`

逐步迁移建议：

1. 将 `source/*.txt` 放入 `projects/gravity_field/synthesis/sources/`
2. 用 `--stages split_text` 生成 `synthesis/lines/`
3. 更新 `project.yaml` 的 `synthesis_lines_dir` 指向新项目内路径

## 环境变量

| 旧习惯 | 新变量 |
|--------|--------|
| 手动 `export CUDA_VISIBLE_DEVICES` | `project.yaml` 或 shell 中 export，train 会传入子进程 |
| 改 cosyVoice 路径 | `TTS_COSYVOICE_ROOT` |
| （未来）GPT-SoVITS 路径 | `TTS_GPT_SOVITS_ROOT` |

## CosyVoice3 instruct 注意

微调与批量推理请使用英文前缀格式：

```text
You are a helpful assistant.<|endofprompt|>
```

勿在 `infer` 中使用过长纯中文 `instruct_text`，否则可能被读进音频（见历史 `002_test.wav` 问题）。
