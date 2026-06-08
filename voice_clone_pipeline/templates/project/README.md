# 音色克隆项目

## 训练数据（`raw_audio/`）

每条样本需成对出现：

- `utt001.wav` — 音频（推荐 24 kHz；44.1 kHz 也可，prepare 会重采样）
- `utt001.txt` — 与录音一致的文本

详见框架文档 [DATASET.md](../../docs/DATASET.md)。

## 合成文本（`synthesis/`）

- `sources/` — 长文稿原文（可选）
- `lines/` — 切分后的 `001.txt`（由 `split_text` 生成）

## 常用命令

在 `voice_clone_pipeline` 根目录执行：

```bash
# 编辑本目录 project.yaml 后
bash scripts/run.sh run --project <project_id> --stages validate
bash scripts/run.sh run --project <project_id> --stages validate,prepare,train,merge
bash scripts/run.sh run --project <project_id> --stages split_text --source-file sources/full.txt
bash scripts/run.sh run --project <project_id> --stages infer --start 1 --end 10
```

完整说明：[QUICKSTART.md](../../docs/QUICKSTART.md)
