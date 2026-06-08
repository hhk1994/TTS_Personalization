# voice_clone_pipeline

可配置的**单说话人音色克隆**流程框架：数据校验 → 训练准备 → 微调 → 权重合并 → 批量合成。

- **首期模型**：CosyVoice3（包装现有 `cosyVoice/examples/principal_sft`）
- **扩展方式**：新增 `configs/models/<id>.yaml` + `pipeline/adapters/<id>/`

## 文档

| 文档 | 说明 |
|------|------|
| [QUICKSTART.md](docs/QUICKSTART.md) | **用户上手**（克隆 / 推理 / 排错） |
| [DATASET.md](docs/DATASET.md) | 训练数据规范 |
| [MIGRATION.md](docs/MIGRATION.md) | 从 principal_sft / gravity_field 迁移 |
| [ADDING_MODEL.md](docs/ADDING_MODEL.md) | 接入新模型后端 |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | 架构与实施路线 |

## 状态

**Phase 1–3 已完成**：CosyVoice3 / GPT-SoVITS 双后端 + `init_project` 交互选模型 + 用户文档。

```bash
cd voice_clone_pipeline
bash scripts/run.sh list-models
bash scripts/run.sh run --project gravity_field --stages infer --start 2 --end 2
bash scripts/run.sh run --project principal --stages validate
```

```bash
bash scripts/init_project.sh my_voice          # 交互选择 cosyvoice3 / gpt_sovits
bash scripts/init_project.sh my_voice -m gpt_sovits
```

模型：`cosyvoice3`、`gpt_sovits`（需 `TTS_GPT_SOVITS_ROOT`）。

## 与业务实验的关系

| 路径 | 用途 |
|------|------|
| `voice_clone_pipeline/` | 通用流程框架 |
| `gravity_field/` | 《命名的时刻》导览合成实验（可迁入 `projects/gravity_field`） |
| 仓库根 `cosyVoice/` | 上游模型与训练代码（不被本框架复制） |
