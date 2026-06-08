# gravity_field · 《命名的时刻》导览 TTS 实验

本目录汇总该次音色克隆合成实验的**原文、切分文本、合成音频、脚本与配置**。  
模型权重仍在原训练/预训练路径，见 `config/paths.env`。

## 目录结构

```
gravity_field/
├── README.md                 # 本说明
├── source/                   # 原始导览稿
│   ├── full.txt
│   └── summarized.txt
├── source/
│   ├── 6_to_12/   12_to_20/   over_40/   # 各年龄段适配稿
│   └── original/                           # 原版备份
├── text_segments/            # 按行切分：{年龄段}/{full|summarized}/001.txt
├── output/
│   ├── wav/{年龄段}/{full|summarized}/    # 合成音频
│   └── manifests/                          # 含年龄段与 instruct 记录
├── scripts/
│   ├── split_by_line.sh      # 从 source 重新切分
│   ├── batch_infer_gravity_field.sh   # 批量合成（输出到本目录）
│   └── batch_infer_gravity_field.cosyvoice_sft.sh  # 早期副本（输出到 inference/）
└── config/
    └── paths.env             # 路径与 checkpoint 配置
```

## 年龄段一键流程

```bash
cd /222042021/hehongkai/tts_personalization/local_exp/gravity_field/scripts
source /222042021/hehongkai/venv/bin/activate   # 若用 venv

# 1. 按行切分（source/{年龄段}/*.txt → text_segments/）
bash split_by_line.sh all all

# 2. 批量合成（同一 prompt_wav + 各年龄段不同 instruct，见 config/paths.env）
export SKIP_MERGE=1          # 权重已 merge 过时加上
bash batch_infer_gravity_field.sh all all

# 只跑某一档，例如 6–12 岁精简版：
# bash split_by_line.sh 6_to_12 summarized
# bash batch_infer_gravity_field.sh 6_to_12 summarized
```

### instruct 说明（重要）

CosyVoice3 **instruct2** 会把 `instruct_text` 与正文拼在一起再生成。微调时几乎固定为：

`You are a helpful assistant.<|endofprompt|>`

若使用**纯中文长 instruct**（即使带了 `<|endofprompt|>`），模型常把指令当成要读的内容，出现你遇到的「亲切活泼、博物馆带小朋友参观」被反复插入正文。

**推荐做法：**

1. 批量合成默认 `INSTRUCT_FOR_BATCH` = 训练同款英文 instruct；**年龄段差异主要靠 `source/6_to_12` 等已改好的正文**。
2. 若仍想带一点风格，用官方格式：`You are a helpful assistant. 请用XX语气。<|endofprompt|>`（见 `paths.env`），并设 `USE_AGE_INSTRUCT=1`。
3. 长段落可加 `NO_TEXT_SPLIT=1`，减少按句切多段时的接缝与重复。

### 预训练 CosyVoice3 对比（不加载微调权重）

```bash
cd /222042021/hehongkai/tts_personalization/cosyVoice
source /222042021/hehongkai/venv/bin/activate

python /222042021/hehongkai/tts_personalization/local_exp/gravity_field/scripts/infer_pretrained_compare.py \
  --text_file /222042021/hehongkai/tts_personalization/local_exp/gravity_field/text_segments/6_to_12/full/002.txt \
  --prompt_wav /222042021/hehongkai/tts_personalization/audios/split_chunks/chunk_14.wav \
  --out_dir /222042021/hehongkai/tts_personalization/local_exp/gravity_field/output/wav/compare_pretrained \
  --variants default,child,happy
```

输出：`002_pretrained_default.wav`、`002_pretrained_child.wav` 等，与 `002_fixed.wav`（微调）对比。

## 与仓库其他路径的关系

| 内容 | 本目录副本 | 原路径（仍可沿用） |
|------|-----------|-------------------|
| 原文 / 切分 | `source/`, `text_segments/` | `local_exp/text_input/gravity_field/` |
| 合成 wav | `output/wav/` | `inference/gravity_field/` |
| 推理代码 | 调用 `cosyVoice/.../infer_finetuned.py` | 不变 |
| 权重 | — | `cosyvoice3_principal_work/`, `pretrained_models/` |

后续新实验建议在 `local_exp/` 下新建并列目录（如 `gravity_field_v2/`），避免覆盖本批产出。
