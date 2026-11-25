# SSCD 副本检索评估

对象是 Safebooru 的 `0040.tar` 和 `0041.tar`。全量图库共 11,497 张原图，全部成功解码。每张图覆盖 57 个变换格和 1 个原图控制格，共 666,826 个查询。四种模型输入使用同一份图库、查询和标注。

## 测试矩阵

| 变换 | 参数 |
|---|---|
| JPEG | 质量 75、40、15 |
| 降分辨率 | 长边 256、128、64 px，随后放大至长边 512 px |
| 裁剪 | 保留原图面积 80%、50%、25% |
| 翻转 | 水平、垂直、水平加垂直 |
| 旋转 | ±5°、±15°、±30° |
| 颜色 | 亮度偏移 ±15%、对比度偏移 ±30%、饱和度降至 20% |
| 模糊 | 长边 512 px 时高斯 σ 为 0.8、2、4 px |
| 文字遮挡 | 遮挡面积 5%、15%、30% |
| 截图加框 | 内容占画布 85%、60%、35% |
| 拉伸 | 宽高比乘以 0.8、1.25、1.6 |

三个组合各有 9 格，分别是裁剪 × JPEG、旋转 × 文字遮挡、加框 × 降分辨率。裁剪保持长宽比，中心在合法范围内均匀随机抽取。同源同面积档位共用裁剪框。所有随机参数由协议版本、固定种子和文件 SHA-256 派生。变换工作画布的长边上限为 1024 px，原图控制与参考图库使用原始解码图。模型预处理为 EXIF 转正、透明区域白底合成、取首帧、短边缩到 288 px 和 ImageNet 归一化。

## 标注与计分

- 原图是对应合成查询的正样本。按原图 SHA-256 合并字节完全相同的图。两个图库折均接受所有查询，查询的来源在哪一折，由该折计作有匹配查询。
- 双折按原版描述子余弦 ≥ 0.80 的疑似近重复连通分量分组。疑似近重复只影响分折及附加分差统计。22 对经目视审核的不同图片单独作为难负样本计分。
- 原版、中心化、白化和微调投影共用同一份骨干特征。检索用单位向量的余弦和 Top-10 候选，uAP 与 Recall@90% precision 使用官方 DISC 计分函数。Top-k 指找到任一已知正样本的比例。
- 分差按查询计算，取正样本最高余弦减最强非标注匹配余弦。空间统计在全量原图上计算，报告均值向量范数、随机不同图对平均余弦和协方差有效维度。

## 全量结果

检索列为 57 个变换格的宏平均。原图控制格在逐格文件中单列。

| 模型 | 混合 uAP | Top-1 / Top-5 / Top-10 | Recall@90% precision | 有效维度 |
|---|---:|---:|---:|---:|
| 原版直出 | 98.53% | 99.54% / 99.81% / 99.86% | 97.94% | 266 |
| 原版 + 中心化 | 98.99% | 99.45% / 99.75% / 99.80% | 98.72% | 265 |
| 原版 + 白化 | 99.28% | 99.54% / 99.79% / 99.83% | 99.43% | 481 |
| 微调投影直出 | 99.34% | 99.61% / 99.84% / 99.87% | 99.52% | 477 |

微调投影的分差中位数逐格平均为 `0.515`，原版为 `0.418`，旧白化为 `0.510`。随机图对平均余弦从原版的 `0.10024` 降至 `0.00014`，旧白化为 `0.000047`。相对原版，旋转 30° 加 5% 遮挡的 Top-1 下降 0.17 个百分点，该格混合 uAP 上升 1.99 个百分点。相对旧白化，单项 25% 面积裁剪的混合 uAP 下降约 0.08 个百分点。此评估覆盖合成副本，真实转载图另需标注。

## 检查和复跑

- [解冻骨干的全量对照](results/backbone-finetune/comparison.json)和[逐格数据](results/backbone-finetune/matrix-metrics.csv)沿用同一份矩阵、图库分折和标注。
- [计分口径复核](results/backbone-finetune/score-aggregation.json)比较逐格宏平均、跨格统一排序，以及有匹配查询比例降到 20% 后的结果。
- [逐格指标](results/matrix-metrics.csv)包含全量、0040 和 0041 的结果。
- [参数及分折清单](results/manifest.json.gz)包含每张原图实际使用的裁剪框、角度、种子协议和分折。可用 `gzip -dc results/manifest.json.gz` 查看。
- [投影对照](results/head-deltas.csv)、[空间统计及裁剪审核](results/head-analysis.json)、[难负样本](results/reviewed-hard-negatives.csv)和[难负样本结果](results/reviewed-hard-metrics.csv)可独立检查。
- `assets/projection.pt` 是微调模型的线性层参数。`assets/baselines.npz` 是中心化和白化推理基线的参数。

在可运行上游 SSCD 的 Python 环境中，从仓库根目录运行。需要 PyTorch、TorchVision、NumPy、Pillow 和 Classy Vision。默认配置用 CUDA，生成的缓存和复跑结果写到 `eval/run/`。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python eval/generate.py
python eval/evaluate.py
python eval/analyze.py
```

更换图片源时复制 [dataset.json](dataset.json)，编辑 `sources` 和 `output`，并给三个命令传入同一个 `--config`。源可以是未压缩的 TAR 或图片目录，路径相对于配置文件。生成阶段也支持 `--source 0040` 单独跑一包。

用 [dataset.backbone.json](dataset.backbone.json) 可同时评估已选骨干模型，缓存写在 `eval/run-backbone/`。需要按本机实际图包位置调整 `sources`。

```bash
python eval/generate.py --config eval/dataset.backbone.json
python eval/evaluate.py --config eval/dataset.backbone.json
python eval/summarize_backbone.py --config eval/dataset.backbone.json
python eval/audit_aggregation.py --config eval/dataset.backbone.json
```
