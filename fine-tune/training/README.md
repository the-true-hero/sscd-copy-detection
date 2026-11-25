# Safebooru 微调

从仓库根目录运行。训练用支持 CUDA 和 BF16 的 PyTorch、TorchVision、Classy Vision、NumPy 和 Pillow。`SSCD_IMAGES` 指向解包后平铺的 0030–0039 原图，文件名与 `splits/` 清单一致。`SSCD_RUN_DIR` 默认是 `output/danbooru`，保存中间特征和新训练权重。

```bash
export PYTHONPATH="$PWD:$PWD/eval${PYTHONPATH:+:$PYTHONPATH}"
export SSCD_IMAGES=/path/to/unpacked/images
python training/cache_features.py
```

线性投影训练依次运行三轮配置。最终扩展阶段使用 8,980 张对比训练原图和 7,964 张额外原图约束向量均值及协方差。额外原图的最终名单已经固定，见 `splits/regularization-selected.json`。

```bash
python training/cache_mixed.py
python training/train_projection.py
python training/extend_projection.py
python training/expand_projection.py
python training/export_projection.py \
  output/danbooru/projection/expanded12-epoch32.head.pt \
  output/danbooru/linear-projection-optimized.classy.pt
```

骨干训练默认从已下载的 `checkpoints/linear-projection-optimized.classy.pt` 出发。`--batch` 是同一次损失使用的原图数量，`--block` 是一次反传的视图上限。

```bash
python training/train_backbone.py --mode stage4 --batch 256 --block 384 --epochs 4
python training/train_backbone.py --mode stage4 --batch 1024 --block 384 --epochs 4
python training/train_backbone.py --mode all --batch 1024 --block 256 --epochs 4
python training/train_backbone.py --mode all --batch 4096 --block 256 --epochs 4
python training/train_backbone.py --mode all --batch 4096 --block 512 --epochs 12 --tag=-matched
python training/fit_projection_bias.py
```

偏置脚本优先使用本次运行选出的全骨干权重，也可直接用已下载权重。它把训练原图按原比例缩到短边 288，只优化最后线性层的偏置。各组新权重保存为 `projection-bias-only-short288.pt`，前后对照写入 `output/danbooru/backbone/deployment-bias-development.json`。历史开发集结果位于 [results](results/)，全量测试结果见 [eval](../eval/README.md)。
