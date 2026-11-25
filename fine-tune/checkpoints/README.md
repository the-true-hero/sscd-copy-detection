# checkpoints

> 由于文件过大，权重将放到 Github Release 中，不再放于此处

以下为微调后的权重，建议使用 `all-layers-b4096-linear-projection-optimized` 或者 `linear-projection-optimized`。

| 文件名 | 描述 |
|---|---|
| `sscd_disc_mixup` | Meta 预训练权重 |
| `linear-projection-optimized` | 冻结骨干后微调投影层，第 32 轮 |
| `all-layers-b1024` | 解冻全部骨干，batch 1,024，第 4 轮 |
| `all-layers-b4096` | 解冻全部骨干，batch 4,096，第 4 轮 |
| `all-layers-b4096-optimized` | 解冻全部骨干，batch 4,096，第 12 轮 |
| `all-layers-b4096-linear-projection-optimized` | 在 `all-layers-b4096-optimized` 基础上，优化最后线性层的偏置，使归一化后的向量均值接近零 |

可从仓库根目录生成 [TorchVision 权重](../training/export_torchvision.py)和 [TorchScript](../training/export_torchscript.py)：

```bash
PYTHONPATH="$PWD" python training/export_torchvision.py checkpoints/linear-projection-optimized.classy.pt
PYTHONPATH="$PWD" python training/export_torchscript.py checkpoints/linear-projection-optimized.classy.pt
```