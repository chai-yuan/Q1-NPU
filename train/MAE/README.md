# Q1-NPU MAE QAT 实验框架 (`train/MAE/`)

面向 `Q1-NPU v3`（`Q1_0` / `G=128` + `W1A8` + `Aux` 通道 `bias`）的纯 ViT Masked Autoencoder（遮罩图像补全）量化感知训练（QAT）实验代码，用于快速验证：
1. **纯 `Q1_0`（含首尾 `patch_embed` 与 `decoder_pred`）** 在 Image2Image 任务上的重建精度；
2. **加宽敏感层维度**（如 `--dec-dim`、`--pred-hidden`、`--enc-ffn-dim`）对缓解 `Q1_0` 量化损害的效果；
3. 不同模型档位（`micro / nano / tiny / small / base`）与输入分辨率（`64 / 128 / 192 / 224`）下的收敛速度与画质权衡。

---

## 1. 准备数据集

```bash
# Oxford 102 Flowers (~330 MB, 8,189 张高清花卉图，单领域极易快速看到重建效果)
python3 train/MAE/prepare_dataset.py --dataset flowers

# Oxford-IIIT Pets 仅猫咪子集 (~2,400 张高清猫咪图)
python3 train/MAE/prepare_dataset.py --dataset pets-cats

# 或直接索引任意本地图片目录
python3 train/MAE/prepare_dataset.py --dataset local --local-dir /path/to/images --out-dir train/MAE/data/my_imgs
```

---

## 2. 运行训练与对照实验

每个评估周期会自动在 `<out-dir>/samples/epoch_XXXX.png` 保存 **`原图 | 遮罩图 | 纯模型输出 | 拼接重建图`** 4 列对比图，并在 `<out-dir>/metrics.jsonl` 记录掩码区 MSE 与 PSNR。

```bash
# 1) 纯 Q1_0（默认，99.5% 权重为 Q1_0）
python3 train/MAE/train_mae.py --preset micro --data-dir train/MAE/data/flowers \
  --quant-mode q1_pure --epochs 30 --batch-size 32

# 2) FP32 基线对照
python3 train/MAE/train_mae.py --preset micro --data-dir train/MAE/data/flowers \
  --quant-mode fp32 --epochs 30 --batch-size 32

# 3) Q1_0 主干 + 高精度首尾层对照
python3 train/MAE/train_mae.py --preset micro --data-dir train/MAE/data/flowers \
  --quant-mode q1_body --epochs 30 --batch-size 32

# 4) 纯 Q1_0 + 加宽敏感解码/输出头（测试维度加宽对 Q1_0 质量的补偿）
python3 train/MAE/train_mae.py --preset micro --data-dir train/MAE/data/flowers \
  --quant-mode q1_pure --dec-dim 384 --pred-hidden 512 --epochs 30 --batch-size 32

# 5) 开启 Q8_G128 动态激活量化（对齐 hw/v3 W1A8 硬件行为）
python3 train/MAE/train_mae.py --preset micro --data-dir train/MAE/data/flowers \
  --quant-mode q1_pure --act-quant --epochs 30 --batch-size 32

# 6) 自定义分辨率与模型档位（例如 64x64 极速验证或 224x224 高清训练）
python3 train/MAE/train_mae.py --preset nano --img-size 128 --patch-size 16 --data-dir train/MAE/data/flowers
python3 train/MAE/train_mae.py --preset small --img-size 224 --patch-size 16 --data-dir train/MAE/data/flowers
```
