# CIFAR-10 端到端图像分类（`cifar10-classifier`）

本模块将基础卷积网络升级为完整可复现的 CIFAR-10 训练、评估与单图推理流程，同时保留早期的极简 CPU / GPU 教学版训练脚本作为对照。

## 模型对比

| 模型 | 结构特点 | 参数量 | 20 轮最佳测试准确率（RTX 5060） |
| --- | --- | :---: | :---: |
| `Tudui`（Baseline） | 3 层 5×5 Conv + MaxPool + 2 层 FC，SGD（无 BN、无 ReLU、无数据增强） | 145,578 | `67.75%` |
| `Cifar10CNN`（Enhanced） | 3 阶段 `(Conv3×3-BN-ReLU)×2` + MaxPool + Global AvgPool + Dropout + RandomCrop/Flip + AdamW + 余弦退火 | 288,746 | **`87.47%`** |

![Training Curves](../assets/cifar10_training_curves.png)

## 运行方式

### 1. 模型维度与参数量检查

```powershell
python cifar10-classifier/model.py
```

输出：

```text
Tudui (Baseline): output=(64, 10), params=145,578
Cifar10CNN (Enhanced): output=(64, 10), params=288,746
```

### 2. 训练与评估（自动使用 GPU / CPU）

```powershell
# 训练增强版模型（默认 30 轮，可指定 --epochs 20）
python cifar10-classifier/train_and_eval.py --model enhanced --epochs 20 --batch-size 256

# 同时跑 baseline 与 enhanced 做对比并导出指标 JSON
python cifar10-classifier/train_and_eval.py --model both --epochs 20 --batch-size 256 --save-metrics metrics.json
```

最佳权重默认保存至 `cifar10-classifier/checkpoints/cifar10_<mode>_best.pth`（已加入 `.gitignore`）。

### 3. 单图推理（Top-3 概率输出）

```powershell
python cifar10-classifier/infer.py --image path/to/dog.png
```

实测示例输出：

```text
Image: dog.png | Model: enhanced | Device: cuda
  Top-1: dog          (99.64%)
  Top-2: cat          (0.34%)
  Top-3: horse        (0.01%)
```

### 4. 教学版基础训练脚本

`train_cpu.py` 与 `train_gpu.py` 保留了最直观的逐步训练循环与 TensorBoard 写入方式（`tensorboard --logdir logs_train`），便于初学者逐行对照理解 `zero_grad() → backward() → step()`。
