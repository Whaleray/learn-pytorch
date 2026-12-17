# learn-pytorch

![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20%2B%20CUDA-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-CIFAR--10%20%26%20VGG16-0f172a?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)

按**深度学习技术栈**组织的 PyTorch 实践仓库，覆盖数据管线、核心神经网络算子与优化机制，以及一个完整可复现的 **CIFAR-10 图像分类对比实验与推理工具**。

---

## 实验效果预览（RTX 5060 GPU 实测）

在相同的 20 轮 CIFAR-10（50,000 训练 / 10,000 测试）实验下，对比基础 3 层卷积网络（`Tudui`）与加入 `BatchNorm2d` + `ReLU` + `RandomCrop/Flip` + `AdamW` + `CosineAnnealingLR` 的增强版网络（`Cifar10CNN`）：

| 模型架构 | 参数量 | 关键配置 | 20 轮最佳测试准确率 |
| --- | :---: | --- | :---: |
| `Tudui`（基线） | 145,578 | 3 层 5×5 Conv + MaxPool + SGD（无 BN / 无数据增强） | `67.75%` |
| `Cifar10CNN`（增强版） | 288,746 | 3 阶段 Conv-BN-ReLU + GAP + Dropout + 数据增强 + AdamW + 余弦退火 | **`87.47%`**（**+19.72%**） |

<p align="center">
  <img src="assets/cifar10_training_curves.png" alt="CIFAR-10 Training Curves Comparison" width="96%" />
  <br />
  <sub>训练/测试损失与准确率对比曲线：基线在第 10 轮后出现明显过拟合，增强版稳定收敛至 87.47%</sub>
</p>

| 10 类归一化混淆矩阵（增强版 CNN） | CIFAR-10 测试集样本预测 |
| :---: | :---: |
| ![CIFAR-10 Confusion Matrix](assets/cifar10_confusion_matrix.png) | ![CIFAR-10 Sample Predictions](assets/cifar10_predictions_grid.png) |
| 交通工具类召回率达 `91%–95%`，主要混淆集中在外观接近的 `cat` / `dog` | 单图实测 `dog.png`：Top-1 为 `dog`（`99.64%`） |

---

## 技术栈链路

```mermaid
flowchart LR
    A["data-pipeline<br/>Dataset / DataLoader / Transforms / TensorBoard"] --> B["neural-networks<br/>nn.Module / 卷积·池化·激活 / 损失与优化 / 迁移学习"]
    B --> C["cifar10-classifier<br/>基线 vs 增强版 CNN 训练评估 + CLI 推理"]
```

---

## 模块导航

### 1. 数据管线与可视化 · [`data-pipeline/`](data-pipeline/README.md)

| 脚本 | 主题 | 核心内容 |
| --- | --- | --- |
| [`custom_dataset.py`](data-pipeline/custom_dataset.py) | 自定义 `Dataset` | `__getitem__` / `__len__` 与数据集拼接 |
| [`build_label_files.py`](data-pipeline/build_label_files.py) | 批量标签脚本 | 按文件夹批量生成标注文本 |
| [`cifar10_dataset.py`](data-pipeline/cifar10_dataset.py) | 标准数据集加载 | `torchvision.datasets.CIFAR10` + `ToTensor` |
| [`dataloader_demo.py`](data-pipeline/dataloader_demo.py) | `DataLoader` 批处理 | `batch_size` / `shuffle` / `drop_last` |
| [`transforms_basics.py`](data-pipeline/transforms_basics.py) | 图像转张量 | `transforms.ToTensor()` |
| [`transforms_pipeline.py`](data-pipeline/transforms_pipeline.py) | 图像增强组合 | `Normalize` / `Resize` / `RandomCrop` / `Compose` |
| [`tensorboard_logging.py`](data-pipeline/tensorboard_logging.py) | TensorBoard 日志 | `SummaryWriter` 记录标量与图像 |

### 2. 神经网络核心组件 · [`neural-networks/`](neural-networks/README.md)

| 分类 | 脚本 |
| --- | --- |
| **网络层** | [`module_basics.py`](neural-networks/module_basics.py) · [`conv2d_functional.py`](neural-networks/conv2d_functional.py) · [`conv2d_layer.py`](neural-networks/conv2d_layer.py) · [`maxpool_layer.py`](neural-networks/maxpool_layer.py) · [`relu_sigmoid_layer.py`](neural-networks/relu_sigmoid_layer.py) · [`linear_layer.py`](neural-networks/linear_layer.py) · [`sequential_cnn.py`](neural-networks/sequential_cnn.py) |
| **损失与优化** | [`loss_functions.py`](neural-networks/loss_functions.py) · [`loss_backprop.py`](neural-networks/loss_backprop.py) · [`sgd_optimizer.py`](neural-networks/sgd_optimizer.py) |
| **迁移与存取** | [`vgg16_transfer.py`](neural-networks/vgg16_transfer.py) · [`checkpoint_save.py`](neural-networks/checkpoint_save.py) · [`checkpoint_load.py`](neural-networks/checkpoint_load.py) |

### 3. CIFAR-10 端到端图像分类 · [`cifar10-classifier/`](cifar10-classifier/README.md)

| 脚本 | 作用 |
| --- | --- |
| [`model.py`](cifar10-classifier/model.py) | 定义基线 `Tudui` 与增强版 `Cifar10CNN`，直接运行打印输出维度与参数量 |
| [`train_and_eval.py`](cifar10-classifier/train_and_eval.py) | 自动选择 CUDA/CPU，支持基线/增强版单跑或双模型对比，输出指标 JSON 与最佳权重 |
| [`infer.py`](cifar10-classifier/infer.py) | 单张图片推理 CLI，输出 Top-3 预测类别与概率 |
| [`train_cpu.py`](cifar10-classifier/train_cpu.py) · [`train_gpu.py`](cifar10-classifier/train_gpu.py) | 保留的极简教学版 CPU / CUDA 训练脚本 |

---

## 快速开始

### 安装依赖

```powershell
python -m pip install -r requirements.txt
```

> 若使用 NVIDIA GPU，请按本机 CUDA 版本从 [PyTorch 官网](https://pytorch.org/get-started/locally/) 安装对应的 `torch` / `torchvision`。

### 运行示例

```powershell
# 1. 检查基线与增强版模型输出维度和参数量
python cifar10-classifier/model.py

# 2. 训练增强版 CIFAR-10 CNN（自动检测 CUDA/CPU，自动下载数据）
python cifar10-classifier/train_and_eval.py --model enhanced --epochs 20

# 3. 完整复现基线 vs 增强版对比实验
python cifar10-classifier/train_and_eval.py --model both --epochs 20 --batch-size 256

# 4. 对任意本地图片做单图分类推理（输出 Top-3 概率）
python cifar10-classifier/infer.py --image path/to/image.png
```

---

## 仓库结构

```text
learn-pytorch/
├── data-pipeline/        # Dataset、DataLoader、Transforms 与 TensorBoard
├── neural-networks/      # 基础算子层、损失、优化器、VGG16 迁移与权重保存加载
├── cifar10-classifier/   # 端到端 CIFAR-10 分类模型、对比训练与 CLI 推理
├── assets/               # 实测训练曲线、混淆矩阵与预测样例图
├── requirements.txt
├── LICENSE
└── README.md
```

## 许可协议

本仓库代码采用 [MIT License](LICENSE)。
