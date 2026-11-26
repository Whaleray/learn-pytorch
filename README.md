# PyTorch 学习记录

从读取图像和准备数据开始，搭建 CIFAR-10 分类模型，练习训练、评估和单张图片推理。

> **学习进度**　已完成小土堆 PyTorch 入门教程。

## 快速开始

在装有 PyTorch 的 Python 环境中，从仓库根目录运行模型示例。

```powershell
python model.py
```

终端会显示 `torch.Size([64, 10])`，即模型为 64 张输入图像分别输出 10 个类别分数。数据和图像练习还会用到 torchvision、Pillow、NumPy 和 TensorBoard。

## 练习索引

| 主题 | 脚本 |
| --- | --- |
| 数据读取与分批 | [自定义数据集](read_data.py) · [加载 CIFAR-10](dataset_transform.py) · [DataLoader](dataloader.py) |
| 图像变换 | [张量转换](transform.py) · [归一化、缩放和裁剪](useful_transform.py) |
| 网络层 | [模块](nn_module.py) · [卷积运算](nn_conv.py) · [卷积层](nn.conv2d.py) · [池化](nn.maxpool.py) · [激活函数](nn.relu.py) · [线性层](nn.linear.py) |
| 分类网络 | [用 Sequential 搭建网络](nn.seq.py) · [CIFAR-10 模型](model.py) |
| 损失与优化 | [损失函数](nn.loss.py) · [反向传播](nn.loss.network.py) · [优化器](nn.optim.py) |
| 模型复用 | [预训练模型](model_pretrained.py) · [保存模型](model_save.py) · [加载模型](model_load.py) |
| 训练、评估和推理 | [CPU 训练](train.py) · [CUDA 训练](train_gpu_1.py) · [单张图片分类](test.py) |
| 训练可视化 | [TensorBoard 基础](test_tb.py) · 各练习脚本中的 `SummaryWriter` |

## 运行训练与推理

- 从仓库根目录运行 `python train.py`。有 CUDA 环境时，可以运行 `python train_gpu_1.py` 使用 GPU 训练。
- 用 `tensorboard --logdir logs_train` 查看训练损失和测试准确率。卷积练习的日志可用 `tensorboard --logdir logs` 查看。
- 保存与加载练习按 `model_save.py`、`model_load.py` 的顺序运行。单张图片分类脚本需要在本地准备 `imgs/dog.png` 和 GPU 训练生成的 `tudui.0.pth`。

## 准备练习数据

- 先运行 `dataset_transform.py` 下载 CIFAR-10 到 `dataset/`，再运行 `dataloader.py`。
- `nn.conv2d.py` 和 `nn.maxpool.py` 会自动下载 CIFAR-10 到 `data/`。`nn.relu.py` 会读取该目录下已有的数据，并导入 `transform.py`。
- `read_data.py`、`test_tb.py`、`transform.py` 和 `useful_transform.py` 使用本地蚂蚁或蜜蜂图片。可把图片放到脚本指定的位置，或调整本地图片路径。
