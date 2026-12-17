# 神经网络组件、优化与模型复用（`neural-networks`）

本模块拆解 PyTorch 搭建深度学习模型的核心积木：从 `nn.Module` 骨架、各类基础算子层，到损失函数、反向传播、优化器、预训练模型微调与权重持久化。

## 脚本清单

| 分类 | 文件 | 核心内容 |
| --- | --- | --- |
| **模块与基础层** | `module_basics.py` | 继承 `nn.Module` 并定义前向传播 `forward()` |
| | `conv2d_functional.py` | `torch.nn.functional.conv2d` 手动卷积步长与填充实验 |
| | `conv2d_layer.py` | `nn.Conv2d` 在 CIFAR-10 批次图像上的特征图提取 |
| | `maxpool_layer.py` | `nn.MaxPool2d` 下采样及 `ceil_mode` 边界行为对比 |
| | `relu_sigmoid_layer.py` | `nn.ReLU` 与 `nn.Sigmoid` 非线性激活效果对比 |
| | `linear_layer.py` | `torch.flatten` + `nn.Linear` 全连接维度映射 |
| **网络组合与优化** | `sequential_cnn.py` | 使用 `nn.Sequential` 串联 CIFAR-10 卷积网络并输出计算图 |
| | `loss_functions.py` | `L1Loss`、`MSELoss` 与 `CrossEntropyLoss` 数值计算对照 |
| | `loss_backprop.py` | 前向损失计算与 `loss.backward()` 自动求导梯度回传 |
| | `sgd_optimizer.py` | `optim.SGD` 多轮迭代更新参数与梯度清零 `zero_grad()` |
| **迁移与持久化** | `vgg16_transfer.py` | 加载 `torchvision.models.vgg16` 并修改分类头适配 10 分类 |
| | `checkpoint_save.py` | 对比保存整模型与保存 `state_dict()`（推荐方式） |
| | `checkpoint_load.py` | 对应两种保存方式的加载流程与类定义依赖说明 |

## 运行示例

```powershell
# 查看卷积层与 Sequential 网络结构输出
python neural-networks/module_basics.py
python neural-networks/conv2d_functional.py
python neural-networks/loss_functions.py
```

> 注：`conv2d_layer.py`、`maxpool_layer.py`、`loss_backprop.py`、`sgd_optimizer.py` 会读取 CIFAR-10 数据集（首次运行自动下载至 `./data`）；`checkpoint_load.py` 需先运行 `checkpoint_save.py` 生成权重文件。
