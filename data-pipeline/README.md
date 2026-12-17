# 数据加载、预处理与可视化（`data-pipeline`）

本模块聚焦 PyTorch 的数据输入管线，涵盖自定义 `Dataset`、批量加载 `DataLoader`、`torchvision.transforms` 图像变换以及 `TensorBoard` 实验可视化。

## 脚本清单

| 文件 | 主题 | 核心 API / 知识点 |
| --- | --- | --- |
| `custom_dataset.py` | 自定义数据集类 | 继承 `torch.utils.data.Dataset`，实现 `__getitem__`、`__len__` 及数据集拼接 |
| `build_label_files.py` | 数据集标签生成 | 按目录批量生成图像对应 `.txt` 标签文件 |
| `cifar10_dataset.py` | 标准数据集加载 | `torchvision.datasets.CIFAR10` 自动下载并配合 `ToTensor` 读取 |
| `dataloader_demo.py` | 小批量迭代加载 | `DataLoader` 的 `batch_size`、`shuffle`、`drop_last` 行为与 TensorBoard 展示 |
| `transforms_basics.py` | PIL → Tensor 转换 | `transforms.ToTensor()` 将图像转为 `[C, H, W]` 浮点张量 |
| `transforms_pipeline.py` | 常用预处理组合 | `Normalize`、`Resize`、`RandomCrop` 与 `Compose` 流水线串联 |
| `tensorboard_logging.py` | TensorBoard 日志记录 | `SummaryWriter.add_scalar` 与 `add_image` 写入标量和图像 |

## 说明

- `cifar10_dataset.py` 与 `dataloader_demo.py` 使用标准 CIFAR-10 数据集（首次运行会自动下载至 `./dataset`）。
- `custom_dataset.py`、`build_label_files.py`、`transforms_basics.py`、`transforms_pipeline.py` 与 `tensorboard_logging.py` 面向本地蚂蚁/蜜蜂示例数据集（`hymenoptera_data/`，未随仓库上传），运行前需准备对应目录或替换为本地图片路径。
- 启动 TensorBoard 查看日志：

```powershell
tensorboard --logdir logs
```
