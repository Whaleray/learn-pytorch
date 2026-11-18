# PyTorch 学习记录

用小实验练习数据加载、图像变换、卷积、池化、激活函数和 TensorBoard。

| 主题 | 练习 |
| --- | --- |
| Dataset、DataLoader | `read_data.py`、`dataset_transform.py`、`dataloader.py` |
| 图像变换 | `transform.py`、`useful_transform.py` |
| 模块、卷积、池化、激活函数 | `nn_module.py`、`nn_conv.py`、`nn.conv2d.py`、`nn.maxpool.py`、`nn.relu.py` |
| TensorBoard | `test_tb.py`，以及各实验脚本里的 `SummaryWriter` |

## 运行

在仓库根目录运行。环境使用兼容版本的 Python、PyTorch 和 torchvision，图像与日志实验还用到 Pillow、NumPy 和 TensorBoard。

```powershell
python nn_module.py
python nn_conv.py
```

- `dataset_transform.py` 将 CIFAR-10 下载到 `dataset/`，可先运行它，再运行 `dataloader.py`。
- `nn.conv2d.py` 和 `nn.maxpool.py` 使用 `data/` 下的 CIFAR-10，并启用下载。`nn.relu.py` 还会导入 `transform.py`，需要后者使用的本地图片。
- `read_data.py`、`test_tb.py`、`transform.py` 和 `useful_transform.py` 需要脚本中指定的蚂蚁或蜜蜂图片。可从原项目复制图片到对应位置，或在本地调整脚本的图片路径。
- 例如运行 `python nn.conv2d.py` 后，可用 `tensorboard --logdir logs` 查看卷积实验的日志。
