import torch
import torchvision
from torch import nn

#方式1 -> 加载模型

model = torch.load("vgg16_method1.pth",weights_only=False)
print(model)

#方式2 ->加载模型
vgg16 = torchvision.models.vgg16(pretrained=False)
model = torch.load("vgg16_method2.pth",weights_only=False)
vgg16.load_state_dict(model)
print(vgg16)

#陷阱1
class Tudui(nn.Module):
    def __init__(self):
        super(Tudui, self).__init__()
        self.conv1 = nn.Conv2d(3,64,kernel_size=3)
    def forward(self, x):
        x = self.conv1(x)
        return x

model = torch.load("tudui_method1.pth",weights_only=False)
print(model)