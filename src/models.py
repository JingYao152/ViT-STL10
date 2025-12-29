import torch
import torch.nn as nn
from torchvision import models
from einops import rearrange
import os


class ResNet50(nn.Module):
    """
    使用预训练的ResNet50模型进行STL-10分类
    """
    def __init__(self, num_classes=10, pretrained=True):
        super(ResNet50, self).__init__()
        # 加载预训练的ResNet50
        self.resnet = models.resnet50(pretrained=pretrained)
        # 修改最后的全连接层以适应STL-10的类别数
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
        
    def forward(self, x):
        return self.resnet(x)


class DenseNet121(nn.Module):
    """
    使用预训练的DenseNet-121模型进行STL-10分类
    """
    def __init__(self, num_classes=10, pretrained=True):
        super(DenseNet121, self).__init__()
        # 加载预训练的DenseNet-121
        self.densenet = models.densenet121(pretrained=pretrained)
        # 修改最后的分类层以适应STL-10的类别数
        self.densenet.classifier = nn.Linear(self.densenet.classifier.in_features, num_classes)
        
    def forward(self, x):
        return self.densenet(x)


class ConvNeXtBase(nn.Module):
    """
    使用预训练的ConvNeXt Base模型进行STL-10分类
    """
    def __init__(self, num_classes=10, pretrained=True):
        super(ConvNeXtBase, self).__init__()
        # 加载预训练的ConvNeXt Base
        self.convnext = models.convnext_base(pretrained=pretrained)
        # 修改最后的分类层以适应STL-10的类别数
        self.convnext.classifier[2] = nn.Linear(self.convnext.classifier[2].in_features, num_classes)
        
    def forward(self, x):
        return self.convnext(x)