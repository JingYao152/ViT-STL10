# 🚀 Vision Transformer (ViT) 图像分类实验项目

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**一个完整的 Vision Transformer 实现与优化器对比实验项目**

[项目介绍](#-项目介绍) • [功能特性](#-功能特性) • [快速开始](#-快速开始) • [使用指南](#-使用指南) • [项目结构](#-项目结构)

</div>

---

## 📖 项目介绍

本项目实现了一个完整的 **Vision Transformer (ViT)** 模型，并在 **STL-10** 数据集上进行图像分类任务。项目不仅提供了完整的 ViT 架构实现，还系统性地对比了多种优化器（Adam、AdamW、SGD、RMSprop、Adagrad、AdaFactor）在不同超参数配置下的性能表现，帮助深入理解 Vision Transformer 的训练特性和优化策略。

### 🎯 核心亮点

- ✨ **完整的 ViT 实现**：包含 Transformer、多头自注意力、前馈网络等核心模块
- 🔬 **系统性实验**：对比 6 种主流优化器的性能表现
- 📊 **丰富的可视化**：提供训练损失、准确率、F1 分数等多维度可视化
- 🎛️ **灵活的超参数配置**：支持不同模型深度、patch 大小、图像尺寸等配置
- 📈 **完善的训练监控**：TensorBoard 日志、CSV 训练记录、早停机制

---

## ✨ 功能特性

### 🧠 模型实现
- ✅ **Vision Transformer (ViT)**：完整的 Transformer 架构实现
- ✅ **对比模型**：ResNet50、DenseNet121、ConvNeXtBase

### 🎨 数据处理
- ✅ **STL-10 数据集**：自动下载和预处理
- ✅ **数据增强**：随机裁剪、水平翻转等增强策略
- ✅ **ImageNet 支持**：可扩展支持 ImageNet 数据集

### 🚀 训练功能
- ✅ **多优化器支持**：Adam、AdamW、SGD、RMSprop、Adagrad、AdaFactor
- ✅ **早停机制**：基于损失改善的自动早停
- ✅ **目标准确率停止**：达到目标准确率自动停止训练
- ✅ **梯度监控**：TensorBoard 记录梯度分布

### 📊 评估与可视化
- ✅ **多指标评估**：准确率、精确率、召回率、F1 分数
- ✅ **训练曲线可视化**：损失、准确率、F1 分数对比图
- ✅ **优化器对比**：不同优化器性能对比可视化
- ✅ **超参数分析**：不同配置下的性能对比

---

## 🏗️ 项目结构

```
ViT/
├── src/                          # 源代码目录
│   ├── vit.py                    # Vision Transformer 模型实现
│   ├── models.py                 # 对比模型（ResNet、DenseNet等）
│   ├── data.py                   # 数据加载和预处理
│   ├── train.py                  # 训练函数
│   ├── eval.py                   # 评估函数
│   ├── test.py                   # 测试脚本
│   ├── visualize_loss.py         # 损失可视化
│   ├── visualize_multi_accu.py   # 多优化器准确率对比
│   ├── visualize_multi_f1.py     # 多优化器F1分数对比
│   ├── visualize_multi_loss.py   # 多优化器损失对比
│   └── visualize_multi_sgd_loss.py  # SGD动量参数对比
├── data/                         # 数据集目录
│   └── stl10_binary/             # STL-10 数据集
├── training_results_*/            # 训练结果目录
│   ├── Adam/                     # Adam 优化器结果
│   ├── AdamW/                    # AdamW 优化器结果
│   ├── SGD/                      # SGD 优化器结果
│   └── ...                       # 其他优化器结果
├── requirement.txt               # 依赖包列表
└── README.md                     # 项目说明文档
```

---

## 🚀 快速开始

### 📦 环境搭建

#### 1. 克隆仓库

```bash
git clone https://github.com/JingYao152/ViT-STL10
cd ViT
```

#### 2. 创建虚拟环境（推荐）

```bash
# 使用 conda
conda create -n vit python=3.8
conda activate vit

# 或使用 venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

#### 3. 安装依赖

```bash
pip install -r requirement.txt
```

**主要依赖包：**
- `torch >= 2.8.0` - PyTorch 深度学习框架
- `torchvision >= 0.23.0` - 计算机视觉工具库
- `einops >= 0.8.1` - 张量操作库
- `matplotlib >= 3.9.4` - 可视化库
- `pandas >= 2.3.1` - 数据处理库
- `tensorboard >= 2.20.0` - 训练监控工具
- `scikit-learn >= 1.6.1` - 评估指标计算
- `tqdm >= 4.67.1` - 进度条显示

---

## 📚 使用指南

### 🎯 训练模型

#### 基础训练

修改 `src/test.py` 中的配置参数，然后运行：

```bash
cd src
python test.py
```

#### 配置说明

在 `test.py` 中可以修改以下关键参数：

```python
CONFIG = {
    "epochs": 100,              # 训练轮数
    "batch_size": 16,          # 批次大小
    "lr": 1e-4,                # 学习率
    "device": "cuda",          # 设备（"cuda" 或 "cpu"）
    "output_dir": "training_results_standard",  # 输出目录
    "image_size": 224,         # 图像尺寸
    "patch_size": 16,          # Patch 大小
    "num_classes": 10,         # 类别数（STL-10为10）
    "dim": 192,                # 嵌入维度
    "depth": 4,                # Transformer 深度
    "heads": 6,                # 注意力头数
    "mlp_dim": 768,            # MLP 隐藏层维度
    "dropout": 0.05,           # Dropout 率
    "emb_dropout": 0.05,       # 嵌入层 Dropout
    "target_accuracy": 0.90,   # 目标准确率（达到后停止）
    "patience": 10,            # 早停耐心值
    "min_delta": 0.001,        # 损失改善最小阈值
}
```

#### 选择优化器

在 `test.py` 中取消注释要使用的优化器：

```python
optimizers = {
    "Adam": optim.Adam,
    "AdamW": optim.AdamW,
    "SGD": optim.SGD,
    "RMSprop": optim.RMSprop,
    "Adagrad": optim.Adagrad,
    "AdaFactor": optim.Adafactor,
}
```

#### 训练输出

训练过程中会生成：
- 📁 **CSV 训练日志**：`{output_dir}/{optimizer}/{optimizer}_training_log.csv`
- 📊 **TensorBoard 日志**：`{output_dir}/{optimizer}/tensorboard_logs/`
- 💾 **模型权重**：`{output_dir}/{optimizer}/vit_cifar10_{optimizer}.pth`

### 📊 可视化训练结果

#### 1. 查看 TensorBoard

```bash
tensorboard --logdir=training_results_standard/Adam/tensorboard_logs
```

然后在浏览器中打开 `http://localhost:6006` 查看训练曲线。

#### 2. 生成对比图表

项目提供了多个可视化脚本，用于对比不同优化器的性能：

**损失对比：**
```bash
cd src
python visualize_multi_loss.py
```

**准确率对比：**
```bash
python visualize_multi_accu.py
```

**F1 分数对比：**
```bash
python visualize_multi_f1.py
```

**SGD 动量参数对比：**
```bash
python visualize_multi_sgd_loss.py
```

**单个优化器损失曲线：**
```bash
python visualize_loss.py
```

> 💡 **提示**：运行可视化脚本前，请确保对应的训练结果 CSV 文件存在于相应目录中。

### 🔍 评估模型

训练完成后，可以使用 `eval.py` 中的 `evaluate()` 函数评估模型：

```python
from eval import evaluate
import torch

# 加载模型
model = ViT(...)
model.load_state_dict(torch.load('path/to/model.pth'))
model.eval()

# 评估
metrics = evaluate(model, testloader, device)
print(f"准确率: {metrics['accuracy']:.4f}")
print(f"精确率: {metrics['precision']:.4f}")
print(f"召回率: {metrics['recall']:.4f}")
print(f"F1 分数: {metrics['f1']:.4f}")
```

---

## 🧪 实验配置

### 已完成的实验配置

项目包含多个实验配置目录，展示了不同超参数下的训练结果：

- `training_results_standard/` - 基准配置
- `training_results_depth2/` - 深度为 2 的配置
- `training_results_depth3/` - 深度为 3 的配置
- `training_results_patch16/` - Patch 大小为 16
- `training_results_patch16_img192/` - Patch 16，图像尺寸 192
- `training_results_patch16_img224/` - Patch 16，图像尺寸 224
- `training_results_momentum0.5/` - SGD 动量 0.5
- `training_results_momentum0.75/` - SGD 动量 0.75
- `training_results_momentum0.95/` - SGD 动量 0.95
- `training_results_momentum0.99/` - SGD 动量 0.99

---

## 📈 实验结果

### 支持的优化器

| 优化器 | 特点 | 适用场景 |
|--------|------|----------|
| 🟦 **Adam** | 自适应学习率，结合动量和 RMSprop | 通用推荐 |
| 🟧 **AdamW** | Adam 的权重衰减改进版 | 推荐用于 ViT |
| 🟪 **SGD** | 随机梯度下降，可配置动量 | 需要精细调参 |
| 🟩 **RMSprop** | 自适应学习率，适合非平稳目标 | RNN/非凸优化 |
| 🟨 **Adagrad** | 累积梯度平方，自动降低学习率 | 稀疏梯度场景 |
| 🟥 **AdaFactor** | 内存高效的 Adam 变体 | 大模型训练 |

### 评估指标

训练过程中会记录以下指标：
- ✅ **准确率 (Accuracy)**：分类正确的样本比例
- ✅ **精确率 (Precision)**：预测为正例中真正为正例的比例
- ✅ **召回率 (Recall)**：真正例中被正确预测的比例
- ✅ **F1 分数 (F1-Score)**：精确率和召回率的调和平均

---

## 🛠️ 技术栈

- **深度学习框架**：PyTorch 2.8.0
- **数据处理**：torchvision, pandas
- **可视化**：matplotlib, tensorboard
- **张量操作**：einops
- **评估指标**：scikit-learn

---

## 📝 代码示例

### 创建 ViT 模型

```python
from vit import ViT

model = ViT(
    image_size=224,
    patch_size=16,
    num_classes=10,
    dim=192,
    depth=4,
    heads=6,
    mlp_dim=768,
    dropout=0.05,
    emb_dropout=0.05
)
```

### 训练一个 Epoch

```python
from train import train_one_epoch
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('logs')
train_loss = train_one_epoch(
    model, trainloader, criterion, 
    optimizer, device, epoch, writer
)
```

### 评估模型

```python
from eval import evaluate

metrics = evaluate(model, testloader, device)
print(f"准确率: {metrics['accuracy']:.4f}")
```

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！


---

## 📄 许可证

本项目采用 MIT 许可证。详情请参阅 [LICENSE](LICENSE) 文件。

---

## 🙏 致谢

- 感谢 [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929) 论文的作者
- 感谢 PyTorch 社区提供的优秀框架
- 感谢所有贡献者的支持

---

## 📮 联系方式

如有问题或建议，欢迎通过以下方式联系：

- 📧 提交 Issue
- 💬 发起 Discussion

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给个 Star！⭐**

Made with ❤️ by JingYao152

</div>

