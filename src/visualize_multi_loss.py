import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import os

# 设置中文字体支持
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['PingFang SC', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 优化器列表
optimizers = ['Adam', 'AdamW', 'Adagrad', 'AdaFactor', 'SGD', 'RMSProp']

# 创建图形
plt.figure(figsize=(12, 8))

# 颜色映射
colors = {
	'Adam': '#1f77b4',      # 蓝色
	'AdamW': '#ff7f0e',     # 橙色
	'Adagrad': '#2ca02c',   # 绿色
	'AdaFactor': '#d62728', # 红色
	'SGD': '#9467bd',       # 紫色
	'RMSProp': '#8c564b'    # 棕色
}

# 读取每个优化器的数据并绘制
for optimizer in optimizers:
	filename = f"training_results_patch16_img192/{optimizer}/{optimizer}_training_log.csv"

	try:
		# 读取CSV文件
		df = pd.read_csv(filename)

		# 绘制loss曲线
		plt.plot(df['epoch'], df['train_loss'],
		         color=colors[optimizer],
		         linewidth=2,
		         label=optimizer,
		         alpha=0.9)

		print(f"成功加载 {filename}，共 {len(df)} 个epoch")

	except FileNotFoundError:
		print(f"警告：找不到文件 {filename}")
	except Exception as e:
		print(f"读取 {filename} 时出错：{e}")

# 设置图形属性
plt.title('在Patch为16时不同优化器的训练Loss对比', fontsize=16, fontweight='bold')
plt.xlabel('Epoch', fontsize=14)
plt.ylabel('Train Loss', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=12, framealpha=0.9)

# 设置坐标轴范围（如果需要）
plt.tight_layout()

# 保存图片
plt.savefig('optimizers_loss_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("图表已保存为 'base_patch16_img192_optimizers_loss_comparison.png'")
