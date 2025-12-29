import csv
import datetime
import os
import torch
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from eval import evaluate
from train import train_one_epoch
# from visual import plot_metrics
from vit import ViT
from data import get_data_loaders

# trainloader, testloader, classes = get_data_loaders(16)
# v.load_state_dict(torch.load('vit_model.pth'))


# --- 【新增】CSV记录函数 ---
def setup_csv_logger(output_dir, optimizer_name):
    """设置CSV日志文件并写入表头"""
    csv_path = os.path.join(output_dir, f'{optimizer_name}_training_log.csv')

    # 如果文件不存在，创建并写入表头
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'epoch', 'train_loss', 'accuracy',
                'precision', 'recall', 'f1_score', 'learning_rate_backbone',
                'learning_rate_head', 'stop_reason'
            ])

    return csv_path

def log_to_csv(csv_path, epoch, train_loss, metrics, lr_backbone, lr_head, stop_reason=''):
    """将训练指标记录到CSV文件"""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            timestamp,
            epoch + 1,  # 从1开始计数
            f"{train_loss:.6f}",
            f"{metrics['accuracy']:.6f}",
            f"{metrics['precision']:.6f}",
            f"{metrics['recall']:.6f}",
            f"{metrics['f1']:.6f}",
            f"{lr_backbone:.8f}",
            f"{lr_head:.8f}",
            stop_reason
        ])

def main():
    # --- 超参数设置 ---
    CONFIG = {
        "epochs": 100,
        "batch_size": 16,
        "lr": 1e-4,
        "device": "cpu",
        "output_dir": "training_results_patch16_img224",
        "image_size" : 224,
        "patch_size" : 16,
        "num_classes" : 10,
        "dim" : 192,
        "depth" : 4,
        "heads" : 6,
        "mlp_dim" : 768,
        "dropout" : 0.05,
        "emb_dropout" : 0.05,
        "target_accuracy": 0.90,  # 目标准确率
        "patience": 10,           # Loss没有改善的epoch数
        "min_delta": 0.001,      # 改善的最小阈值
    }

    # 定义要测试的优化器
    optimizers = {
        # "AdamW": optim.AdamW,
        # "SGD": optim.SGD,
        # "RMSprop": optim.RMSprop,
        # "Adagrad": optim.Adagrad,
        # "Adam": optim.Adam,
        "AdaFactor": optim.Adafactor,
    }

    # 创建输出目录
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    print(f"正在使用设备: {CONFIG['device']}")
    print(f"早停设置: 目标准确率={CONFIG['target_accuracy']}, 耐心值={CONFIG['patience']}, 最小改善={CONFIG['min_delta']}")
    # --- 加载数据 ---
    trainloader, testloader, classes = get_data_loaders(CONFIG["batch_size"])

    # 【新增】早停相关变量
    best_loss = float('inf')
    patience_counter = 0

    # --- 循环训练不同的优化器 ---
    for name, optimizer_class in optimizers.items():
        print(f"\n{'='*20} 开始使用 {name} 优化器进行训练 {'='*20}")

        # --- 初始化 ---
        # 为每个优化器创建一个子目录
        run_dir = os.path.join(CONFIG["output_dir"], name)
        os.makedirs(run_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=os.path.join(run_dir, 'tensorboard_logs'))

        csv_path = setup_csv_logger(run_dir, name)
        print(f"训练日志将保存到: {csv_path}")

        # 初始化模型
        model = ViT(
            image_size = CONFIG["image_size"],
            patch_size = CONFIG["patch_size"],
            num_classes = CONFIG["num_classes"],
            dim = CONFIG["dim"],
            depth = CONFIG["depth"],
            heads = CONFIG["heads"],
            mlp_dim = CONFIG["mlp_dim"],
            dropout = CONFIG["dropout"],
            emb_dropout = CONFIG["emb_dropout"],
            dim_head=CONFIG["dim"]//CONFIG["heads"]
        ).to(CONFIG["device"])

        # 初始化优化器和损失函数
        optimizer = optimizer_class(model.parameters(), lr=CONFIG["lr"])
        if name == "SGD": # SGD 通常需要动量
            optimizer = optimizer_class(model.parameters(), lr=CONFIG["lr"], momentum=0.99)

        criterion = nn.CrossEntropyLoss()

        # 记录历史指标
        history = {
            'train_loss': [],
            'accuracy': [],
            'precision': [],
            'recall': [],
            'f1': []
        }

        # --- 训练和评估循环 ---
        for epoch in range(CONFIG["epochs"]):
            train_loss = train_one_epoch(model, trainloader, criterion, optimizer, CONFIG["device"], epoch, writer)
            metrics = evaluate(model, testloader, CONFIG["device"])

            print(f"Epoch {epoch+1}/{CONFIG['epochs']} - "
                  f"Loss: {train_loss:.4f}, "
                  f"Accuracy: {metrics['accuracy']:.4f}, "
                  f"Precision: {metrics['precision']:.4f}, "
                  f"Recall: {metrics['recall']:.4f}, "
                  f"F1: {metrics['f1']:.4f}")

            # 记录历史
            history['train_loss'].append(train_loss)
            for key in metrics:
                history[key].append(metrics[key])
                writer.add_scalar(f'Metrics/{key}', metrics[key], epoch)

            # 【新增】记录到CSV文件
            log_to_csv(csv_path, epoch, train_loss, metrics,CONFIG["lr"],0)

            # 检查是否达到目标准确率
            if metrics['accuracy'] >= CONFIG['target_accuracy']:
                print(f"🎉 达到目标准确率 {CONFIG['target_accuracy']}!")
                stop_reason = "target_accuracy_reached"
                # 记录最后一次的停止原因
                log_to_csv(csv_path, epoch, train_loss, metrics,
                           CONFIG['lr'], lr_head=0, stop_reason=stop_reason)
                break

            # 检查Loss是否改善
            if train_loss < best_loss - CONFIG['min_delta']:
                best_loss = train_loss
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"Loss 未改善，耐心计数器: {patience_counter}/{CONFIG['patience']}")

            # 【新增】检查是否应该早停
            if patience_counter >= CONFIG['patience']:
                print(f"🚨 早停触发！Loss 在 {CONFIG['patience']} 个epoch内未改善")
                stop_reason = f"early_stopping_patience_{CONFIG['patience']}"
                # 记录最后一次的停止原因
                log_to_csv(csv_path, epoch, train_loss, metrics,
                           CONFIG['lr'], lr_head=0, stop_reason=stop_reason)
                break

        writer.close()

        # --- 可视化和保存 ---
        # plot_metrics(history, name, run_dir)

        # --- 保存模型权重 ---
        model_path = os.path.join(run_dir, f'vit_cifar10_{name}.pth')
        # torch.save(model.state_dict(), model_path)
        # print(f"模型权重已保存到: {model_path}")
        best_loss=float("inf")
        patience_counter=0



if __name__ == '__main__':
    main()