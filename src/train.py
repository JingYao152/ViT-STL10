from tqdm import tqdm


def train_one_epoch(model, trainloader, criterion, optimizer, device, epoch, writer):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    progress_bar = tqdm(trainloader, desc=f"Epoch {epoch+1}", leave=False)

    for i, (inputs, labels) in enumerate(progress_bar):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()

        # 记录梯度信息
        global_step = epoch * len(trainloader) + i
        for name, param in model.named_parameters():
            if param.grad is not None:
                writer.add_histogram(f'gradients/{name}', param.grad, global_step)

        optimizer.step()

        running_loss += loss.item()
        progress_bar.set_postfix(loss=running_loss / (i + 1))

    avg_loss = running_loss / len(trainloader)
    writer.add_scalar('Loss/train', avg_loss, epoch)
    return avg_loss