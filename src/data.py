import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms


def get_data_loaders(batch_size=64):
    """获取 STL-10 的训练和测试 DataLoader"""
    # 1. 定义数据预处理/增强
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)), # 随机裁剪
        transforms.RandomHorizontalFlip(),                   # 随机水平翻转
        transforms.ToTensor(),                              # 转换为PyTorch张量
        # 使用ImageNet的均值和标准差进行归一化
        transforms.Normalize((0.4467, 0.4398, 0.4066), (0.2242, 0.2215, 0.2239)),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),                              # 转换为PyTorch张量
        # 使用与训练时相同的参数进行归一化
        transforms.Normalize((0.4467, 0.4398, 0.4066), (0.2242, 0.2215, 0.2239)),
    ])

    # 2. 下载并加载数据集
    trainset = torchvision.datasets.STL10(root='./data', split="train", download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.STL10(root='./data', split="test", download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    # 3. 定义类别标签
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

    return trainloader, testloader, classes


def get_imagenet_loaders(batch_size=64, data_root='./imagenet'):
    """获取 ImageNet 的训练和验证 DataLoader"""
    # 定义数据预处理/增强
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    transform_val = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 加载 ImageNet 数据集
    trainset = torchvision.datasets.ImageFolder(root=f'{data_root}/train', transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    valset = torchvision.datasets.ImageFolder(root=f'{data_root}/val', transform=transform_val)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    return trainloader, valloader