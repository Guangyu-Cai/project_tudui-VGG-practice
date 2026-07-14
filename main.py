from datetime import datetime

from read_data import TuDuiData
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader
from model import TuDuiModel
import torch.nn as nn
import torch
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter

# Define device
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(device)

# Create transform
train_transform = transforms.Compose([
    # 强制缩放至 32×32
    transforms.Resize((32, 32)),
    # 可选增强
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(32, padding=4),
    # 转张量、归一化
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                         std=[0.2023, 0.1994, 0.2010])
])

# Create train dataset
root_dir = 'dataset/train'
ants_label_dir = 'ants'
bees_label_dir = 'bees'
ants_dataset_train = TuDuiData(root_dir, ants_label_dir, transform=train_transform)
bees_dataset_train = TuDuiData(root_dir, bees_label_dir, transform=train_transform)
train_dataset = ConcatDataset([ants_dataset_train, bees_dataset_train])

#Create test dataset
root_dir = 'dataset/val'
ants_label_dir = 'ants'
bees_label_dir = 'bees'
ants_dataset_test = TuDuiData(root_dir, ants_label_dir, transform=train_transform)
bees_dataset_test = TuDuiData(root_dir, bees_label_dir, transform=train_transform)
test_dataset = ConcatDataset([ants_dataset_test, bees_dataset_test])

# Create train dataloader
train_loader = DataLoader(train_dataset, batch_size=60, shuffle=True, drop_last=True)

# Create test dataloader
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=True, drop_last=True)

# Create model
tudui_model = TuDuiModel()
tudui_model.to(device)

# Create loss function
loss_fn = nn.CrossEntropyLoss()
loss_fn.to(device)
    
# Create optimizer
learning_rate = 0.01
optimizer = torch.optim.SGD(tudui_model.parameters(), lr=learning_rate)

# Create tensorboard writer
writer = SummaryWriter("logs_train") 

total_train_step = 0
total_test_step = 0
epoch = 200

for i in range(epoch):
    print("------------The epoch {} start ------------".format(i+1))

    # Start training
    tudui_model.train()
    for data in train_loader:
        imgs, targets = data
        imgs, targets = imgs.to(device), targets.to(device)
        outputs = tudui_model(imgs)
        loss = loss_fn(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_train_step +=1
        # if total_train_step % 10 == 0:
        print("Total train step: {}, Loss: {}".format(total_train_step, loss.item()))
        writer.add_scalar("train_loss", loss.item(), total_train_step)

    # Start testing
    tudui_model.eval()
    total_test_loss = 0
    total_accuracy = 0
    with torch.no_grad():
        for data in test_loader:
            imgs, targets = data
            imgs, targets = imgs.to(device), targets.to(device)
            outputs = tudui_model(imgs)
            loss = loss_fn(outputs, targets)
            total_test_loss += loss
            accuracy = (outputs.argmax(1) == targets).sum()
            total_accuracy += accuracy

   # print("Total test loss: {}".format(total_test_loss))
    print("Total test accuracy: {}".format(total_accuracy/len(test_dataset)))
   # writer.add_scalar("test_loss", total_test_loss, total_test_step)
    writer.add_scalar("test_accuracy", total_accuracy/len(test_dataset), total_test_step)
    total_test_step += 1

writer.close()