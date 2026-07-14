import torch
from torch.utils.data import Dataset
from PIL import Image
import os

class TuDuiData(Dataset):
    def __init__(self, root_dir, label_dir, transform=None):
        self.root_dir = root_dir
        self.label_dir = label_dir
        self.transform = transform
        self.path = os.path.join(root_dir, label_dir)
        self.image_path = os.listdir(self.path)
    
    def __getitem__(self, index):
        image_name = self.image_path[index]
        image_path = os.path.join(self.path, image_name)
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image)
        if self.label_dir == "ants":
            label_num = 0
        else:
            label_num = 1
        label = torch.tensor(label_num, dtype=torch.long)
        return image, label

    def __len__(self):
        return len(self.image_path)
    
# root_dir = 'dataset/train'
# ants_label_dir = 'ants'
# bees_label_dir = 'bees'
# ants_dataset = TuDuiData(root_dir, ants_label_dir)
# bees_dataset = TuDuiData(root_dir, bees_label_dir)

# train_dataset = ants_dataset + bees_dataset