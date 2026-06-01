import os
import random
from collections import defaultdict
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.models import efficientnet_b5, EfficientNet_B5_Weights
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler
import pandas as pd
from tqdm import tqdm


# ----------- 설정값 -----------
train_dir = "./datas/train"
batch_size = 16  # 처음엔 24로 시작
num_epochs = 10
num_workers = 4  # ✅ 멀티프로세싱 설정 추가

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
label_map = {'FAKE': 0, 'REAL': 1}

# ----------- 전처리 -----------
val_transform = transforms.Compose([
    transforms.Resize((456, 456)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ----------- 커스텀 데이터셋 -----------
class FrameDataset(Dataset):
    def __init__(self, file_paths, transform=None):
        self.file_paths = file_paths
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        label = 0 if 'FAKE' in img_path else 1
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

if __name__ == "__main__":
    # ----------- 영상별로 프레임 정리 -----------
    video_dict = defaultdict(list)
    for label in ['FAKE', 'REAL']:
        class_dir = os.path.join(train_dir, label)
        for fname in os.listdir(class_dir):
            if not fname.endswith('.png'):
                continue
            video_name = fname.split('_')[0]
            full_path = os.path.join(class_dir, fname)
            video_dict[(label, video_name)].append(full_path)

    train_items, val_items, test_items = [], [], []
    test_keys = []

    for label in ['FAKE', 'REAL']:
        videos = [k for k in video_dict.keys() if k[0] == label]
        random.shuffle(videos)
        n = len(videos)
        n_train = int(n * 0.6)
        n_val = int(n * 0.2)

        train_keys = videos[:n_train]
        val_keys = videos[n_train:n_train + n_val]
        test_keys += videos[n_train + n_val:]

        for k in train_keys:
            train_items.extend(video_dict[k])
        for k in val_keys:
            val_items.extend(video_dict[k])
        for k in videos[n_train + n_val:]:
            test_items.extend(video_dict[k])

    # ----------- 데이터 로더 -----------
    train_loader = DataLoader(FrameDataset(train_items, transform=val_transform),
                              batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(FrameDataset(val_items, transform=val_transform),
                            batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    # ----------- 모델 설정 -----------
    net = efficientnet_b5(weights=EfficientNet_B5_Weights.IMAGENET1K_V1)
    net.classifier[1] = nn.Linear(net.classifier[1].in_features, 1)
    net = net.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(net.parameters(), lr=0.0001)
    scaler = GradScaler(device_type='cuda')

    # ----------- 학습 루프 -----------
    history = []

    for epoch in range(num_epochs):
        net.train()
        train_loss, train_correct = 0.0, 0

        for images, labels in tqdm(train_loader, desc=f"[Epoch {epoch+1}] Train"):
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            with autocast(device_type='cuda'):
                outputs = net(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * labels.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            train_correct += (preds == labels).sum().item()

        net.eval()
        val_loss, val_correct = 0.0, 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"[Epoch {epoch+1}] Val"):
                images = images.to(device)
                labels = labels.float().unsqueeze(1).to(device)

                outputs = net(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                preds = (torch.sigmoid(outputs) >= 0.5).float()
                val_correct += (preds == labels).sum().item()

        train_acc = train_correct / len(train_items)
        val_acc = val_correct / len(val_items)
        history.append([epoch + 1, train_loss / len(train_items), train_acc,
                        val_loss / len(val_items), val_acc])

        print(f"[Epoch {epoch+1}] Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")