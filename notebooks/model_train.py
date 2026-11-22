import torch, torch.nn as nn
import random
import os, numpy as np
import json
import csv
import rasterio
from pathlib import Path
from matplotlib import pyplot as plt
from src.utils import load_local_split
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import shutil
import subprocess
import warnings

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
print(torch.cuda.get_device_name(0))


path = "/usr/bin/nvidia-smi"

print("Existe :", os.path.exists(path))
print("Lecture :", os.access(path, os.R_OK))
print("Exécution :", os.access(path, os.X_OK))

# erase rasterio warnings
warnings.filterwarnings(
    "ignore",
    category=rasterio.errors.NotGeoreferencedWarning
)

class MobileNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        
        def dw_sep(in_ch, out_ch, stride=1):
            return nn.Sequential(
                # 1. Depthwise conv (filtre spatial)
                nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                # 2. Pointwise conv (1x1 pour changer le nombre de canaux)
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )
            
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            dw_sep(32, 64),
            dw_sep(64, 128, stride=2),
            dw_sep(128, 128),
            dw_sep(128, 256, stride=2),
            dw_sep(256, 256),
            dw_sep(256, 512, stride=2)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        return self.head(x)

num_classes = 16  # DOTA-v1.5
model_test = MobileNet(num_classes).to(device)
print(f'MobileNet: {sum(p.numel()  for p in model_test.parameters()):,} parameters')

LOCAL_CHIPPED_DATASET_ROOT = Path("/home/marius/Documents/NTUT/NTUT/Space_DP/DATASET_MIDTERM")
LOCAL_MODEL_ROOT = Path("/home/marius/Documents/NTUT/NTUT/Space_DP")

X_train, Y_train = load_local_split(LOCAL_CHIPPED_DATASET_ROOT, sequence_name="training",type_img="Chips", type_label="Chips_label_")
X_val, Y_val = load_local_split(LOCAL_CHIPPED_DATASET_ROOT, sequence_name="validation", type_img="Chips", type_label="Chips_label_")


print("Dataset folder: ", LOCAL_CHIPPED_DATASET_ROOT)
print("Training CHIPS: ", X_train.shape[0])
print("Validation CHIPS: ", X_val.shape[0])


# Load the path to chips to tensors
class ChipDataset(Dataset):
    def __init__(self, chip_path, label,class_selected,tensor_size = (256,256)):
        self.chip_path = list(chip_path)
        self.label = list(label)
        self.tensor_size = tensor_size
        self.class_selected = class_selected

    def __len__(self):
        return len(self.chip_path)
    

    def get_index(self, class_name):
        
        DOTA_CLASSES = [
        'baseball-diamond', 'basketball-court', 'bridge', 'ground-track-field',
        'harbor', 'helicopter', 'large-vehicle', 'plane', 'roundabout',
        'ship', 'small-vehicle', 'soccer-ball-field', 'storage-tank',
        'swimming-pool', 'tennis-court', 'background']
        for idx, name in enumerate(DOTA_CLASSES):
            if class_name == name == self.class_selected or class_name == 'background':        
                class_name=idx
                return class_name
        return 0
            

    
    def get_label(self, index):
        classes=[]
        with open(self.label[index], 'r') as f:
            for line in f:
                part = line.strip().split()
                label_class = part[8]
                class_ = self.get_index(label_class)
                classes.append(class_)
            if len(classes) > 0:
                return classes[0]  
            return 0

        return classes
    
    def __getitem__(self, index):
        # Load the link
        path = self.chip_path[index]
        # Read the image
        with rasterio.open(path) as src:
            chip = src.read()
            chip = chip[:3, :, :]
        
        c, h, w = chip.shape
        if (h, w) != self.tensor_size:
            padded = np.zeros((c, self.tensor_size[0], self.tensor_size[1]), dtype=chip.dtype)
            padded[:, :h, :w] = chip
            chip = padded

        # Normalisation
        chip = chip.astype(np.float32)/255

        # Tensorisation
        X_tensor = torch.tensor(chip, dtype=torch.float32)
        y_tensor = torch.tensor(self.get_label(index), dtype=torch.long)

        return X_tensor, y_tensor

    # Model
EPOCHS, LEARNING_RATE, BATCH_SIZE = 30, 1e-3, 16
loss_function = nn.CrossEntropyLoss()
class_selected = 'large-vehicle'


# DataLoader
train_dataset = ChipDataset(X_train,Y_train, class_selected=class_selected)
train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)



history = {'train_loss': [], 'train_acc': [], 'train_precision': [],'train_recall':[], 'train_f1':[], 'train_IoU': [], 'val_loss': [], 'val_acc': []}
config = {
    "model": {
        "architecture": "MobileNet",
        "input_size": 128,
        "hidden_size": 256,
        "num_layers": 3
    },
    "training": {
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam"
    },
    "seed": SEED,
    "class_selected":"large_vehicle"
}

# Training tools

def create_version(path_save, config):
    # Get the actual version we are building
    files = [int(f.name[1:]) for f in path_save.iterdir()]
    version = max(files, default = 0) + 1
    version_path = Path(path_save / f"v{version}")
    version_path.mkdir(parents=True, exist_ok=True)
    # Save config
    with open(version_path / "config.json", 'w'):
        json.dump(config)
    return version_path

def save_checkpoint(model, path_save, config, best_val_loss, train_loss, val_loss, val_accuracy_best, best = False):

    version_path = create_version(path_save, config)
    # load latest model
    torch.save(version_path/ "latest.pt")
    # load best model
    if best:
        torch.save(version_path/"best.pt")
    
    # Save config
    with open(version_path / "config.json", 'w') as f:
        json.dump(config,f)

    # Save logs
    log_path = os.path.join(version_path, "training_log.csv")
    log_exist = log_path.exists()
    with open(version_path, 'w') as f:
        writer = csv.writer(f)
        if not log_exist:
            writer.writerow([
                "epoch",
                "train_loss",
                "val_loss",
                "val_accuracy"
            ])

        writer.writerow([
            EPOCHS,
            train_loss,
            val_loss,
            
        ])   

def load_weights(Builder, savepoint):
    new_model = Builder(num_classes=num_classes).to(device)
    new_model.load_state_dict(torch.load(f'{savepoint}'), weights_only = True)
    new_model.eval()
    return new_model


# Training loop per epoch
def training_loop(model, optimizer, dataloader, loss_fn, class_selected=class_selected):

    loss_ = []
    TP, FP, FN, TN, total= 0,0,0,0,0
    for (X, y) in dataloader:
        X , y = X.to(device), y.to(device)
        
        # Forward pass
        output = model(X)
        loss = loss_fn(output, y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # loss
        loss_.append(loss.item())
       
        # Metrics
        pred = output.argmax(dim=1)
        target = train_dataset.get_index(class_selected)
        TP += ((pred == target) & (y == target)).sum().item()
        FP += ((pred == target) & (y != target)).sum().item()
        FN += ((pred != target) & (y == target)).sum().item()
        #TP += (output.argmax(1) == ChipDataset.get_index(class_name=class_selected) & y == class_selected).sum().item()
        #FP += (output.argmax(1) == ChipDataset.get_index(class_name=class_selected) & y != class_selected).sum().item()
        #FN += (output.argmax(1) != ChipDataset.get_index(class_name=class_selected) & y == class_selected).sum().item()
        TN += ((pred != target) & (y != target)).sum().item()
        total += y.size(0)


    # Metrics computing
    accuracy = (TP + TN) / total
    precision = TP/ (TP+FP)
    recall = TP/(TP+FN)
    IoU = TP / (TP + FP + FN)
    f1 = 2*precision*recall/(precision + recall)


    # Save the current model
    #save_checkpoint(model)

    return loss_, accuracy, precision, recall, IoU, f1

#  Full training
def full_training(dataloader, EPOCHS = EPOCHS):
    model = MobileNet(num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    for epoch in range(EPOCHS):
        # metrics extraction
        loss_, accuracy, precision, recall, IoU, f1 = training_loop(model=model,optimizer=optimizer,dataloader=dataloader,loss_fn=loss_function)
        epoch_loss = np.mean(loss_)
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(accuracy)
        history['train_precision'].append(precision)
        history['train_recall'].append(recall)
        history['train_IoU'].append(IoU)
        history['train_f1'].append(f1)
        print('Training')
        print(f'Epoch {epoch+1}-------------------- \n Loss: {epoch_loss} \n Accuracy: {accuracy:.2%} \n Precision: {precision:.2%} \n Recall: {recall:.2%} \n IoU: {IoU:.2%} \n f1: {f1:.2%}')

full_training(train_dataloader)


epochs_range = range(1, len(history['train_loss']) + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

#for phase, label in [('train', 'Training'), ('val', 'Validation')]:
axes[0].plot(epochs_range, history[f'train_loss'], label="Training loss")
axes[1].plot(epochs_range, history[f'train_acc'], label="Training accuracy")
axes[1].plot(epochs_range, history[f'train_precision'], label="Training precision")
axes[1].plot(epochs_range, history[f'train_recall'], label="Training recall")
axes[1].plot(epochs_range, history[f'train_IoU'], label="Training IoU")
axes[1].plot(epochs_range, history[f'train_f1'], label="Training f1-score")

axes[0].set(xlabel="Epochs", ylabel="Loss", title="Cross-Entropy Loss")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set(xlabel="Epochs", ylabel="Metrics", title="Training Metrics")
axes[1].set_ylim(0, 1)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()