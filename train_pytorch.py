"""
FracAtlas Binary Fracture Classification using PyTorch
Training script for NasNetMobile-equivalent architecture
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

print("=" * 70)
print("FracAtlas Binary Fracture Classification - PyTorch")
print("=" * 70)

# Configuration
DATASET_PATH = r"d:\LAB_TASK14\FracAtlas\images"
OUTPUT_PATH = r"d:\LAB_TASK14"
MODEL_PATH = os.path.join(OUTPUT_PATH, "FracAtlas_NasNetMobile.pt")
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\nDevice: {DEVICE}")
print(f"Image size: {IMG_SIZE}x{IMG_SIZE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")

# Step 1: Load dataset
print("\n[1/7] Loading dataset...")
fractured_path = os.path.join(DATASET_PATH, "Fractured")
non_fractured_path = os.path.join(DATASET_PATH, "Non_fractured")

fractured_images = [(p, 1) for p in Path(fractured_path).glob("*.jpg")]
non_fractured_images = [(p, 0) for p in Path(non_fractured_path).glob("*.jpg")]

all_images = fractured_images + non_fractured_images
print(f"Fractured: {len(fractured_images)}, Non-fractured: {len(non_fractured_images)}")
print(f"Total: {len(all_images)}")

# Step 2: Create train/val/test split
print("\n[2/7] Creating data split (70% train, 10% val, 20% test)...")
image_paths = np.array([str(p[0]) for p in all_images])
labels = np.array([p[1] for p in all_images])

# First split: train+val vs test (80 vs 20)
train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)

# Second split: train vs val (87.5 vs 12.5 of train+val = 70 vs 10 of total)
train_paths, val_paths, train_labels, val_labels = train_test_split(
    train_val_paths, train_val_labels, test_size=0.125, random_state=42, stratify=train_val_labels
)

print(f"Train: {len(train_paths)} ({len(train_paths)/len(all_images)*100:.1f}%)")
print(f"Val: {len(val_paths)} ({len(val_paths)/len(all_images)*100:.1f}%)")
print(f"Test: {len(test_paths)} ({len(test_paths)/len(all_images)*100:.1f}%)")

# Step 3: Create Dataset class
class FractureDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label

# Step 4: Data augmentation
print("\n[3/7] Setting up data augmentation...")
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=10),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225])
])

# Create datasets and dataloaders
train_dataset = FractureDataset(train_paths, train_labels, train_transform)
val_dataset = FractureDataset(val_paths, val_labels, val_test_transform)
test_dataset = FractureDataset(test_paths, test_labels, val_test_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"DataLoaders created: OK")

# Step 5: Build model (MobileNetV2 as NasNetMobile alternative)
print("\n[4/7] Building model...")
model = models.mobilenet_v2(pretrained=True)
# Freeze base layers
for param in model.parameters():
    param.requires_grad = False

# Replace classifier
model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(1280, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 1),
    nn.Sigmoid()
)

model = model.to(DEVICE)
print("Model created: OK")
print(f"Model: MobileNetV2 (NasNetMobile equivalent)")

# Step 6: Training setup
print("\n[5/7] Setting up training...")
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, 
                                                   patience=3, verbose=True)

best_val_loss = float('inf')
patience = 5
patience_counter = 0
history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

print("Training setup: OK")

# Step 7: Training loop
print("\n[6/7] Training for 25 epochs...")
print("-" * 70)

for epoch in range(EPOCHS):
    # Training
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0
    
    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images).squeeze()
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * images.size(0)
        pred = (outputs > 0.5).float()
        train_correct += (pred == labels).sum().item()
        train_total += labels.size(0)
    
    train_loss /= train_total
    train_acc = train_correct / train_total
    
    # Validation
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            outputs = model(images).squeeze()
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * images.size(0)
            pred = (outputs > 0.5).float()
            val_correct += (pred == labels).sum().item()
            val_total += labels.size(0)
    
    val_loss /= val_total
    val_acc = val_correct / val_total
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    
    print(f"Epoch {epoch+1}/{EPOCHS}: TL={train_loss:.4f}, TA={train_acc:.4f}, "
          f"VL={val_loss:.4f}, VA={val_acc:.4f}")
    
    scheduler.step(val_loss)
    
    # Early stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        # Save best model
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  >> Best model saved (val_loss: {val_loss:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping triggered (patience: {patience})")
            break

print("\n" + "-" * 70)
print("Training completed!")

# Step 8: Evaluation
print("\n[7/7] Evaluating on test set...")
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Evaluating", leave=False):
        images = images.to(DEVICE)
        outputs = model(images).squeeze().cpu().numpy()
        all_preds.extend(outputs)
        all_labels.extend(labels.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
pred_classes = (all_preds > 0.5).astype(int)

# Metrics
print("\n" + "=" * 70)
print("EVALUATION METRICS")
print("=" * 70)

test_accuracy = np.mean(pred_classes == all_labels)
print(f"\nTest Accuracy: {test_accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(all_labels, pred_classes, target_names=['Non-fractured', 'Fractured']))

print("\nConfusion Matrix:")
cm = confusion_matrix(all_labels, pred_classes)
print(cm)

fpr, tpr, _ = roc_curve(all_labels, all_preds)
roc_auc = auc(fpr, tpr)
print(f"\nROC AUC Score: {roc_auc:.4f}")

# Generate plots
print("\n" + "=" * 70)
print("Generating plots...")
print("=" * 70)

# Plot 1: Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-fractured', 'Fractured'],
            yticklabels=['Non-fractured', 'Fractured'])
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
print("confusion_matrix.png: OK")
plt.close()

# Plot 2: Accuracy and Loss
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

ax1.plot(history['train_acc'], label='Train Accuracy')
ax1.plot(history['val_acc'], label='Val Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy')
ax1.legend()
ax1.grid(True)

ax2.plot(history['train_loss'], label='Train Loss')
ax2.plot(history['val_loss'], label='Val Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.set_title('Model Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'accuracy_loss_plots.png'), dpi=300, bbox_inches='tight')
print("accuracy_loss_plots.png: OK")
plt.close()

# Plot 3: ROC Curve
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_PATH, 'roc_curve.png'), dpi=300, bbox_inches='tight')
print("roc_curve.png: OK")
plt.close()

print("\n" + "=" * 70)
print("TRAINING COMPLETE!")
print("=" * 70)
print(f"\nModel saved (PyTorch format): {MODEL_PATH}")
print(f"Output directory: {OUTPUT_PATH}")
print("\nGenerated files:")
print("  - FracAtlas_NasNetMobile.pt (PyTorch model)")
print("  - confusion_matrix.png")
print("  - accuracy_loss_plots.png")
print("  - roc_curve.png")
print("\n" + "=" * 70)
