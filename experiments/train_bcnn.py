import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torch.nn.functional as F

# ==========================================
# 1. Dataset & Preprocessing
# ==========================================
class PoseDataset(Dataset):
    def __init__(self, data_dirs, target_frames=80):
        self.data = []
        self.labels = []
        self.target_frames = target_frames
        
        # 0: Good, 1: Bad, 2: Unknown
        label_map = {"extracted_good": 0, "extracted_bad": 1, "extracted_unknown": 2}
        
        for base_dir in data_dirs:
            label = label_map[base_dir]
            pose_root = os.path.join(base_dir, "pose_data" if "unknown" not in base_dir else "videos") 
            # Note: For unknown, wait, we need to refresh pose_data for unknown segments!
            # Let's fix path assumptions:
            pose_root = os.path.join(base_dir, "pose_data")
            
            # Find all directories that contain .npy files
            seq_dirs = set(os.path.dirname(p) for p in glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True))
            
            for seq_dir in seq_dirs:
                npy_files = sorted(glob.glob(os.path.join(seq_dir, "*.npy")))
                if len(npy_files) < 10: continue # Skip insanely short ones
                
                # Load sequence
                seq = np.array([np.load(f) for f in npy_files]) # (T, 33, 4)
                
                # Flatten landmarks -> (T, 132)
                seq = seq.reshape(seq.shape[0], -1) 
                
                # Interpolate to target_frames (resizing time dimension)
                seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2) # (1, 132, T)
                seq_resized = F.interpolate(seq_tensor, size=target_frames, mode='linear', align_corners=False)
                seq_resized = seq_resized.squeeze(0).transpose(0, 1) # (target_frames, 132)
                
                self.data.append(seq_resized.numpy())
                self.labels.append(label)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # returns (seq_len, channels) => expected by PyTorch conv1d as (channels, seq_len)
        data = torch.tensor(self.data[idx], dtype=torch.float32).transpose(0, 1) # (132, 80)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return data, label

# ==========================================
# 2. BCNN Architecture (MC-Dropout)
# ==========================================
class BCNN1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=3, dropout_rate=0.5):
        super(BCNN1D, self).__init__()
        # Convolution blocks extracting temporal features
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool1d(2)
        
        # Bayesian behavior relies on Dropout being applied always
        self.dropout = nn.Dropout(p=dropout_rate)
        
        # Fully connected layers
        # 80 frames -> pool(40) -> pool(20) -> pool(10) * 256 = 2560
        self.fc1 = nn.Linear(256 * 10, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.dropout(x)  # Active tracking of uncertainty
        
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout(x)
        
        x = self.pool(F.relu(self.conv3(x)))
        x = self.dropout(x)
        
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
    
    def predict_with_uncertainty(self, x, passes=20):
        # Ensure dropout is ACTIVE during inference
        self.train() 
        with torch.no_grad():
            outputs = torch.stack([self.forward(x) for _ in range(passes)]) # Shape: (passes, batch, classes)
            
        mean_pred = outputs.mean(dim=0)
        variance = outputs.var(dim=0)
        entropy = -torch.sum(F.softmax(mean_pred, dim=1) * F.log_softmax(mean_pred, dim=1), dim=1)
        
        return mean_pred, entropy

# ==========================================
# 3. Training Loop
# ==========================================
def train_model():
    print("Loading dataset... This might take a minute.")
    dirs = ["extracted_good", "extracted_bad", "extracted_unknown"]
    full_dataset = PoseDataset(dirs)
    
    # 80:20 Split for quick evaluation
    train_idx, test_idx = train_test_split(list(range(len(full_dataset))), test_size=0.2, random_state=42)
    train_sampler = torch.utils.data.SubsetRandomSampler(train_idx)
    test_sampler = torch.utils.data.SubsetRandomSampler(test_idx)
    
    train_loader = DataLoader(full_dataset, batch_size=32, sampler=train_sampler)
    test_loader = DataLoader(full_dataset, batch_size=32, sampler=test_sampler)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BCNN1D().to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 30
    print(f"\n🚀 Training BCNN for {epochs} Epochs on {device}...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        # Quick eval
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                # Note: model.eval() turns off dropout temporarily just to check raw accuracy
                val_out = model(X)
                _, pred = torch.max(val_out, 1)
                total += y.size(0)
                correct += (pred == y).sum().item()
                
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {100.*correct/total:.2f}%")
        
    torch.save(model.state_dict(), "bcnn_model.pth")
    print("\n✅ Training Complete. Model saved as bcnn_model.pth")

if __name__ == "__main__":
    train_model()
