import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import json
import logging
import datetime

# Setup logging
logging.basicConfig(filename='loso_training.log', level=logging.INFO, 
                    format='%(asctime)s - %(message)s')

def log_print(msg):
    print(msg)
    logging.info(msg)

# ==========================================
# 1. BCNN Architecture
# ==========================================
class BCNN1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=3, dropout_rate=0.5):
        super(BCNN1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(p=dropout_rate)
        
        self.fc1 = nn.Linear(256 * 10, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.dropout(x)
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout(x)
        x = self.pool(F.relu(self.conv3(x)))
        x = self.dropout(x)
        
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# ==========================================
# 2. Dataset & Preprocessing
# ==========================================
class MemoryDataset(Dataset):
    def __init__(self, data_list):
        self.data_list = data_list
    def __len__(self):
        return len(self.data_list)
    def __getitem__(self, idx):
        x, y, subj = self.data_list[idx]
        return torch.tensor(x, dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

def load_all_data(target_frames=80):
    log_print("Loading all pose sequences into memory...")
    all_data = []
    label_map = {"extracted_good": 0, "extracted_bad": 1, "extracted_unknown": 2}
    
    for base_dir in ["extracted_good", "extracted_bad", "extracted_unknown"]:
        label = label_map[base_dir]
        pose_root = os.path.join(base_dir, "pose_data")
        seq_dirs = set(os.path.dirname(p) for p in glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True))
        
        for seq_dir in seq_dirs:
            npy_files = sorted(glob.glob(os.path.join(seq_dir, "*.npy")))
            if len(npy_files) < 10: continue
            
            # Subject definition: original source video
            if label == 2:
                subject_id = "UNKNOWN_POOL"
            else:
                parts = seq_dir.split("/")
                subject_id = parts[-2]
            
            seq = np.array([np.load(f) for f in npy_files])
            seq = seq.reshape(seq.shape[0], -1) 
            
            seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).transpose(1, 2)
            seq_resized = F.interpolate(seq_tensor, size=target_frames, mode='linear', align_corners=False)
            seq_resized = seq_resized.squeeze(0).transpose(0, 1)
            
            all_data.append((seq_resized.numpy(), label, subject_id))
            
    return all_data

# ==========================================
# 3. Leave-One-Subject-Out Cross Validation
# ==========================================
def run_loso():
    all_data = load_all_data()
    unknown_data = [d for d in all_data if d[1] == 2]
    good_bad_data = [d for d in all_data if d[1] != 2]
    
    subjects = list(set([d[2] for d in good_bad_data]))
    log_print(f"Total Subjects (Original Videos) for LOSO: {len(subjects)}")
    log_print(f"Total Unknown Segments (Background): {len(unknown_data)}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_print(f"Training on device: {device}")
    
    fold_results = {}
    total_folds = len(subjects)
    
    start_time = datetime.datetime.now()
    
    for fold, val_subject in enumerate(subjects):
        log_print(f"\n--- Fold [{fold+1}/{total_folds}] | Leaving OUT: '{val_subject}' ---")
        
        # Split logic reflecting true rigorous LOSO
        train_gb = [d for d in good_bad_data if d[2] != val_subject]
        test_gb = [d for d in good_bad_data if d[2] == val_subject]
        
        if len(test_gb) == 0: continue
        
        un_train, un_test = train_test_split(unknown_data, test_size=0.2, random_state=fold)
        
        train_list = train_gb + un_train
        test_list = test_gb + un_test
        
        train_loader = DataLoader(MemoryDataset(train_list), batch_size=32, shuffle=True)
        test_loader = DataLoader(MemoryDataset(test_list), batch_size=32, shuffle=False)
        
        model = BCNN1D().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        epochs = 15 # Optimized for speed & stability per fold
        for epoch in range(epochs):
            model.train()
            for X, y in train_loader:
                X, y = X.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(X)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
        
        # Evaluate
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X, y in test_loader:
                X, y = X.to(device), y.to(device)
                val_out = model(X)
                _, pred = torch.max(val_out, 1)
                total += y.size(0)
                correct += (pred == y).sum().item()
                
        fold_acc = 100. * correct / total
        log_print(f" -> Testing on {len(test_gb)} Target frames + {len(un_test)} Unknowns | Fold Accuracy: {fold_acc:.2f}%")
        fold_results[val_subject] = fold_acc
        
    end_time = datetime.datetime.now()
    avg_acc = sum(fold_results.values()) / len(fold_results)
    
    log_print(f"\n====================================")
    log_print(f"🎉 FINAL LOSO ACCURACY: {avg_acc:.2f}%")
    log_print(f"⏳ Total Time Taken: {end_time - start_time}")
    log_print(f"====================================")
    
    # Save detailed JSON for tomorrow
    with open("loso_results.json", "w", encoding='utf-8') as f:
        json.dump({
            "average_accuracy": avg_acc,
            "folds": fold_results
        }, f, indent=4, ensure_ascii=False)

if __name__ == "__main__":
    run_loso()
