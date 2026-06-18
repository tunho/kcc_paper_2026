import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import os, glob, random

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim, dropout_rate=0.3):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim); self.act = nn.GELU(); self.pwconv2 = nn.Linear(4 * dim, dim); self.dropout = nn.Dropout(p=dropout_rate)
    def forward(self, x):
        res = x; x = self.dwconv(x); x = x.transpose(1, 2); x = self.norm(x); x = self.pwconv1(x); x = self.act(x); x = self.pwconv2(x); x = x.transpose(1, 2)
        return res + self.dropout(x)

class ConvNeXt1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_channels, 64, kernel_size=4, stride=4), nn.BatchNorm1d(64))
        self.layers = nn.Sequential(ConvNeXtBlock1D(64), ConvNeXtBlock1D(64))
        self.pool = nn.AdaptiveAvgPool1d(10); self.fc = nn.Linear(64 * 10, num_classes)
    def forward(self, x):
        x = self.stem(x); x = self.layers(x); x = self.pool(x).reshape(x.size(0), -1)
        return self.fc(x)

def normalize_skeleton(seq):
    norm_seq = np.copy(seq)
    for t in range(seq.shape[0]):
        mid_hip = (norm_seq[t, 23, :3] + norm_seq[t, 24, :3]) / 2.0; mid_sh = (norm_seq[t, 11, :3] + norm_seq[t, 12, :3]) / 2.0
        norm_seq[t, :, :3] -= mid_hip; torso = np.linalg.norm(mid_sh - mid_hip)
        if torso > 1e-5: norm_seq[t, :, :3] /= torso
    return norm_seq

def load_data(target_frames=80):
    in_dist_data, ood_data = [], []
    for base_dir in sorted(["extracted_good", "extracted_bad", "extracted_unknown"]):
        label = 0 if "unknown" not in base_dir else 2; pose_root = os.path.join(base_dir, "pose_data")
        if label == 2:
            all_npy = glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True); seq_dirs = sorted(list(set(os.path.dirname(p) for p in all_npy)))
            for sd in seq_dirs:
                npy = sorted(glob.glob(os.path.join(sd, "*.npy")));
                if len(npy) < 10: continue
                seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                ood_data.append((resized, 2))
        else:
            subdirs = sorted([d for d in os.listdir(pose_root) if os.path.isdir(os.path.join(pose_root, d))])
            for vid in subdirs:
                v_path = os.path.join(pose_root, vid); seq_dirs = sorted([os.path.join(v_path, d) for d in os.listdir(v_path) if os.path.isdir(os.path.join(v_path, d))])
                for sd in seq_dirs:
                    npy = sorted(glob.glob(os.path.join(sd, "*.npy")));
                    if len(npy) < 10: continue
                    seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                    resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                    in_dist_data.append((resized, 0))
    return in_dist_data, ood_data

class MemoryDataset(Dataset):
    def __init__(self, data_list): self.data_list = data_list
    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx):
        seq, y = self.data_list[idx]
        return torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

def main():
    set_seed(42); id_data, ood_data = load_data(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"ID Size: {len(id_data)}, OOD Size: {len(ood_data)}")
    
    # Train ConvNeXt1D quickly for benchmark numbers
    model = ConvNeXt1D().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(MemoryDataset(id_data), batch_size=32, shuffle=True)
    
    print("Training ConvNeXt1D baseline...")
    for epoch in range(50):
        model.train()
        for X, y in loader: X, y = X.to(device), y.to(device); optimizer.zero_grad(); criterion(model(X), y).backward(); optimizer.step()

    model.eval()
    ood_loader = DataLoader(MemoryDataset(ood_data), batch_size=32)
    ents = []
    with torch.no_grad():
        for X, _ in ood_loader:
            X = X.to(device); mp = F.softmax(model(X), dim=1).cpu().numpy()
            ents.extend(-np.sum(mp * np.log(mp + 1e-10), axis=1))
    
    ents = np.array(ents)
    th = 0.01
    rej = (ents > th).sum()
    print(f"\n[SUMMARY at Threshold {th}]")
    print(f"ConvNeXt1D OOD Rejection: {rej}/{len(ood_data)} ({rej/len(ood_data)*100:.2f}%)")

if __name__ == "__main__": main()
