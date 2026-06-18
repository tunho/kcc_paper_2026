import torch, torch.nn as nn, numpy as np, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import os, glob, random, json
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

class BCNN1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.5):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2); self.dropout = nn.Dropout(p=dropout_rate) 
        self.fc1 = nn.Linear(256 * 10, 512); self.fc2 = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))); x = self.dropout(x)
        x = self.pool(F.relu(self.conv2(x))); x = self.dropout(x)
        x = self.pool(F.relu(self.conv3(x))); x = self.dropout(x)
        x = x.reshape(x.size(0), -1); x = F.relu(self.fc1(x)); x = self.dropout(x)
        return self.fc2(x)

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
        label = 0 if "unknown" not in base_dir else 2; source = base_dir.split("_")[-1]
        pose_root = os.path.join(base_dir, "pose_data")
        if label == 2:
            all_npy = glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True); seq_dirs = sorted(list(set(os.path.dirname(p) for p in all_npy)))
            for sd in seq_dirs:
                npy = sorted(glob.glob(os.path.join(sd, "*.npy")));
                if len(npy) < 10: continue
                seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                ood_data.append((resized, 2, "UNKNOWN", "unknown"))
        else:
            subdirs = sorted([d for d in os.listdir(pose_root) if os.path.isdir(os.path.join(pose_root, d))])
            for vid in subdirs:
                v_path = os.path.join(pose_root, vid); seq_dirs = sorted([os.path.join(v_path, d) for d in os.listdir(v_path) if os.path.isdir(os.path.join(v_path, d))])
                for sd in seq_dirs:
                    npy = sorted(glob.glob(os.path.join(sd, "*.npy")));
                    if len(npy) < 10: continue
                    seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                    resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                    in_dist_data.append((resized, 0, vid, source))
    return in_dist_data, ood_data

class MemoryDataset(Dataset):
    def __init__(self, data_list): self.data_list = data_list
    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx):
        seq, y, _, _ = self.data_list[idx]
        return torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

def get_entropy(probs): return -np.sum(probs * np.log(probs + 1e-10), axis=1)

def main():
    set_seed(42); id_data, ood_data = load_data(); id_labels = np.array([d[1] for d in id_data]); id_groups = np.array([f"{d[3]}_{d[2]}" for d in id_data])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    models = {"BCNN1D": BCNN1D, "ConvNeXt1D": ConvNeXt1D}
    preds = {name: {"ents": [], "true": []} for name in models.keys()}

    print("\n--- Generating Fair Comparative Dataset (5-Fold) ---")
    for name, m_class in models.items():
        for fold, (train_idx, test_idx) in enumerate(sgkf.split(id_data, id_labels, groups=id_groups)):
            set_seed(42)
            model = m_class(dropout_rate=0.5 if name == "BCNN1D" else 0.3).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
            loader = DataLoader(MemoryDataset([id_data[i] for i in train_idx]), batch_size=32, shuffle=True)
            for epoch in range(50): # 50 epoch is enough for accurate stability estimation
                model.train()
                for X, y in loader: X, y = X.to(device), y.to(device); optimizer.zero_grad(); nn.CrossEntropyLoss()(model(X), y).backward(); optimizer.step()
            
            set_seed(42); model.eval()
            if name == "BCNN1D":
                for m in model.modules():
                    if isinstance(m, nn.Dropout): m.train()
            
            samples = 100 if name == "BCNN1D" else 1
            test_loader = DataLoader(MemoryDataset([id_data[i] for i in test_idx]), 32)
            ood_loader = DataLoader(MemoryDataset(ood_data), 32)
            
            with torch.no_grad():
                for X, _ in test_loader:
                    X = X.to(device)
                    sp = torch.stack([model(X) for _ in range(samples)])
                    mp = F.softmax(sp, dim=2).mean(0).cpu().numpy()
                    preds[name]["ents"].extend(get_entropy(mp))
                    preds[name]["true"].extend(np.zeros(len(mp))) # 0 = ID
                if fold == 0:
                    for X, _ in ood_loader:
                        X = X.to(device)
                        sp = torch.stack([model(X) for _ in range(samples)])
                        mp = F.softmax(sp, dim=2).mean(0).cpu().numpy()
                        preds[name]["ents"].extend(get_entropy(mp))
                        preds[name]["true"].extend(np.ones(len(mp))) # 1 = OOD

    print("\n--- Identifying Fair Safety Points ---")
    thresholds = np.linspace(0.0001, 0.693, 20000)
    target_retentions = [80.0, 90.0, 95.0]
    
    for tr in target_retentions:
        print(f"\n[TARGET: {tr}% ID Retention]")
        for name in models.keys():
            ents = np.array(preds[name]["ents"])
            true = np.array(preds[name]["true"])
            
            best_diff = float('inf')
            best_th = 0
            best_id_ret = 0
            best_ood_rej = 0
            
            for th in thresholds:
                p = (ents > th).astype(int)
                cm = confusion_matrix(true, p, labels=[0, 1])
                id_ret = cm[0,0] / (cm[0].sum() + 1e-9) * 100
                ood_rej = cm[1,1] / (cm[1].sum() + 1e-9) * 100
                
                if abs(id_ret - tr) < best_diff:
                    best_diff = abs(id_ret - tr)
                    best_th = th
                    best_id_ret = id_ret
                    best_ood_rej = ood_rej
                    
            print(f"  {name} -> Optimal Threshold: {best_th:.5f} | Actual ID Ret: {best_id_ret:.2f}% | OOD Rej: {best_ood_rej:.2f}%")

if __name__ == "__main__": main()
