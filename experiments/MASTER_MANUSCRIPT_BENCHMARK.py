import os, glob, numpy as np, torch, torch.nn as nn, torch.optim as optim, random, json
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
import math

# 0. Deterministic Seed Setup
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# 1. Models
class BCNN1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.5): # Dropbox 0.5 for BCNN
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(p=dropout_rate) 
        self.fc1 = nn.Linear(256 * 10, 512)
        self.fc2 = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))); x = self.dropout(x)
        x = self.pool(F.relu(self.conv2(x))); x = self.dropout(x)
        x = self.pool(F.relu(self.conv3(x))); x = self.dropout(x)
        x = x.reshape(x.size(0), -1); x = F.relu(self.fc1(x)); x = self.dropout(x)
        return self.fc2(x)

class BasicBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.Conv1d(in_channels, out_channels, 1, stride, bias=False), nn.BatchNorm1d(out_channels))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x))); out = self.bn2(self.conv2(out))
        out += self.shortcut(x); out = F.relu(out)
        return out

class ResNet1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.in_conv = nn.Sequential(nn.Conv1d(in_channels, 64, 7, 2, 3, bias=False), nn.BatchNorm1d(64), nn.ReLU())
        self.layer1 = BasicBlock1D(64, 64, 1); self.layer2 = BasicBlock1D(64, 128, 2); self.layer3 = BasicBlock1D(128, 256, 2)
        self.pool = nn.AdaptiveAvgPool1d(10)
        self.fc1 = nn.Linear(256 * 10, 512); self.fc2 = nn.Linear(512, num_classes); self.dropout = nn.Dropout(p=dropout_rate)
    def forward(self, x):
        x = self.in_conv(x); x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        x = self.pool(x).reshape(x.size(0), -1); x = F.relu(self.fc1(x)); x = self.dropout(x)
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

class Transformer1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.input_fc = nn.Linear(in_channels, 64)
        self.pos_emb = nn.Parameter(torch.zeros(1, 80, 64))
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=dropout_rate, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(64 * 80, num_classes)
    def forward(self, x):
        x = x.transpose(1, 2); x = self.input_fc(x) + self.pos_emb; x = self.transformer(x)
        x = x.reshape(x.size(0), -1); return self.fc(x)

class Mamba1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.in_conv = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.rnn = nn.GRU(64, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = F.relu(self.in_conv(x)); x = x.transpose(1, 2)
        x, _ = self.rnn(x); x = x[:, -1, :]; return self.fc(x)

# 2. Data Loading
def normalize_skeleton(seq):
    norm_seq = np.copy(seq)
    for t in range(seq.shape[0]):
        mid_hip = (norm_seq[t, 23, :3] + norm_seq[t, 24, :3]) / 2.0; mid_sh = (norm_seq[t, 11, :3] + norm_seq[t, 12, :3]) / 2.0
        norm_seq[t, :, :3] -= mid_hip; torso = np.linalg.norm(mid_sh - mid_hip)
        if torso > 1e-5: norm_seq[t, :, :3] /= torso
    return norm_seq

def augment_sequence(seq):
    aug_seq = np.copy(seq); noise = np.random.normal(0, 0.02, size=(aug_seq.shape[0], 33, 3)); aug_seq[:, :, :3] += noise
    if np.random.rand() > 0.5:
        aug_seq[:, :, 0] *= -1; swap = [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
        for l, r in swap: temp = np.copy(aug_seq[:, l, :]); aug_seq[:, l, :] = aug_seq[:, r, :]; aug_seq[:, r, :] = temp
    return aug_seq

def load_data(target_frames=80):
    in_dist_data, ood_data = [], []
    label_map = {"extracted_good": 0, "extracted_bad": 1, "extracted_unknown": 2}
    for base_dir in sorted(["extracted_good", "extracted_bad", "extracted_unknown"]):
        label = label_map[base_dir]; source = base_dir.split("_")[-1]; pose_root = os.path.join(base_dir, "pose_data")
        if label == 2:
            all_npy = glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True); seq_dirs = sorted(list(set(os.path.dirname(p) for p in all_npy)))
            for sd in seq_dirs:
                npy = sorted(glob.glob(os.path.join(sd, "*.npy")))
                if len(npy) < 10: continue
                seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                ood_data.append((resized, 2, "UNKNOWN", "unknown"))
        else:
            subdirs = sorted([d for d in os.listdir(pose_root) if os.path.isdir(os.path.join(pose_root, d))])
            for vid in subdirs:
                v_path = os.path.join(pose_root, vid); seq_dirs = sorted([os.path.join(v_path, d) for d in os.listdir(v_path) if os.path.isdir(os.path.join(v_path, d))])
                for sd in seq_dirs:
                    npy = sorted(glob.glob(os.path.join(sd, "*.npy")))
                    if len(npy) < 10: continue
                    seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                    resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                    in_dist_data.append((resized, label, vid, source))
    return in_dist_data, ood_data

class MemoryDataset(Dataset):
    def __init__(self, data_list, is_train=False): self.data_list = data_list; self.is_train = is_train
    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx):
        seq, y, vid, src = self.data_list[idx]; 
        if self.is_train: seq = augment_sequence(seq)
        return torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

def get_ood_scores(logits, probs):
    entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
    energy = -torch.logsumexp(torch.tensor(logits), dim=1).numpy()
    return entropy, energy

def roc_auc_score_np(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.int64); y_score = np.asarray(y_score).astype(np.float64); pos = (y_true == 1); neg = (y_true == 0); n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0: return 0.5
    ord = np.argsort(-y_score, kind="mergesort"); y = y_true[ord]; tps, fps = np.cumsum(y == 1), np.cumsum(y == 0)
    tpr, fpr = np.concatenate([[0.0], tps/n_pos]), np.concatenate([[0.0], fps/n_neg])
    return float(np.trapezoid(tpr, fpr))

def main():
    set_seed(42); id_data, ood_data = load_data(); id_labels = np.array([d[1] for d in id_data]); id_groups = np.array([f"{d[3]}_{d[2]}" for d in id_data])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    models_to_test = {"BCNN1D": BCNN1D, "ResNet1D": ResNet1D, "ConvNeXt1D": ConvNeXt1D, "Transformer1D": Transformer1D, "Mamba1D": Mamba1D}
    final_metrics = {name: {"Acc": [], "AUROC_Ent": [], "AUROC_Energy": []} for name in models_to_test.keys()}

    print("\n=======================================================")
    print("  🏆 REPRODUCING PNG: BAYESIAN VS DETERMINISTIC 🏆  ")
    print("=======================================================")

    for name, m_class in models_to_test.items():
        print(f"\n--- Benchmarking: {name} ---")
        param_model = m_class(dropout_rate=0.3); total_params = sum(p.numel() for p in param_model.parameters()); print(f" >> Total Parameters: {total_params:,}")
        
        for fold, (train_idx, test_idx) in enumerate(sgkf.split(id_data, id_labels, groups=id_groups)):
            set_seed(42) 
            train_loader = DataLoader(MemoryDataset([id_data[i] for i in train_idx], True), 32, True)
            test_loader = DataLoader(MemoryDataset([id_data[i] for i in test_idx]), 32)
            ood_loader = DataLoader(MemoryDataset(ood_data), 32)
            
            # Use original 100 epoch schedule for 100% fair baseline, model handles its own architecture default dropout
            # Note: BCNN1D uses dropout 0.5 internally. Others use 0.3.
            model = m_class().to(device)
            optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4) 
            criterion = nn.CrossEntropyLoss()
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
            
            for epoch in range(100):
                model.train()
                for X, y in train_loader: X, y = X.to(device), y.to(device); optimizer.zero_grad(); criterion(model(X), y).backward(); optimizer.step()
                scheduler.step()
            
            set_seed(42)  # RNG Sync Space
            model.eval()
            if name == "BCNN1D":
                for m in model.modules(): 
                    if isinstance(m, nn.Dropout): m.train()
                samples = 100
                eval_tag = "Bayesian"
            else:
                samples = 1
                eval_tag = "Deterministic"

            id_ents, id_energy, ood_ents, ood_energy, correct, total = [], [], [], [], 0, 0
            with torch.no_grad():
                for X, y in test_loader:
                    X, y = X.to(device), y.to(device)
                    sampled_logits = torch.stack([model(X) for _ in range(samples)]); mean_logits = sampled_logits.mean(0)
                    sampled_probs = F.softmax(sampled_logits, dim=2); mean_probs = sampled_probs.mean(0).cpu().numpy()
                    correct += (mean_probs.argmax(1) == y.cpu().numpy()).sum(); total += y.size(0)
                    ents, energy = get_ood_scores(mean_logits.cpu().numpy(), mean_probs)
                    id_ents.extend(ents); id_energy.extend(energy)
                for X, _ in ood_loader:
                    X = X.to(device)
                    sampled_logits = torch.stack([model(X) for _ in range(samples)]); mean_logits = sampled_logits.mean(0)
                    sampled_probs = F.softmax(sampled_logits, dim=2); mean_probs = sampled_probs.mean(0).cpu().numpy()
                    ents, energy = get_ood_scores(mean_logits.cpu().numpy(), mean_probs)
                    ood_ents.extend(ents); ood_energy.extend(energy)
            
            acc = 100. * correct / total; y_true = np.concatenate([np.zeros(len(id_ents)), np.ones(len(ood_ents))])
            auroc_ent = roc_auc_score_np(y_true, np.concatenate([id_ents, ood_ents])); auroc_energy = roc_auc_score_np(y_true, np.concatenate([id_energy, ood_energy]))
            print(f" Fold {fold+1} ({eval_tag}) | Acc: {acc:.2f}% | AUROC(Ent): {auroc_ent:.4f}")
            final_metrics[name]["Acc"].append(acc); final_metrics[name]["AUROC_Ent"].append(auroc_ent); final_metrics[name]["AUROC_Energy"].append(auroc_energy)
        
        avg_acc = float(np.mean(final_metrics[name]["Acc"]))
        avg_ent = float(np.mean(final_metrics[name]["AUROC_Ent"]))
        print(f" >> {name} Final -> Acc: {avg_acc:.2f}%, AUC: {avg_ent:.4f}")
    
    results_to_save = {}
    for name in final_metrics: results_to_save[name] = {"Accuracy": float(np.mean(final_metrics[name]["Acc"])), "AUROC_Entropy": float(np.mean(final_metrics[name]["AUROC_Ent"])), "AUROC_Energy": float(np.mean(final_metrics[name]["AUROC_Energy"]))}
    with open("results/results_final_png_sync.json", "w") as f: json.dump(results_to_save, f, indent=4)
    print("\n✅ Perfect PNG Sync Complete. Results saved to results_final_png_sync.json")

if __name__ == "__main__": main()
