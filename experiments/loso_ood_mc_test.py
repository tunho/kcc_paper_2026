import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
import json
import logging
import math
import random

# ==========================================
# 0. Deterministic Seed Setup
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def get_ood_scores(logits, probs):
    # Predictive Entropy: H(p) = -sum(p * log(p))
    entropy = -np.sum(probs * np.log(probs + 1e-10), axis=1)
    # Energy Score: E(x) = -log sum exp(logits_i)
    # Unified definition: Energy is calculated based on the mean logits.
    energy = -torch.logsumexp(torch.tensor(logits), dim=1).numpy()
    return entropy, energy

def roc_auc_score_np(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.int64); y_score = np.asarray(y_score).astype(np.float64); pos = (y_true == 1); neg = (y_true == 0); n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0: return 0.5
    order = np.argsort(-y_score, kind="mergesort"); y = y_true[order]
    tps = np.cumsum(y == 1); fps = np.cumsum(y == 0); tpr = np.concatenate([[0.0], tps/pos.sum()]); fpr = np.concatenate([[0.0], fps/neg.sum()])
    return float(np.trapezoid(tpr, fpr))

# ==========================================
# 1. BCNN Architecture
# ==========================================
class BCNN1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.3):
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

def enable_mc_dropout_only(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout): m.train()

# ==========================================
# 2. Data Loading (Synchronized)
# ==========================================
def normalize_skeleton(seq):
    norm_seq = np.copy(seq)
    for t in range(seq.shape[0]):
        mid_hip = (norm_seq[t, 23, :3] + norm_seq[t, 24, :3]) / 2.0; mid_shoulder = (norm_seq[t, 11, :3] + norm_seq[t, 12, :3]) / 2.0
        norm_seq[t, :, :3] -= mid_hip; torso = np.linalg.norm(mid_shoulder - mid_hip)
        if torso > 1e-5: norm_seq[t, :, :3] /= torso
    return norm_seq

def augment_sequence(seq):
    aug_seq = np.copy(seq); noise = np.random.normal(0, 0.02, size=(aug_seq.shape[0], 33, 3)); aug_seq[:, :, :3] += noise
    if np.random.rand() > 0.5:
        aug_seq[:, :, 0] *= -1; swap = [(11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
        for left, right in swap: temp = np.copy(aug_seq[:, left, :]); aug_seq[:, left, :] = aug_seq[:, right, :]; aug_seq[:, right, :] = temp
    return aug_seq

class MemoryDataset(Dataset):
    def __init__(self, data_list, is_train=False): self.data_list = data_list; self.is_train = is_train
    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx):
        seq, y, vid, src = self.data_list[idx]
        if self.is_train: seq = augment_sequence(seq)
        return torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

def load_data(target_frames=80):
    in_dist_data, ood_data = [], []
    label_map = {"extracted_good": 0, "extracted_bad": 1}
    for base_dir in sorted(["extracted_good", "extracted_bad"]):
        label = label_map[base_dir]; source = base_dir.split("_")[-1]; pose_root = os.path.join(base_dir, "pose_data")
        subdirs = sorted([d for d in os.listdir(pose_root) if os.path.isdir(os.path.join(pose_root, d))])
        for vid in subdirs:
            v_path = os.path.join(pose_root, vid); seq_dirs = sorted([os.path.join(v_path, d) for d in os.listdir(v_path) if os.path.isdir(os.path.join(v_path, d))])
            for sd in seq_dirs:
                npy = sorted(glob.glob(os.path.join(sd, "*.npy")))
                if len(npy) < 10: continue
                seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                in_dist_data.append((resized, label, vid, source))
    pose_root = "extracted_unknown/pose_data"; all_npy = glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True); seq_dirs = sorted(list(set(os.path.dirname(p) for p in all_npy)))
    for sd in seq_dirs:
        npy = sorted(glob.glob(os.path.join(sd, "*.npy")))
        if len(npy) < 10: continue
        seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
        resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
        ood_data.append((resized, 2, "UNKNOWN", "unknown"))
    return in_dist_data, ood_data

# ==========================================
# 3. MC-Stability Convergence Test
# ==========================================
def main():
    set_seed(42); id_data, ood_data = load_data(); id_labels = np.array([d[1] for d in id_data]); id_groups = np.array([f"{d[3]}_{d[2]}" for d in id_data])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); mc_counts = [1, 15, 30, 50, 100]
    fold_results = {mc: {"Acc": [], "AUROC_Ent": [], "AUROC_Energy": []} for mc in mc_counts}
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("\n--- BCNN MC-dropout Sensitivity Analysis (RNG Synchronized) ---")
    dummy_model = BCNN1D(dropout_rate=0.3); total_params = sum(p.numel() for p in dummy_model.parameters()); print(f" >> BCNN Total Parameters: {total_params:,}")

    for fold, (train_idx, test_idx) in enumerate(sgkf.split(id_data, id_labels, groups=id_groups)):
        set_seed(42); print(f"\n🚀 Fold {fold+1}/5")
        train_l = DataLoader(MemoryDataset([id_data[i] for i in train_idx], True), 32, True)
        test_l = DataLoader(MemoryDataset([id_data[i] for i in test_idx]), 32)
        ood_l = DataLoader(MemoryDataset(ood_data), 32)
        
        set_seed(42); model = BCNN1D(dropout_rate=0.3).to(device); opt = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4); crit = nn.CrossEntropyLoss(); sch = optim.lr_scheduler.CosineAnnealingLR(opt, 100)
        for _ in range(100):
            model.train()
            for X, y in train_l: X, y = X.to(device), y.to(device); opt.zero_grad(); crit(model(X),y).backward(); opt.step()
            sch.step()
        
        enable_mc_dropout_only(model)
        for mc in mc_counts:
            # --- RNG Synchronization Point for Inference ---
            set_seed(42) # Re-fix seed before each MC count evaluation to match benchmark's single MC=100 run
            
            id_ents, id_energy, ood_ents, ood_energy, correct, total = [], [], [], [], 0, 0
            with torch.no_grad():
                for X, y in test_l:
                    X, y = X.to(device), y.to(device)
                    sampled_logits = torch.stack([model(X) for _ in range(mc)]); mean_logits = sampled_logits.mean(0)
                    sampled_probs = F.softmax(sampled_logits, dim=2); mean_probs = sampled_probs.mean(0).cpu().numpy()
                    correct += (mean_probs.argmax(1) == y.cpu().numpy()).sum(); total += y.size(0); ents, energy = get_ood_scores(mean_logits.cpu().numpy(), mean_probs); id_ents.extend(ents); id_energy.extend(energy)
                    
                for X, _ in ood_l:
                    X = X.to(device)
                    sampled_logits = torch.stack([model(X) for _ in range(mc)]); mean_logits = sampled_logits.mean(0)
                    sampled_probs = F.softmax(sampled_logits, dim=2); mean_probs = sampled_probs.mean(0).cpu().numpy()
                    ents, energy = get_ood_scores(mean_logits.cpu().numpy(), mean_probs); ood_ents.extend(ents); ood_energy.extend(energy)
            
            y_true = np.concatenate([np.zeros(len(id_ents)), np.ones(len(ood_ents))]); auc_ent = roc_auc_score_np(y_true, np.concatenate([id_ents, ood_ents])); auc_energy = roc_auc_score_np(y_true, np.concatenate([id_energy, ood_energy])); acc = 100.*correct/total; fold_results[mc]["Acc"].append(acc); fold_results[mc]["AUROC_Ent"].append(auc_ent); fold_results[mc]["AUROC_Energy"].append(auc_energy)
            print(f"  MC {mc:3} | Acc: {acc:.2f}% | AUROC(Ent): {auc_ent:.4f} | AUROC(Eng): {auc_energy:.4f}")

    print("\n" + "="*60 + "\n  🏆 FINAL BCNN MC-SENSITIVITY REPORT (SYNC) 🏆  \n" + "="*60)
    final_report = {}
    for mc in mc_counts:
        final_report[str(mc)] = {"Accuracy": float(np.mean(fold_results[mc]["Acc"])), "AUROC_Entropy": float(np.mean(fold_results[mc]["AUROC_Ent"])), "AUROC_Energy": float(np.mean(fold_results[mc]["AUROC_Energy"]))}
        print(f"MC {mc:3} | Avg Acc: {final_report[str(mc)]['Accuracy']:.2f}% | AUROC(Ent): {final_report[str(mc)]['AUROC_Entropy']:.4f} | AUROC(Eng): {final_report[str(mc)]['AUROC_Energy']:.4f}")
    with open("results/loso_ood_mc_report_final_sync.json", "w") as f: json.dump(final_report, f, indent=4)

if __name__ == "__main__":
    main()
