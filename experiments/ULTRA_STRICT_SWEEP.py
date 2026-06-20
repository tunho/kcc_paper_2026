import os, glob, numpy as np, torch, torch.nn as nn, torch.optim as optim, random, json
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; os.environ['PYTHONHASHSEED'] = str(seed)

class BCNN1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=2, dropout_rate=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2); self.dropout = nn.Dropout(p=dropout_rate) 
        self.fc1 = nn.Linear(256 * 10, 512); self.fc2 = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x))); x = self.dropout(x); x = self.pool(F.relu(self.conv2(x))); x = self.dropout(x)
        x = self.pool(F.relu(self.conv3(x))); x = self.dropout(x); x = x.reshape(x.size(0), -1); x = F.relu(self.fc1(x)); x = self.dropout(x)
        return self.fc2(x)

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
        for l, r in swap: t = np.copy(aug_seq[:, l, :]); aug_seq[:, l, :] = aug_seq[:, r, :]; aug_seq[:, r, :] = t
    return aug_seq

def load_data():
    id_data, ood_data = [], []
    label_map = {"extracted_good": 0, "extracted_bad": 1, "extracted_unknown": 2}
    for base_dir in sorted(["extracted_good", "extracted_bad", "extracted_unknown"]):
        label = label_map[base_dir]; source = base_dir.split("_")[-1]; pose_root = os.path.join(base_dir, "pose_data")
        if label == 2:
            all_npy = glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True); seq_dirs = sorted(list(set(os.path.dirname(p) for p in all_npy)))
            for sd in seq_dirs:
                npy = sorted(glob.glob(os.path.join(sd, "*.npy")))
                if len(npy) < 10: continue
                seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                resized = F.interpolate(tensor, size=80, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(80, 33, 4)
                ood_data.append((resized, 2, "UNKNOWN", "unknown"))
        else:
            subdirs = sorted([d for d in os.listdir(pose_root) if os.path.isdir(os.path.join(pose_root, d))])
            for vid in subdirs:
                v_path = os.path.join(pose_root, vid); seq_dirs = sorted([os.path.join(v_path, d) for d in os.listdir(v_path) if os.path.isdir(os.path.join(v_path, d))])
                for sd in seq_dirs:
                    npy = sorted(glob.glob(os.path.join(sd, "*.npy")))
                    if len(npy) < 10: continue
                    seq = normalize_skeleton(np.array([np.load(f) for f in npy])); tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                    resized = F.interpolate(tensor, size=80, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(80, 33, 4)
                    id_data.append((resized, label, vid, source))
    return id_data, ood_data

class MemoryDataset(Dataset):
    def __init__(self, d, t=False): self.d = d; self.t = t
    def __len__(self): return len(self.d)
    def __getitem__(self, idx):
        seq, y, _, _ = self.d[idx]
        if self.t: seq = augment_sequence(seq)
        return torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

def run_ultra_strict_sweep():
    set_seed(42); id_data, ood_data = load_data()
    id_labels = np.array([d[1] for d in id_data]); id_groups = np.array([f"{d[3]}_{d[2]}" for d in id_data])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    
    all_fold_id_ents, all_fold_id_preds, all_fold_id_labels = [], [], []
    all_fold_ood_ents, all_fold_ood_preds = [], []

    print("🔍 [SYNC & ANALYSIS] Ultra-Strict Sweep (0.01 to 0.10)...")
    for fold, (train_idx, test_idx) in enumerate(sgkf.split(id_data, id_labels, groups=id_groups)):
        set_seed(42); model = BCNN1D().to(device); opt = optim.AdamW(model.parameters(), 0.001, weight_decay=1e-4); sch = optim.lr_scheduler.CosineAnnealingLR(opt, 100)
        train_l = DataLoader(MemoryDataset([id_data[i] for i in train_idx], True), 32, True)
        for _ in range(100):
            model.train()
            for X, y in train_l: X, y = X.to(device), y.to(device); opt.zero_grad(); nn.CrossEntropyLoss()(model(X), y).backward(); opt.step()
            sch.step()
        
        set_seed(42); model.eval(); [m.train() for m in model.modules() if isinstance(m, nn.Dropout)]
        test_l = DataLoader(MemoryDataset([id_data[i] for i in test_idx]), 32); ood_l = DataLoader(MemoryDataset(ood_data), 32)
        f_ents, f_preds, f_labels = [], [], []
        with torch.no_grad():
            for X, y in test_l:
                X = X.to(device); s_logits = torch.stack([model(X) for _ in range(100)]); m_probs = F.softmax(s_logits, 2).mean(0).cpu().numpy()
                f_ents.extend(-np.sum(m_probs * np.log(m_probs+1e-10), 1) / np.log(2)); f_preds.extend(m_probs.argmax(1)); f_labels.extend(y.numpy())
            o_ents, o_preds = [], []
            for X, _ in ood_l:
                X = X.to(device); s_logits = torch.stack([model(X) for _ in range(100)]); m_probs = F.softmax(s_logits, 2).mean(0).cpu().numpy()
                o_ents.extend(-np.sum(m_probs * np.log(m_probs+1e-10), 1) / np.log(2)); o_preds.extend(m_probs.argmax(1))
        
        all_fold_id_ents.extend(f_ents); all_fold_id_preds.extend(f_preds); all_fold_id_labels.extend(f_labels)
        all_fold_ood_ents.append(o_ents); all_fold_ood_preds.append(o_preds)
        print(f"  Fold {fold+1} processed.")

    id_ents, id_preds, id_labels = np.array(all_fold_id_ents), np.array(all_fold_id_preds), np.array(all_fold_id_labels)
    ood_ents = np.mean(all_fold_ood_ents, 0); ood_preds = np.round(np.mean(all_fold_ood_preds, 0)).astype(int)
    
    thresholds = [round(x, 2) for x in np.arange(0.01, 0.11, 0.01)]
    final_results = {}

    for T in thresholds:
        id_final_pred = np.where(id_ents > T, 2, id_preds)
        ood_final_pred = np.where(ood_ents > T, 2, ood_preds)
        y_act = np.concatenate([id_labels, np.full(len(ood_ents), 2)])
        y_pred = np.concatenate([id_final_pred, ood_final_pred])
        acc_3c = 100. * accuracy_score(y_act, y_pred)
        final_results[str(T)] = {"3_class_accuracy": round(acc_3c, 2), "id_correct_detected": int((id_final_pred == id_labels).sum()), "ood_rejected": int((ood_final_pred == 2).sum()), "id_false_rejected": int((id_ents > T).sum())}
        print(f" Threshold {T:.2f} | 3-Class Acc: {acc_3c:.2f}% | False Rejected ID: {final_results[str(T)]['id_false_rejected']}")

    with open("results/bcnn_ultra_strict_sweep.json", "w") as f:
        json.dump(final_results, f, indent=4)
    print("\n✅ Ultra-Strict Sweep Results saved to bcnn_ultra_strict_sweep.json")

if __name__ == "__main__":
    run_ultra_strict_sweep()
