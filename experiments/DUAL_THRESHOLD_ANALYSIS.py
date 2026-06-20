import os, glob, numpy as np, torch, torch.nn as nn, torch.optim as optim, random, json
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False; os.environ['PYTHONHASHSEED'] = str(seed)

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
                    in_dist_data.append((resized, label, vid, source))
    return in_dist_data, ood_data

class MemoryDataset(Dataset):
    def __init__(self, data_list, is_train=False): self.data_list = data_list; self.is_train = is_train
    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx):
        seq, y, _, _ = self.data_list[idx];
        if self.is_train: seq = augment_sequence(seq)
        return torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

def get_entropy(probs):
    return -np.sum(probs * np.log(probs + 1e-10), axis=1)

def plot_cm_dual(cm, classes, title, cmap, ax):
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, cbar=False,
                xticklabels=classes, yticklabels=classes, annot_kws={"size": 14, "weight": "bold"}, ax=ax)
    ax.set_xlabel('Predicted', fontsize=11, fontweight='bold')
    ax.set_ylabel('True', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.tick_params(axis='both', labelsize=10)

def main():
    set_seed(42); id_data, ood_data = load_data(); id_labels = np.array([d[1] for d in id_data]); id_groups = np.array([f"{d[3]}_{d[2]}" for d in id_data])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    models_to_test = {"BCNN1D": BCNN1D, "ConvNeXt1D": ConvNeXt1D}
    model_predictions = {name: {"ents": [], "true_2class": []} for name in models_to_test.keys()}

    print("\n--- Running 5-Fold Training for Dual Operating Point Analysis ---")
    for name, m_class in models_to_test.items():
        print(f"\n[Training {name}]")
        for fold, (train_idx, test_idx) in enumerate(sgkf.split(id_data, id_labels, groups=id_groups)):
            set_seed(42)
            train_loader = DataLoader(MemoryDataset([id_data[i] for i in train_idx], True), 32, True)
            test_loader = DataLoader(MemoryDataset([id_data[i] for i in test_idx]), 32)
            ood_loader = DataLoader(MemoryDataset(ood_data), 32)

            model = m_class(dropout_rate=0.5 if name == "BCNN1D" else 0.3).to(device)
            optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
            criterion = nn.CrossEntropyLoss()
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)

            for epoch in range(100):
                model.train()
                for X, y in train_loader: X, y = X.to(device), y.to(device); optimizer.zero_grad(); criterion(model(X), y).backward(); optimizer.step()
                scheduler.step()

            set_seed(42); model.eval()
            if name == "BCNN1D":
                for m in model.modules():
                    if isinstance(m, nn.Dropout): m.train()
                samples = 100
            else:
                samples = 1

            with torch.no_grad():
                for X, y in test_loader:
                    X = X.to(device)
                    sampled_logits = torch.stack([model(X) for _ in range(samples)])
                    mean_probs = F.softmax(sampled_logits, dim=2).mean(0).cpu().numpy()
                    model_predictions[name]["ents"].extend(get_entropy(mean_probs))
                    model_predictions[name]["true_2class"].extend(np.zeros(len(mean_probs)))  # 0 = Squat (ID)
                if fold == 0:
                    for X, _ in ood_loader:
                        X = X.to(device)
                        sampled_logits = torch.stack([model(X) for _ in range(samples)])
                        mean_probs = F.softmax(sampled_logits, dim=2).mean(0).cpu().numpy()
                        model_predictions[name]["ents"].extend(get_entropy(mean_probs))
                        model_predictions[name]["true_2class"].extend(np.ones(len(mean_probs)))  # 1 = Unknown (OOD)
            print(f"✅ Fold {fold+1} complete.")

    print("\n--- Finding Dual Operating Points ---")
    thresholds = np.linspace(0.001, 0.693, 500)
    class_names = ['Squat (ID)', 'Unknown (OOD)']
    results_to_save = {}
    
    sns.set_theme(style="whitegrid")
    fig = plt.figure(figsize=(20, 12))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.4)
    
    colors = {"BCNN1D": "tab:blue", "ConvNeXt1D": "tab:orange"}
    ax_curve = fig.add_subplot(gs[:, 0:2])  # Full left column for curves
    
    for name in models_to_test.keys():
        ents = np.array(model_predictions[name]["ents"])
        true = np.array(model_predictions[name]["true_2class"])
        
        id_retentions, ood_rejections = [], []
        for th in thresholds:
            preds = (ents > th).astype(int)
            cm = confusion_matrix(true, preds, labels=[0, 1])
            id_ret = cm[0,0] / (cm[0].sum() + 1e-9)
            ood_rej = cm[1,1] / (cm[1].sum() + 1e-9)
            id_retentions.append(id_ret * 100)
            ood_rejections.append(ood_rej * 100)

        id_ret_arr = np.array(id_retentions)
        ood_rej_arr = np.array(ood_rejections)

        # --- Mode 1: Safety-Critical – maximize OOD rejection (target > 80%)
        safe_mask = ood_rej_arr >= 80.0
        if safe_mask.any():
            # Among thresholds that meet OOD >= 80%, pick the one with highest ID retention
            safe_idx = np.where(safe_mask)[0]
            best_safe_idx = safe_idx[np.argmax(id_ret_arr[safe_mask])]
        else:
            # Fallback: highest OOD rejection
            best_safe_idx = np.argmax(ood_rej_arr)
        safe_th = thresholds[best_safe_idx]
        safe_id = id_ret_arr[best_safe_idx]
        safe_ood = ood_rej_arr[best_safe_idx]
        
        # --- Mode 2: High-Usability – maximize ID retention (target > 95%)
        usable_mask = id_ret_arr >= 95.0
        if usable_mask.any():
            usable_idx = np.where(usable_mask)[0]
            best_usable_idx = usable_idx[np.argmax(ood_rej_arr[usable_mask])]
        else:
            best_usable_idx = np.argmax(id_ret_arr)
        usable_th = thresholds[best_usable_idx]
        usable_id = id_ret_arr[best_usable_idx]
        usable_ood = ood_rej_arr[best_usable_idx]

        results_to_save[name] = {
            "Safety_Critical": {"threshold": float(safe_th), "ID_Retention_%": float(safe_id), "OOD_Rejection_%": float(safe_ood)},
            "High_Usability": {"threshold": float(usable_th), "ID_Retention_%": float(usable_id), "OOD_Rejection_%": float(usable_ood)}
        }

        print(f"\n[{name}]")
        print(f"  Safety-Critical Mode  → Threshold={safe_th:.4f} | ID Retention={safe_id:.1f}% | OOD Rejection={safe_ood:.1f}%")
        print(f"  High-Usability Mode   → Threshold={usable_th:.4f} | ID Retention={usable_id:.1f}% | OOD Rejection={usable_ood:.1f}%")

        # Plot ID Retention vs Entropy Threshold
        ax_curve.plot(thresholds, id_ret_arr, label=f'{name} (ID Retention)', color=colors[name], linewidth=2)
        ax_curve.plot(thresholds, ood_rej_arr, label=f'{name} (OOD Rejection)', color=colors[name], linewidth=2, linestyle='--')
        ax_curve.axvline(safe_th, color=colors[name], linestyle=':', alpha=0.7)
        ax_curve.axvline(usable_th, color=colors[name], linestyle='-.', alpha=0.5)

        # Confusion matrices for Safety-Critical mode
        preds_safe = (ents > safe_th).astype(int)
        cm_safe = confusion_matrix(true, preds_safe, labels=[0, 1])
        r = 0 if name == "BCNN1D" else 1
        ax_safe = fig.add_subplot(gs[r, 2])
        plot_cm_dual(cm_safe, class_names, f'{name}\n🔒 Safety-Critical (th={safe_th:.3f})', "Blues" if name == "BCNN1D" else "Oranges", ax_safe)

        # Confusion matrices for High-Usability mode
        preds_usable = (ents > usable_th).astype(int)
        cm_usable = confusion_matrix(true, preds_usable, labels=[0, 1])
        ax_usable = fig.add_subplot(gs[r, 3])
        plot_cm_dual(cm_usable, class_names, f'{name}\n🟢 High-Usability (th={usable_th:.3f})', "Blues" if name == "BCNN1D" else "Oranges", ax_usable)

    ax_curve.set_xlabel('Entropy Threshold', fontsize=12, fontweight='bold')
    ax_curve.set_ylabel('Rate (%)', fontsize=12, fontweight='bold')
    ax_curve.set_title('Dual Operating Point Tradeoff Curves\n(solid=ID Retention, dashed=OOD Rejection)', fontsize=13, fontweight='bold', pad=12)
    ax_curve.legend(fontsize=9, frameon=True, loc='center right')
    ax_curve.set_xlim([0.001, 0.693])
    ax_curve.set_ylim([0, 105])

    with open("results/dual_operating_point_results.json", "w") as f:
        json.dump(results_to_save, f, indent=4)
    
    plt.suptitle('Dual Safety Operating Point Analysis: BCNN vs ConvNeXt',
                 fontsize=15, fontweight='bold', y=1.01)
    plt.savefig('dual_operating_points.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✅ Saved: dual_operating_points.png & dual_operating_point_results.json")

if __name__ == "__main__": main()
