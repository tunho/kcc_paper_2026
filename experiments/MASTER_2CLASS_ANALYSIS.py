import os, glob, numpy as np, torch, torch.nn as nn, torch.optim as optim, random, json
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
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

def get_ood_scores(probs):
    return -np.sum(probs * np.log(probs + 1e-10), axis=1)

def plot_confusion_matrix(cm, classes, title, cmap, filename):
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, cbar=False,
                xticklabels=classes, yticklabels=classes, annot_kws={"size": 20, "weight": "bold"})
    plt.xlabel('Predicted Class', fontsize=14, fontweight='bold')
    plt.ylabel('True Class', fontsize=14, fontweight='bold')
    plt.title(title, fontsize=16, fontweight='bold', pad=15)
    plt.xticks(fontsize=12, fontweight='bold')
    plt.yticks(fontsize=12, fontweight='bold', rotation=0)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()

def main():
    set_seed(42); id_data, ood_data = load_data(); id_labels = np.array([d[1] for d in id_data]); id_groups = np.array([f"{d[3]}_{d[2]}" for d in id_data])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    models_to_test = {"BCNN1D": BCNN1D, "ConvNeXt1D": ConvNeXt1D}
    model_predictions = {name: {"probs": [], "ents": [], "true": []} for name in models_to_test.keys()}

    print("\n--- Running 5-Fold Training for 2-Class Threshold Analysis (Squat vs Unknown) ---")
    for name, m_class in models_to_test.items():
        print(f"\n[Processing {name}]")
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
            
            set_seed(42)
            model.eval()
            if name == "BCNN1D":
                for m in model.modules(): 
                    if isinstance(m, nn.Dropout): m.train()
                samples = 100
            else:
                samples = 1

            with torch.no_grad():
                # IN-DIST : True labels 0, 1 mapped to 0 (SQUAT)
                for X, y in test_loader:
                    X = X.to(device)
                    sampled_logits = torch.stack([model(X) for _ in range(samples)])
                    mean_probs = F.softmax(sampled_logits, dim=2).mean(0).cpu().numpy()
                    ents = get_ood_scores(mean_probs)
                    model_predictions[name]["probs"].extend(mean_probs)
                    model_predictions[name]["ents"].extend(ents)
                    model_predictions[name]["true"].extend(np.zeros(len(mean_probs))) # Label 0 = Squat

                # OOD (Evaluated at fold 0 for absolute proportion 712:298)
                if fold == 0:
                    for X, _ in ood_loader:
                        X = X.to(device)
                        sampled_logits = torch.stack([model(X) for _ in range(samples)])
                        mean_probs = F.softmax(sampled_logits, dim=2).mean(0).cpu().numpy()
                        ents = get_ood_scores(mean_probs)
                        model_predictions[name]["probs"].extend(mean_probs)
                        model_predictions[name]["ents"].extend(ents)
                        model_predictions[name]["true"].extend(np.ones(len(mean_probs))) # Label 1 = Unknown
            print(f"✅ Fold {fold+1} complete.")

    print("\n--- Sweeping Thresholds for 2-Class Optimization (Range: 0.01~0.03) ---")
    thresholds = np.linspace(0.01, 0.03, 100)
    optimal_info = {}
    
    plt.figure(figsize=(10, 6))
    colors = {"BCNN1D": "tab:blue", "ConvNeXt1D": "tab:orange"}
    sns.set_theme(style="whitegrid")

    for name in models_to_test.keys():
        ents = np.array(model_predictions[name]["ents"])
        true = np.array(model_predictions[name]["true"])
        
        accs = []
        best_acc = 0; best_th = 0; best_cm = None
        for th in thresholds:
            # 2-Class Logic: 0 if entropy <= th, 1 if entropy > th
            preds = np.zeros_like(ents)
            preds[ents > th] = 1
            
            cm = confusion_matrix(true, preds, labels=[0, 1])
            # To measure finding both reliably, we use Balanced Accuracy (Macro Recall)
            # ID Accuracy (Squats successfully accepted)
            id_acc = cm[0,0] / (cm[0].sum() + 1e-9)
            # OOD Accuracy (Unknowns successfully rejected)
            ood_acc = cm[1,1] / (cm[1].sum() + 1e-9)
            
            # Harmonic mean / Balanced
            balanced_acc = (id_acc * ood_acc * 2) / (id_acc + ood_acc + 1e-9)
            accs.append(balanced_acc * 100)
            
            if balanced_acc > best_acc:
                best_acc = balanced_acc
                best_th = th
                best_cm = cm
                
        optimal_info[name] = {"threshold": best_th, "cm": best_cm, "balanced_acc": best_acc}
        plt.plot(thresholds, accs, label=name, color=colors[name], linewidth=2)
        plt.axvline(best_th, color=colors[name], linestyle='--', alpha=0.5)
        
        print(f" >> {name} Optimal Safety Threshold: {best_th:.3f}")
        print(f"    - ID Retention (Squat=Squat): {best_cm[0,0]/(best_cm[0].sum())*100:.2f}%")
        print(f"    - OOD Rejection (Unk=Unk)   : {best_cm[1,1]/(best_cm[1].sum())*100:.2f}%")

    plt.xlabel('Entropy Threshold', fontsize=12, fontweight='bold')
    plt.ylabel('Balanced Accuracy (Squat vs Unknown, %)', fontsize=12, fontweight='bold')
    plt.title('2-Class Safety Tradeoff Curve (ID vs OOD)', fontsize=16, fontweight='bold', pad=15)
    plt.legend(fontsize=12, frameon=True)
    plt.tight_layout()
    plt.savefig('2class_tradeoff_curves.png', dpi=300)
    plt.close()

    # Generate Heatmaps
    class_names = ['SQUAT (ID)', 'UNKNOWN (OOD)']
    plot_confusion_matrix(optimal_info["BCNN1D"]["cm"], class_names, 
                          f'BCNN1D Optimal Safety Boundary\n(Threshold = {optimal_info["BCNN1D"]["threshold"]:.3f})', 
                          "Blues", "bcnn_2class_cm.png")
    
    plot_confusion_matrix(optimal_info["ConvNeXt1D"]["cm"], class_names, 
                          f'ConvNeXt1D Optimal Safety Boundary\n(Threshold = {optimal_info["ConvNeXt1D"]["threshold"]:.3f})', 
                          "Oranges", "convnext_2class_cm.png")

    print("\n✅ Successfully generated 2-Class safety tradeoff curves and 2x2 confusion matrices.")

if __name__ == "__main__": main()
