import os, glob, numpy as np, torch, torch.nn as nn, torch.optim as optim, random, json
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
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
        label = label_map[base_dir]; pose_root = os.path.join(base_dir, "pose_data")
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
                    in_dist_data.append((resized, label, vid, base_dir.split("_")[-1]))
    return in_dist_data, ood_data

class MemoryDataset(Dataset):
    def __init__(self, data_list, is_train=False): self.data_list = data_list; self.is_train = is_train
    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx):
        seq, y, _, _ = self.data_list[idx]; 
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
    tpr, fpr = np.concatenate([[0.0], tps/n_pos]), np.concatenate([[0.0], fps/n_neg]); return float(np.trapezoid(tpr, fpr))

def main():
    set_seed(42); id_data, ood_data = load_data(); id_labels = np.array([d[1] for d in id_data]); id_groups = np.array([f"{d[3]}_{d[2]}" for d in id_data])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    mc_samples_list = [1, 5, 10, 20, 30, 50, 100]
    fold_models = []
    test_loaders = []
    ood_loaders = []

    print("🚀 [Phase 1] Training BCNN Models for 5 Folds...")
    for fold, (train_idx, test_idx) in enumerate(sgkf.split(id_data, id_labels, groups=id_groups)):
        set_seed(42)
        train_loader = DataLoader(MemoryDataset([id_data[i] for i in train_idx], True), 32, True)
        test_loader = DataLoader(MemoryDataset([id_data[i] for i in test_idx]), 32)
        ood_loader = DataLoader(MemoryDataset(ood_data), 32)
        
        model = BCNN1D(dropout_rate=0.5).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, 100)
        
        for epoch in range(100):
            model.train()
            for X, y in train_loader: X, y = X.to(device), y.to(device); optimizer.zero_grad(); criterion(model(X), y).backward(); optimizer.step()
            scheduler.step()
        
        fold_models.append(model)
        test_loaders.append(test_loader)
        if fold == 0: ood_loaders.append(ood_loader) # Same OOD data for all
        print(f"✅ Fold {fold+1} trained.")

    print("\n🚀 [Phase 2] Evaluating MC Samples...")
    results = {"Accuracy": [], "AUROC_Entropy": [], "AUROC_Energy": []}
    
    for samples in mc_samples_list:
        fold_accs, fold_ent_aucs, fold_eng_aucs = [], [], []
        for fold in range(5):
            set_seed(42) # Strict inference sync
            model = fold_models[fold]; model.eval()
            for m in model.modules(): 
                if isinstance(m, nn.Dropout): m.train()
                
            test_loader = test_loaders[fold]
            ood_loader = ood_loaders[0]
            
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
                    
            y_true = np.concatenate([np.zeros(len(id_ents)), np.ones(len(ood_ents))])
            fold_accs.append(100. * correct / total)
            fold_ent_aucs.append(roc_auc_score_np(y_true, np.concatenate([id_ents, ood_ents])))
            fold_eng_aucs.append(roc_auc_score_np(y_true, np.concatenate([id_energy, ood_energy])))

        results["Accuracy"].append(float(np.mean(fold_accs)))
        results["AUROC_Entropy"].append(float(np.mean(fold_ent_aucs)))
        results["AUROC_Energy"].append(float(np.mean(fold_eng_aucs)))
        print(f" -> MC {samples:3d} | Acc: {results['Accuracy'][-1]:.2f}% | AUC(Ent): {results['AUROC_Entropy'][-1]:.4f}")

    with open("results/ablation_mc_samples.json", "w") as f: json.dump({"samples": mc_samples_list, "results": results}, f, indent=4)
    
    # Plotting
    sns.set_theme(style="whitegrid")
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    color1 = '#4A90E2' # Blue
    ax1.set_xlabel('Number of MC Dropout Samples', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Accuracy (%)', color=color1, fontsize=11, fontweight='bold')
    ax1.plot(mc_samples_list, results["Accuracy"], marker='o', color=color1, linewidth=2, label='Accuracy', zorder=3)
    ax1.tick_params(axis='y', labelcolor=color1)
    # 데이터가 겹치지 않도록 Y축 범위 확장 (상단 범례 공간 확보)
    ax1.set_ylim(min(results["Accuracy"])-2, max(results["Accuracy"])+8)
    
    ax2 = ax1.twinx()
    color2 = '#F5A623' # Orange
    color3 = '#7ED321' # Green
    ax2.set_ylabel('AUROC', color='black', fontsize=11, fontweight='bold')
    ax2.plot(mc_samples_list, results["AUROC_Entropy"], marker='s', color=color2, linewidth=2, label='AUROC (Entropy)', zorder=4)
    ax2.plot(mc_samples_list, results["AUROC_Energy"], marker='^', color=color3, linewidth=1.5, linestyle='--', label='AUROC (Energy)', zorder=2)
    ax2.tick_params(axis='y', labelcolor='black')
    # AUROC Y축 범위 확장
    ax2.set_ylim(min(min(results["AUROC_Entropy"]), min(results["AUROC_Energy"]))-0.05, 1.0)
    
    # 범례 합치기 및 상단 배치
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    # loc='upper left'로 옮겨 제목과 겹침 방지하며 데이터 가림 최소화
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=9, frameon=True, shadow=True)
    
    plt.title("Impact of MC Dropout Samples on Performance", fontsize=13, fontweight='bold', pad=20)
    
    # 레이아웃 여백 조정
    plt.tight_layout()
    # 논문_그래프 폴더에 저장
    os.makedirs('논문_그래프', exist_ok=True)
    plt.savefig('논문_그래프/ablation_mc_samples.png', dpi=300, bbox_inches='tight')
    print("✅ Saved ablation_mc_samples.png to 논문_그래프/")

if __name__ == "__main__": main()
