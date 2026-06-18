import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# ==========================================
# 1. BCNN Architecture
# ==========================================
class BCNN1D(nn.Module):
    def __init__(self, in_channels=132, num_classes=3, dropout_rate=0.3):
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
# 2. Data Loading
# ==========================================
def normalize_skeleton(seq):
    norm_seq = np.copy(seq)
    for t in range(seq.shape[0]):
        mid_hip = (norm_seq[t, 23, :3] + norm_seq[t, 24, :3]) / 2.0; mid_shoulder = (norm_seq[t, 11, :3] + norm_seq[t, 12, :3]) / 2.0
        norm_seq[t, :, :3] -= mid_hip; torso = np.linalg.norm(mid_shoulder - mid_hip)
        if torso > 1e-5: norm_seq[t, :, :3] /= torso
    return norm_seq

def load_all_data(target_frames=80):
    all_data = []
    # label_map: 0=O(Good), 1=X(Bad), 2=Unknown
    categories = [("extracted_good", 0), ("extracted_bad", 1), ("extracted_unknown", 2)]
    
    for base_dir, label in categories:
        pose_root = os.path.join(base_dir, "pose_data")
        if not os.path.exists(pose_root): continue
        
        # Search for npy files
        all_npy = glob.glob(os.path.join(pose_root, "**/*.npy"), recursive=True)
        seq_dirs = sorted(list(set(os.path.dirname(p) for p in all_npy)))
        
        # Limit total samples for plotting speed if needed
        # seq_dirs = seq_dirs[:500] 
        
        for sd in seq_dirs:
            npy = sorted(glob.glob(os.path.join(sd, "*.npy")))
            if len(npy) < 10: continue
            
            try:
                seq = normalize_skeleton(np.array([np.load(f) for f in npy]))
                tensor = torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).unsqueeze(0).transpose(1, 2)
                resized = F.interpolate(tensor, size=target_frames, mode='linear', align_corners=False).squeeze(0).transpose(0, 1).numpy().reshape(target_frames, 33, 4)
                all_data.append((resized, label))
            except Exception as e:
                continue
            
    return all_data

class SimpleDataset(Dataset):
    def __init__(self, data_list): self.data_list = data_list
    def __len__(self): return len(self.data_list)
    def __getitem__(self, idx):
        seq, y = self.data_list[idx]
        return torch.tensor(seq.reshape(seq.shape[0], -1), dtype=torch.float32).transpose(0, 1), torch.tensor(y, dtype=torch.long)

# ==========================================
# 3. Main Plotting Logic
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading data...")
    data_list = load_all_data()
    loader = DataLoader(SimpleDataset(data_list), batch_size=64, shuffle=False)
    
    print(f"Total samples: {len(data_list)}")
    if len(data_list) == 0:
        print("No data found!")
        return
    
    # Load Model
    model = BCNN1D(num_classes=3, dropout_rate=0.3).to(device)
    if os.path.exists("bcnn_premium_final.pth"):
        model.load_state_dict(torch.load("bcnn_premium_final.pth", map_location=device))
        print("Loaded bcnn_premium_final.pth")
    else:
        print("Error: bcnn_premium_final.pth not found!")
        return

    enable_mc_dropout_only(model)
    mc_samples = 50 # Reduced for speed
    
    all_probs = []
    all_labels = []
    all_entropies = []
    all_preds_raw = [] # Direct 3-class prediction
    
    print(f"Running inference with MC Dropout (count={mc_samples})...")
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            # MC Sampling
            sampled_logits = torch.stack([model(X) for _ in range(mc_samples)]) # [MC, B, C]
            mean_probs = F.softmax(sampled_logits, dim=2).mean(0).cpu().numpy() # [B, 3]
            
            # Calculate Entropy for 3 classes
            entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-10), axis=1)
            
            all_probs.extend(mean_probs)
            all_labels.extend(y.numpy())
            all_entropies.extend(entropy)
            all_preds_raw.extend(mean_probs.argmax(1))
            
    all_labels = np.array(all_labels)
    all_entropies = np.array(all_entropies)
    all_preds_raw = np.array(all_preds_raw)
    
    # --- 1. Threshold Sweep Graph ---
    # For 3 classes, max entropy is ln(3) ~ 1.09
    thresholds = np.linspace(0, 1.1, 50) 
    accuracies = []
    for t in thresholds:
        # A sample is "Unknown" if uncertainty is higher than threshold,
        # OR if the model already predicted class 2 (Unknown) with confidence.
        # But usually we check if we should "overwrite" O/X with Unknown if entropy is high.
        final_preds = np.copy(all_preds_raw)
        final_preds[all_entropies > t] = 2 # Force to Unknown if too uncertain
        acc = accuracy_score(all_labels, final_preds)
        accuracies.append(acc)
        
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, accuracies, linewidth=2, color='#4A90E2', label='3-Class Accuracy')
    best_t = thresholds[np.argmax(accuracies)]
    plt.axvline(x=best_t, color='red', linestyle='--', label=f'Best Threshold: {best_t:.3f}')
    plt.xlabel('Entropy Threshold')
    plt.ylabel('Accuracy')
    plt.title('Performance vs. Uncertainty Threshold (Refined 0/1/2 Class)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("threshold_accuracy_graph.png", dpi=300)
    print("Saved threshold_accuracy_graph.png")
    
    # --- 2. Confusion Matrix ---
    # Draw CM for the raw predictions (no threshold)
    cm_raw = confusion_matrix(all_labels, all_preds_raw)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_raw, annot=True, fmt='d', cmap='Oranges', xticklabels=['O', 'X', 'Unknown'], yticklabels=['O', 'X', 'Unknown'])
    plt.xlabel('Predicted (Raw)')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix (Argmax Prediction)')
    plt.savefig("confusion_matrix_raw.png", dpi=300)
    print("Saved confusion_matrix_raw.png")

    # Draw CM for the thresholded predictions
    final_preds = np.copy(all_preds_raw)
    final_preds[all_entropies > best_t] = 2
    cm_t = confusion_matrix(all_labels, final_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_t, annot=True, fmt='d', cmap='Blues', xticklabels=['O', 'X', 'Unknown'], yticklabels=['O', 'X', 'Unknown'])
    plt.xlabel('Predicted (Thresholded)')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix (Threshold={best_t:.3f})')
    plt.savefig("confusion_matrix_3class.png", dpi=300)
    print("Saved confusion_matrix_3class.png")
    
    # --- 3. Entropy Distribution Plot (KDE) ---
    plt.figure(figsize=(10, 6))
    colors = ['#2ECC71', '#E74C3C', '#9B59B6']
    for i, name in enumerate(['O (Good)', 'X (Bad)', 'Unknown']):
        subset = all_entropies[all_labels == i]
        if len(subset) > 0:
            sns.kdeplot(subset, label=name, color=colors[i], fill=True, alpha=0.3)
    plt.axvline(x=best_t, color='black', linestyle='--', label='Optimal Threshold')
    plt.xlabel('Model Uncertainty (Entropy)')
    plt.ylabel('Density')
    plt.title('Uncertainty Distribution by Ground Truth Class (KDE)')
    plt.legend()
    plt.savefig("entropy_distribution.png", dpi=300)
    print("Saved entropy_distribution.png")

    # --- 4. Box Plot (Box & Whisker) ---
    plt.figure(figsize=(8, 6))
    # Prepare data for boxplot: list of arrays
    plot_data = [all_entropies[all_labels == i] for i in range(3)]
    # Use seaborn for a prettier boxplot
    import pandas as pd
    df_box = pd.DataFrame({
        'Entropy': all_entropies,
        'Class': [(['O', 'X', 'Unknown'][l]) for l in all_labels]
    })
    sns.boxplot(x='Class', y='Entropy', data=df_box, palette=colors, hue='Class', legend=False)
    plt.axhline(y=best_t, color='black', linestyle='--', label='Threshold')
    plt.title('Uncertainty Distribution by Class (Box Plot)')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig("entropy_boxplot.png", dpi=300)
    print("Saved entropy_boxplot.png")

    print("\nClassification Report (at best threshold):")
    print(classification_report(all_labels, final_preds, target_names=['O', 'X', 'Unknown']))

if __name__ == "__main__":
    main()
