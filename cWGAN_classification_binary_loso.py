from matplotlib import scale
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from pathlib import Path
from Models_2411 import CWGANGPGenerator, CWGANGPCritic
from Utils_2411 import train_cwgan_gp_emb, train_torch_mlp, flatten_X, summarize_real_fake, get_features, train_cnn_lstm, train_fnirs_cnn, diagnose_generated_data
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Qt5Agg")
import os
import random

SEED = 42
random.seed(SEED)
os.environ['PYTHONHASHSEED'] = str(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
g = torch.Generator()
g.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
data = np.load("Data/real_dataset.npz")
# Extract the arrays from the file
X = data['X']
y = data['y']
ch_names = data['ch_names'] 
# print("Channel Names:", ch_names)
save_root = Path("cWGAN_Folds")
save_root.mkdir(exist_ok=True)

# OLD-extract only the task period 
fs = 10.2
start = int(5*fs)  # task onset at 5s
end = int(20*fs)   # 15s task period
# selected_chans = [4,5,6,7,19,20,21,22]  # Use all channels
X = X[:,:,:, start:end]
dict = { 2: 'MI', 3: 'Rest', 5: 'ME'}
# Extract indices for trials with labels 2 (MI) or 5 (ME) or 3 (rest)
mask = np.isin(y, [3, 5])

# Filter trials in X and corresponding labels in y
X_filtered = []
y_filtered = []

for subj in range(X.shape[0]):
    subj_mask = mask[subj]
    X_filtered.append(X[subj][subj_mask])
    y_filtered.append(y[subj][subj_mask])

X_filtered = np.array(X_filtered)
y_filtered = np.array(y_filtered)

# Map labels: 5 (ME) -> 1, 2 (MI) -> 0
# (Adjusted based on your specific mapping logic in the original code)
y_filtered = np.where(y_filtered == 3, 0, 1)
task_names = {0: 'Rest', 1: 'Motor Execution'} #'Motor Imagery''Rest'

# Define shapes
n_subjects = X_filtered.shape[0]
n_trials_per_subj = X_filtered.shape[1]
n_channels = X_filtered.shape[2]
n_samples = X_filtered.shape[3]

# --- MODIFICATION: Defined list of ratios ---
ratios = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5]

print("Filtered X shape:", X_filtered.shape)
print("Filtered y shape:", y_filtered.shape)

# Flatten for cross-validation
X_flat = X_filtered.reshape(n_subjects * n_trials_per_subj, n_channels, n_samples)
y_flat = y_filtered.reshape(-1)

subject_ids = np.repeat(np.arange(n_subjects), n_trials_per_subj) 
logo = LeaveOneGroupOut()
folds = list(logo.split(X_flat, y_flat, groups=subject_ids))

# GAN parameters
latent_dim = 64
n_tasks = len(np.unique(y_flat))
cond_dim = n_subjects + n_tasks 

for fold_idx, (train_idx, test_idx) in enumerate(folds, start=1):

    print(f"\n=== Fold {fold_idx}/{len(folds)} (LOSO) ===")

    # --- Split data by subject ---
    train_subjects = np.unique(subject_ids[train_idx])
    test_subject  = np.unique(subject_ids[test_idx])
    print(f"Train subjects: {train_subjects}")
    print(f"Test  subjects: {test_subject}")

    # --- Get RAW training data for this fold ---
    X_train_real_raw = X_flat[train_idx]
    y_train_real = y_flat[train_idx]
    
    # ---- Get Raw test data for this fold ----
    X_test_real_raw = X_flat[test_idx]
    y_test_real = y_flat[test_idx]

    # --- Per channel Min-Max Scaling ---   
    X_train_scaled = np.zeros_like(X_train_real_raw)
    scalers = []
    for ch in range(n_channels):
        scaler = MinMaxScaler(feature_range=(-1,1))
        channel_data = X_train_real_raw[:, ch, :].reshape(-1, 1) # Reshape to 2D: (n_samples * n_timepoints, 1)
        scaled_data = scaler.fit_transform(channel_data)
        X_train_scaled[:, ch, :] = scaled_data.reshape(X_train_scaled[:, ch, :].shape)
        scalers.append(scaler)


    # --- Build dataloader for training subset ---
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_real, dtype=torch.long) 
    subj_train_tensor = torch.tensor(subject_ids[train_idx], dtype=torch.long)

    dataset = TensorDataset(X_train_tensor, subj_train_tensor, y_train_tensor)
    gan_dataloader = DataLoader(dataset, batch_size=16, shuffle=True, drop_last=True, generator=g)

    # --- Initialize and train/load GAN (Done once per fold) ---
    G  = CWGANGPGenerator(noise_dim=latent_dim, num_subjects=n_subjects, num_tasks=n_tasks,out_channels=n_channels,seq_len=n_samples).to(device)
    D = CWGANGPCritic(num_subjects=n_subjects, num_tasks= n_tasks, in_channels=n_channels).to(device)
    # G = CWGANGPGenerator(noise_dim=latent_dim, num_subjects=n_subjects, num_tasks=n_tasks, out_channels=n_channels, seq_len=n_samples,
    #                      subject_emb_dim=8,task_emb_dim=2).to(device)
    # D = CWGANGPCritic(num_subjects=n_subjects, num_tasks=n_tasks, in_channels=n_channels, seq_len=n_samples,
    #                   subject_emb_dim=8, task_emb_dim=2).to(device)

    g_path = save_root / f"G_fold{fold_idx}.pth"
    if g_path.exists():
        print(f"Skipping GAN training for fold {fold_idx} (found saved model).")
        G.load_state_dict(torch.load(g_path, map_location=device))
    else:
        G, D = train_cwgan_gp_emb(G, D, gan_dataloader, device, latent_dim=latent_dim, lambda_gp=10.0, n_critic=5, lr_g=1e-4, lr_d=1e-4, n_epochs=300)
        torch.save(G.state_dict(), g_path)
        print(f"Saved generator for fold {fold_idx}")


    # diagnose_generated_data(G, X_train_scaled, device, latent_dim)

    # =========================================================================
    # Real Classification (Done once per fold, used as baseline)
    # =========================================================================
    
    # Z-score normalization for classifiers (Training data statistics)
    X_test_z = np.zeros_like(X_test_real_raw)
    
    # We will reuse these means/stds for augmented data later
    means_per_ch = []
    stds_per_ch = []

    for ch in range(n_channels):
        mu = X_train_real_raw[:, ch, :].mean()
        sd = X_train_real_raw[:, ch, :].std() + 1e-8
        means_per_ch.append(mu)
        stds_per_ch.append(sd)
        
        X_test_z[:, ch, :] = (X_test_real_raw[:, ch, :] - mu) / sd

    X_test_real_mlp = flatten_X(X_test_z)

    # =========================================================================
    # Loop over Ratios
    # =========================================================================
    for ratio in ratios:
        print(f"\n--- Processing Ratio: {ratio} (Fold {fold_idx}) ---")

        if ratio == 0.0:
            # Real-only case: no fake data generation needed
            X_train_aug_raw = X_train_real_raw.copy()
            y_train_aug = y_train_real.copy()
            print(f"Ratio 0.0: Using real data only ({len(y_train_aug)} samples)")
        else:

        # ---- Generate fake data for train subjects ----
            G.eval()
            all_fake = []
            all_fake_labels = []
            all_fake_subjects = []
            gen_seed = SEED + fold_idx 
            torch.manual_seed(gen_seed)
            torch.cuda.manual_seed(gen_seed)
            
            with torch.no_grad():
                for subj in train_subjects:
                    for task in range(n_tasks):
                        # Compute num of trials per class
                        n_real_per_calss = int(((subj_train_tensor == subj) & (y_train_tensor == task)).sum().item())
                        n_fake_per_task = int(ratio * n_real_per_calss) # Updated with loop variable
                        
                        if n_fake_per_task > 0:
                            # Generate noise samples
                            z = torch.randn(n_fake_per_task, latent_dim, device=device) 
                            subj_batch = torch.full((n_fake_per_task,), subj, dtype=torch.long, device=device)
                            task_batch = torch.full((n_fake_per_task,), task, dtype=torch.long, device=device)
                            
                            # Generate fake data
                            x_fake_tensor = G(z, subj_batch, task_batch)

                            all_fake.append(x_fake_tensor.cpu())
                            all_fake_labels.extend([task] * n_fake_per_task)
                            all_fake_subjects.extend([subj] * n_fake_per_task)

            if len(all_fake) > 0:
                X_train_fake_np = torch.cat(all_fake).numpy()
                y_train_fake = np.array(all_fake_labels)
                subj_train_fake = np.array(all_fake_subjects)
            else:
                # Handle case where ratio is very small or 0
                X_train_fake_np = np.empty((0, n_channels, n_samples))
                y_train_fake = np.array([])
                subj_train_fake = np.array([])

            print(f"Generated fake trials: {X_train_fake_np.shape} for fold {fold_idx} ratio {ratio}")

            # if fold_idx == 1 and ratio == 0.5:
            #     summarize_real_fake(fs,
            #             X_train_scaled,                  # Real Data
            #             X_train_fake_np.astype(np.float32),# Fake Data
            #             y_train_real,                  # Real Labels
            #             y_train_fake,                   # Fake Labels
            #             subject_ids[train_idx],               # Real Subjects 
            #             subj_train_fake,                   # Fake Subjects 
            #             fold_idx,
            #             save_root,
            #             task_names
            #         )


            # Data Augmentation (Concatenate Real + Fake)
            X_train_fake_raw = np.zeros_like(X_train_fake_np)
            if len(X_train_fake_np) > 0:
                for ch in range(n_channels):
                    X_train_fake_raw[:, ch, :] = scalers[ch].inverse_transform(X_train_fake_np[:, ch, :])

                X_train_aug_raw = np.concatenate([X_train_real_raw, X_train_fake_raw], axis=0)
                y_train_aug = np.concatenate([y_train_real, y_train_fake], axis=0)
            else:
                X_train_aug_raw = X_train_real_raw
                y_train_aug = y_train_real

        # Shuffle augmented training data
        perm = np.random.permutation(len(y_train_aug))
        X_train_aug_raw = X_train_aug_raw[perm]
        y_train_aug = y_train_aug[perm]

        print(f"Final Training data shape: {X_train_aug_raw.shape}, Labels shape: {y_train_aug.shape}")

        # Z-score for augmented data (using Real data statistics)
        X_train_aug_z = np.zeros_like(X_train_aug_raw)
        for ch in range(n_channels):
            X_train_aug_z[:, ch, :] = (X_train_aug_raw[:, ch, :] - means_per_ch[ch]) / stds_per_ch[ch]

        X_train_aug_mlp = flatten_X(X_train_aug_z)

        # -------------------------------
        # Training
        # -------------------------------
        print(f"Training classifiers for ratio {ratio}...")

        # --- MLP (augmented) ---
        _, acc_mlp_aug, f1_mlp_aug, auc_mlp_aug, _ = train_torch_mlp(
             X_train_aug_mlp, y_train_aug, X_test_real_mlp, y_test_real,
             n_epochs=60, batch_size=16, weight_decay=1e-2)

        # --- DL (augmented) ---
        _, acc_cnn_lstm_aug, f1_cnn_lstm_aug, auc_cnn_lstm_aug, _ = train_cnn_lstm(
             X_train_aug_z, y_train_aug, X_test_z, y_test_real,
             device, n_epochs=60, batch_size=16, lr=1e-3, weight_decay=2e-2,cnn_dropout=0.5, fc_dropout=0.5) 
        
        # --- Fnirs-CNN (augmented) ---
        _, acc_fnirs_aug, f1_fnirs_aug, auc_fnirs_aug, _ = train_fnirs_cnn(
             X_train_aug_z, y_train_aug, X_test_z, y_test_real,
             device, n_epochs=30, batch_size=16, lr=1e-3, weight_decay=2e-1)
        
        # -------------------------------
        # --- Record and Save Results ---
        # -------------------------------
        fold_results = {
            "fold": fold_idx,
            "ratio": ratio,
            "train_subjects": train_subjects.tolist(),
            "test_subjects": test_subject.tolist(),
            "acc_mlp": acc_mlp_aug,
            "acc_cnn_lstm": acc_cnn_lstm_aug,
            "acc_fnirs": acc_fnirs_aug,
            "f1_mlp": f1_mlp_aug,
            "f1_cnn_lstm": f1_cnn_lstm_aug,
            "f1_fnirs": f1_fnirs_aug,
            "auc_mlp": auc_mlp_aug,
            "auc_cnn_lstm": auc_cnn_lstm_aug,
            "auc_fnirs": auc_fnirs_aug,
        }

        print(f"[Fold {fold_idx} | Ratio {ratio}] Results saved.")
        
        results_path = save_root / "classical_results_ratios.csv"
        if results_path.exists():
                df_old = pd.read_csv(results_path)
                df_new = pd.concat([df_old, pd.DataFrame([fold_results])], ignore_index=True)
        else:
                df_new = pd.DataFrame([fold_results])
        df_new.to_csv(results_path, index=False)


print("\n=== All Folds Complete ===")
if (save_root / "classical_results_ratios.csv").exists():
    df = pd.read_csv(save_root / "classical_results_ratios.csv")
    # Group by Ratio to see how augmentation amount affects performance
    summary = df.groupby("ratio")[["acc_mlp","acc_cnn_lstm","acc_fnirs"]].mean()
    print("Average Accuracy by Ratio:")
    print(summary)