import numpy as np
from sklearn.utils import compute_class_weight
import test
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
import re
import matplotlib.pyplot as plt
from Models_2411 import MLP, CNNLSTM, fNIRSNet
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, auc, f1_score, roc_auc_score
from sklearn.manifold import TSNE
import seaborn as sns
import torch
import torch.nn as nn
SEED = 42
g = torch.Generator()
g.manual_seed(SEED)


def flatten_X(X):
    """Flattens (N, C, T) to (N, C*T)"""
    return X.reshape(X.shape[0], -1)


def get_features(X_in, fs=128):
    N, C, T = X_in.shape
    time_axis = np.arange(T)

    f_mean = np.mean(X_in, axis=2)
    f_std = np.std(X_in, axis=2)
    f_min = np.min(X_in, axis=2)
    f_peak = np.max(X_in, axis=2)
    # Slope (Covariance method)
    time_axis = np.arange(T)
    t_mean = time_axis.mean()
    t_var = np.var(time_axis)
    
    # (y - y_mean)
    y_centered = X_in - f_mean[:, :, None] # Broadcasting
    # (t - t_mean)
    t_centered = time_axis - t_mean
    
    # Covariance numerator: sum((t-mean)*(y-mean)) / T
    numerator = np.mean(y_centered * t_centered, axis=2)
    
    # Slope = Cov / Var
    f_slope = numerator / t_var
   
    return np.concatenate([f_mean, f_std, f_peak, f_slope], axis=1)



def summarize_real_fake(fs, real_np, fake_np, y_real, y_fake, subj_real, subj_fake, fold_idx, save_dir, task_names):
    """
    1. Plots channel averages (Time Series) per subject, per task, per channel.
    2. Each plot contains 4 lines: Real HbO, Real HbR, Aug HbO, Aug HbR for ONE channel
    3. Computes statistics per channel and saves to txt file
    Total plots: 15 channels * 9 subjects * 2 tasks = 270 plots
    """
    unique_tasks = np.unique(y_real)
    unique_subjs = np.unique(subj_real)
    
    # Define log file path
    log_path = save_dir / "stats_summary.txt"
    
    # Open file in Append mode ('a')
    with open(log_path, "a") as f:
        f.write(f"\n{'='*20} Fold {fold_idx} Analysis {'='*20}\n")

        # --- Channel split ---
        mid = real_np.shape[1] // 2  # 15 channels for HbO, 15 for HbR
        n_channels = [4, 6, 7]
        
        for subj in unique_subjs:
            # Filter by subject
            subj_real_mask = (subj_real == subj)
            subj_fake_mask = (subj_fake == subj)
            
            for task in unique_tasks:
                task_name = task_names.get(task, f'Task{task}')
                # Combine subject and task masks
                r_mask = subj_real_mask & (y_real == task)
                f_mask = subj_fake_mask & (y_fake == task)
                
                if not np.any(r_mask) or not np.any(f_mask): 
                    continue
                
                real_task = real_np[r_mask]  # (trials, 30, time)
                fake_task = fake_np[f_mask]
                
                f.write(f"\n--- Fold {fold_idx} | Subject {subj} | Task {task_name} ---\n")
                print(f"\n--- Fold {fold_idx} | Subject {subj} | Task {task_name} ---")
                
                # Loop through each channel (0-14)
                for ch_idx in n_channels:
                    # Extract HbO and HbR for this channel
                    real_hbo_ch = real_task[:, ch_idx, :]        # (trials, time)
                    real_hbr_ch = real_task[:, mid + ch_idx, :]  # (trials, time)
                    fake_hbo_ch = fake_task[:, ch_idx, :]
                    fake_hbr_ch = fake_task[:, mid + ch_idx, :]
                    
                    # Average across trials only
                    real_hbo_avg = real_hbo_ch.mean(axis=0)  # (time,)
                    real_hbr_avg = real_hbr_ch.mean(axis=0)
                    fake_hbo_avg = fake_hbo_ch.mean(axis=0)
                    fake_hbr_avg = fake_hbr_ch.mean(axis=0)
                    
                    # Compute stats for HbO (this channel)
                    diff_hbo = np.abs(real_hbo_avg - fake_hbo_avg).mean()
                    r_std_hbo = real_hbo_ch.std(axis=0).mean()
                    f_std_hbo = fake_hbo_ch.std(axis=0).mean()
                    std_ratio_hbo = (f_std_hbo + 1e-8) / (r_std_hbo + 1e-8)
                    corr_hbo = np.corrcoef(real_hbo_avg, fake_hbo_avg)[0, 1]
                    
                    # Compute stats for HbR (this channel)
                    diff_hbr = np.abs(real_hbr_avg - fake_hbr_avg).mean()
                    r_std_hbr = real_hbr_ch.std(axis=0).mean()
                    f_std_hbr = fake_hbr_ch.std(axis=0).mean()
                    std_ratio_hbr = (f_std_hbr + 1e-8) / (r_std_hbr + 1e-8)
                    corr_hbr = np.corrcoef(real_hbr_avg, fake_hbr_avg)[0, 1]
                    
                    # Write stats
                    stats_line = (f"Ch{ch_idx:02d} | "
                                 f"HbO: Diff={diff_hbo:.4f} StdRatio={std_ratio_hbo:.4f} Corr={corr_hbo:.4f} | "
                                 f"HbR: Diff={diff_hbr:.4f} StdRatio={std_ratio_hbr:.4f} Corr={corr_hbr:.4f}")
                    
                    print(f"  {stats_line}")
                    f.write(stats_line + "\n")
                    
                    # Create the plot with 4 lines for this channel
                    fig, ax = plt.subplots(1, 1, figsize=(12, 5))
                    t = np.arange(len(real_hbo_avg)) / fs
                    
                    # Plot Real HbO (dark red) and Aug HbO (bright red)
                    ax.plot(t, real_hbo_avg, color='darkred', linestyle='-', linewidth=2, 
                           label=f'Real HbO', alpha=0.8)
                    ax.plot(t, fake_hbo_avg, color='red', linestyle='-', linewidth=2, 
                           label=f'Aug HbO', alpha=0.8)
                    
                    # Plot Real HbR (dark blue) and Aug HbR (light blue)
                    ax.plot(t, real_hbr_avg, color='darkblue', linestyle='-', linewidth=2, 
                           label=f'Real HbR', alpha=0.8)
                    ax.plot(t, fake_hbr_avg, color='deepskyblue', linestyle='-', linewidth=2, 
                           label=f'Aug HbR', alpha=0.8)
                    
                    ax.set_title(f"Subject {subj} - Task: {task_name} - Channel {ch_idx}\n")
                    ax.set_xlabel("Time")
                    ax.set_ylabel("Amplitude")
                    ax.legend(fontsize='medium', loc='best')
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    
                    # Save the plot
                    fig.savefig(save_dir / f"fold{fold_idx}_subj{subj}_task{task_name}_ch{ch_idx:02d}.png", dpi=100)
                    plt.close(fig)
                
        f.write(f"\n{'='*60}\n")

    # # --- PART 2: Subject-wise t-SNE on ACTUAL SIGNALS ---
    # print(f"Generating t-SNE plots for {len(unique_subjs)} subjects using RAW SIGNALS...")
    
    # # Define split index for HbO vs HbR (assuming first half is HbO)
    # n_channels = real_np.shape[1]
    # mid_idx = n_channels // 2
    
    # for s in unique_subjs:
    #     # Create figure: 1 row, 2 columns (Task 0, Task 1)
    #     fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    #     fig.suptitle(f"Fold {fold_idx} - Subject {s} - Raw Signal Distribution", fontsize=14)
        
    #     # Filter data for this subject
    #     s_r_mask = (subj_real == s)
    #     s_f_mask = (subj_fake == s)
        
    #     X_r_s = real_np[s_r_mask] # (N, 30, 102)
    #     y_r_s = y_real[s_r_mask]
    #     X_f_s = fake_np[s_f_mask]
    #     y_f_s = y_fake[s_f_mask]
        
    #     for t_idx, task in enumerate(unique_tasks):
    #         if t_idx >= len(axes): break
    #         ax = axes[t_idx]
            
    #         # Filter by Task
    #         X_r_t = X_r_s[y_r_s == task]
    #         X_f_t = X_f_s[y_f_s == task]
            
    #         if len(X_r_t) == 0 or len(X_f_t) == 0:
    #             ax.text(0.5, 0.5, "Not enough data", ha='center')
    #             continue

    #         # --- Prepare Raw Signals for t-SNE ---
    #         # We flatten (N, Channels, Time) -> (N, Features)
    #         # We split HbO and HbR to visualize them as distinct clusters
            
    #         # Real Data
    #         r_hbo = X_r_t[:, :mid_idx, :].reshape(X_r_t.shape[0], -1) # Flatten (15, 102) -> 1530
    #         r_hbr = X_r_t[:, mid_idx:, :].reshape(X_r_t.shape[0], -1)
            
    #         # Fake Data
    #         f_hbo = X_f_t[:, :mid_idx, :].reshape(X_f_t.shape[0], -1)
    #         f_hbr = X_f_t[:, mid_idx:, :].reshape(X_f_t.shape[0], -1)
            
    #         # Concatenate
    #         data_tsne = np.concatenate([r_hbo, r_hbr, f_hbo, f_hbr], axis=0)
            
    #         # Create Labels
    #         n_r = len(r_hbo)
    #         n_f = len(f_hbo)
    #         labels = (['Real HbO'] * n_r + 
    #                 ['Real HbR'] * n_r + 
    #                 ['Fake HbO'] * n_f + 
    #                 ['Fake HbR'] * n_f)
            
    #         # Run t-SNE
    #         perp = min(30, len(data_tsne) // 4) # Adjust perplexity for small sample sizes
    #         tsne = TSNE(n_components=2, perplexity=perp, random_state=42, init='pca', learning_rate='auto')
    #         X_emb = tsne.fit_transform(data_tsne)
            
    #         # Plot
    #         sns.scatterplot(x=X_emb[:,0], y=X_emb[:,1], hue=labels, style=labels,
    #                         palette={'Real HbO':'red', 'Real HbR':'blue', 
    #                                 'Fake HbO':'orange', 'Fake HbR':'cyan'},
    #                         s=80, alpha=0.7, ax=ax)
    #         ax.set_title(f"Task {task} (Raw Signals)")
    #         ax.legend(fontsize='small')

    #     plt.tight_layout()
    #     plt.savefig(save_dir / f"Fold{fold_idx}_Subj{s}_tSNE.png")
    #     plt.close(fig)


def gradient_penalty_emb(D, real, fake, subj_ids, task_ids, device):
    """
    Gradient penalty for critics that take (x, subject_ids, task_ids).
    """
    alpha = torch.rand(real.size(0), 1, 1, device=device).expand_as(real)
    interpolates = (alpha * real + (1 - alpha) * fake.detach()).requires_grad_(True)

    d_interpolates = D(interpolates, subj_ids, task_ids)

    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gradient_norm = gradients.norm(2, dim=1)
    gp = ((gradient_norm - 1) ** 2).mean()

    return gp

def train_cwgan_gp_emb(
    G, D,
    dataloader,
    device,
    latent_dim=128,
    n_epochs=50,
    n_critic=5,
    lr_g=1e-3,
    lr_d=1e-3,
    lambda_gp=10.0,
    betas=(0.0, 0.9),
    grad_clip=None,
):
    """
    Training loop for embedding-based CWGAN-GP:
      - G: CWGANGPGenerator(z, subject_ids, task_ids) -> 
      - D: CWGANGPCritic(x, subject_ids, task_ids) -> (B,)
    Dataloader must yield (x_real, subject_ids, task_ids).
    """
    G.train()
    D.train()

    opt_D = torch.optim.Adam(D.parameters(), lr=lr_d, betas=betas, eps=1e-8)
    opt_G = torch.optim.Adam(G.parameters(), lr=lr_g, betas=betas, eps=1e-8)

    global_step = 0

    for epoch in range(1, n_epochs + 1):
        for i, (x_real, subj_ids, task_ids) in enumerate(dataloader):
            x_real = x_real.to(device)
            subj_ids = subj_ids.to(device)
            task_ids = task_ids.to(device)
            batch_size = x_real.size(0)
            # ======== Train Discriminator ========
            opt_D.zero_grad(set_to_none=True)
            z = torch.randn(batch_size, latent_dim, device=device)
            x_fake = G(z, subj_ids, task_ids).detach()
            d_real = D(x_real, subj_ids, task_ids).mean()
            d_fake = D(x_fake, subj_ids, task_ids).mean()
            gp = gradient_penalty_emb(D, x_real, x_fake, subj_ids, task_ids, device)
            loss_D = (d_fake - d_real) + lambda_gp * gp
            loss_D.backward()
            if grad_clip is not None:
                clip_grad_norm_(D.parameters(), grad_clip)
            opt_D.step()
            global_step += 1

            # ======== Train Generator (Runs every n_critic batches) ========
            if global_step % n_critic == 0:
                opt_G.zero_grad(set_to_none=True)
                z = torch.randn(x_real.size(0), latent_dim, device=device)
                x_fake = G(z, subj_ids, task_ids)
                d_fake = D(x_fake, subj_ids, task_ids).mean()
                loss_G = -d_fake
                loss_G.backward()

                if grad_clip is not None:
                    clip_grad_norm_(G.parameters(), grad_clip)
                opt_G.step()

        print(f"[Epoch {epoch:03d}] D_loss: {loss_D.item():.4f} | G_loss: {loss_G.item():.4f}")
    return G, D

def train_torch_mlp(X_train, y_train, X_test, y_test, n_epochs=150, lr=1e-3, batch_size=16, weight_decay = 1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = len(np.unique(y_train))
    input_dim = X_train.shape[1]
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    model = MLP(input_dim, output_size=n_classes, hidden1_units=64, dropout_rate=0.5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    class_weights = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                      torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size, shuffle=True, generator=g
    )
    
    for epoch in range(n_epochs):
        model.train()
        
        # 1. Initialize counters for the epoch
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            
            # 2. Accumulate Loss (multiply by batch size to weight correctly)
            total_loss += loss.item() * xb.size(0)
            
            # 3. Collect predictions for full epoch accuracy
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.cpu().numpy())

        # 4. Calculate averages OUTSIDE the batch loop
        if epoch % 10 == 0:
            epoch_loss = total_loss / len(train_loader.dataset)
            epoch_acc = accuracy_score(all_labels, all_preds)
            print(f"Epoch {epoch}: Acc: {epoch_acc:.4f}, Loss: {epoch_loss:.4f}")

    # ---- Evaluation ----
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits = model(X_test_t)
        preds = logits.argmax(dim=1).cpu().numpy()
        probs = torch.softmax(logits, dim=1)[:, 1] .cpu().numpy()
    
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)
    return model, acc, f1, auc, preds


def train_cnn_lstm(X_train, y_train, X_test, y_test, device, n_epochs=150, batch_size=16, lr=1e-3, weight_decay = 1e-4, cnn_dropout=0.15, fc_dropout=0.3):
   
    # Convert to Tensors
    xt_t = torch.tensor(X_train, dtype=torch.float32)
    yt_t = torch.tensor(y_train, dtype=torch.long)
    xv_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    
    # Dataset & Loader
    dataset = TensorDataset(xt_t, yt_t)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=g)
    
    # Initialize Model
    n_classes = len(np.unique(y_train))
    model = CNNLSTM(n_channels=X_train.shape[1], n_timesteps=X_train.shape[2], n_outputs=n_classes,cnn_dropout=cnn_dropout, fc_dropout=fc_dropout).to(device)
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    # Optimizer & Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    class_weights = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    criterion = nn.CrossEntropyLoss()
    
    # Train Loop

    for epoch in range(n_epochs):
        model.train()
        
        # 1. Initialize counters for the epoch
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            
            # 2. Accumulate Loss (multiply by batch size to weight correctly)
            total_loss += loss.item() * xb.size(0)
            
            # 3. Collect predictions for full epoch accuracy
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.cpu().numpy())

        # 4. Calculate averages OUTSIDE the batch loop
        if epoch % 10 == 0:
            epoch_loss = total_loss / len(train_loader.dataset)
            epoch_acc = accuracy_score(all_labels, all_preds)
            print(f"Epoch {epoch}: Acc: {epoch_acc:.4f}, Loss: {epoch_loss:.4f}")


    # Evaluation
    model.eval()
    with torch.no_grad():
        logits = model(xv_t)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        probs = torch.softmax(logits, dim=1)[:, 1] .cpu().numpy()
        
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)
    return model, acc, f1, auc, preds

def train_fnirs_cnn(X_train, y_train, X_test, y_test, device, n_epochs=150, batch_size=16, lr=1e-3, weight_decay = 1e-4, dropout_rate=0.2):
    N, Ch, T = X_train.shape
    # Reshape Data for CNN: (N, Ch, T) -> (N, 1, Ch, T)
    if X_train.ndim == 3:
        X_train = X_train.reshape(-1, 1, Ch, T)
        X_test =X_test.reshape(-1, 1, Ch, T)

    # Setup Model
    n_classes = len(np.unique(y_train))
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    model = fNIRSNet(C=Ch, n_classes=n_classes, n_timesteps=T, dropout_rate=0.7).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    class_weights = torch.FloatTensor(class_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    criterion = nn.CrossEntropyLoss()

    # Create DataLoader
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                      torch.tensor(y_train, dtype=torch.long)),batch_size=batch_size, shuffle=True, generator=g)
    
    
    for epoch in range(n_epochs):
        model.train()
        
        # 1. Initialize counters for the epoch
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            
            # 2. Accumulate Loss (multiply by batch size to weight correctly)
            total_loss += loss.item() * xb.size(0)
            
            # 3. Collect predictions for full epoch accuracy
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(yb.cpu().numpy())

        # 4. Calculate averages OUTSIDE the batch loop
        if epoch % 10 == 0:
            epoch_loss = total_loss / len(train_loader.dataset)
            epoch_acc = accuracy_score(all_labels, all_preds)
            print(f"Epoch {epoch}: Acc: {epoch_acc:.4f}, Loss: {epoch_loss:.4f}")
            
    # Evaluation
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits = model(X_test_t)
        preds = logits.argmax(dim=1).cpu().numpy()
        probs = torch.softmax(logits, dim=1)[:, 1] .cpu().numpy()

    # Metrics
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs) 

    return model, acc, f1, auc, preds


def evaluate_model(model, X, y, device, model_type='torch'):
    """
    Evaluates model and returns: acc, f1, auc
    """
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        
        # --- SHAPE HANDLING ---
        if model_type == 'mlp':
            # Expects 2D: (Batch, Features)
            pass 
            
        elif model_type == 'fnirs':
            # Expects 4D: (Batch, 1, Channels, Time)
            # If input is 3D (Batch, Channels, Time), add the singleton dimension
            if X_tensor.ndim == 3:
                X_tensor = X_tensor.unsqueeze(1)
                
        elif model_type == 'dl':
            # Expects 3D: (Batch, Channels, Time) for Conv1d
            # If input is 4D (Batch, 1, Channels, Time), remove the singleton
            if X_tensor.ndim == 4:
                X_tensor = X_tensor.squeeze(1)
        # ----------------------

        outputs = model(X_tensor)
        probs = torch.softmax(outputs, dim=1)[:, 1] 
        _, preds = torch.max(outputs, 1)            
        
        y_true = y
        y_pred = preds.cpu().numpy()
        y_prob = probs.cpu().numpy()
        
        acc = accuracy_score(y_true, y_pred)
        f1  = f1_score(y_true, y_pred) 
        
        try:
            auc = roc_auc_score(y_true, y_prob)
        except ValueError:
            auc = 0.5 

        return acc, f1, auc
    




def diagnose_generated_data(G, real_data, device, latent_dim=64):
    """
    Compare generated vs real data statistics
    """
    G.eval()
    
    # Generate samples
    n_samples = 100
    gen_samples = []
    
    with torch.no_grad():
        for i in range(n_samples):
            z = torch.randn(1, latent_dim, device=device)
            subj_id = torch.randint(0, 9, (1,), device=device)
            task_id = torch.randint(0, 2, (1,), device=device)
            sample = G(z, subj_id, task_id).cpu().numpy()
            gen_samples.append(sample)
    
    gen_samples = np.concatenate(gen_samples, axis=0)  # (100, 153, 15)
    real_samples = real_data[:100]  # (100, 153, 15) or (100, 30, 153)
    
    print("\n=== Data Quality Check ===")
    print(f"Real data shape: {real_samples.shape}")
    print(f"Gen data shape: {gen_samples.shape}")
    
    # Basic statistics
    print(f"\nReal - Mean: {real_samples.mean():.4f}, Std: {real_samples.std():.4f}")
    print(f"Gen  - Mean: {gen_samples.mean():.4f}, Std: {gen_samples.std():.4f}")
    
    print(f"\nReal - Min: {real_samples.min():.4f}, Max: {real_samples.max():.4f}")
    print(f"Gen  - Min: {gen_samples.min():.4f}, Max: {gen_samples.max():.4f}")
    
    # Check for NaN/Inf
    print(f"\nReal - NaN: {np.isnan(real_samples).any()}, Inf: {np.isinf(real_samples).any()}")
    print(f"Gen  - NaN: {np.isnan(gen_samples).any()}, Inf: {np.isinf(gen_samples).any()}")
    
    # Temporal smoothness (should be similar for fNIRS)
    real_diff = np.abs(np.diff(real_samples, axis=1)).mean()
    gen_diff = np.abs(np.diff(gen_samples, axis=1)).mean()
    print(f"\nTemporal smoothness (lower = smoother):")
    print(f"Real: {real_diff:.4f}, Gen: {gen_diff:.4f}")
    
    # Diversity check
    gen_std_across_samples = gen_samples.std(axis=0).mean()
    real_std_across_samples = real_samples.std(axis=0).mean()
    print(f"\nDiversity (std across samples):")
    print(f"Real: {real_std_across_samples:.4f}, Gen: {gen_std_across_samples:.4f}")
    
    if gen_std_across_samples < 0.01:
        print("⚠️ WARNING: Very low diversity - possible mode collapse!")
    
    # Plot comparison
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # Plot first channel of 3 real samples
    for i in range(3):
        axes[0, i].plot(real_samples[i, :, 0])
        axes[0, i].set_title(f'Real Sample {i+1} - Ch 0')
        axes[0, i].set_ylim([real_samples.min(), real_samples.max()])
    
    # Plot first channel of 3 generated samples
    for i in range(3):
        axes[1, i].plot(gen_samples[i, :, 0])
        axes[1, i].set_title(f'Generated Sample {i+1} - Ch 0')
        axes[1, i].set_ylim([real_samples.min(), real_samples.max()])
    
    plt.tight_layout()
    plt.savefig('generated_vs_real.png')
    print("\n📊 Saved comparison plot to 'generated_vs_real.png'")
    
    G.train()
    return gen_samples