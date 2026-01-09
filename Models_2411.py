import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class CWGANGPGenerator(nn.Module):
    def __init__(
        self,
        noise_dim=128,
        num_subjects=10,
        num_tasks=2,
        embed_dim=64,
        base_channels=64,
        out_channels=30,
        seq_len=102  
    ):
        super().__init__()
        self.seq_len = seq_len
        
        # Embeddings
        self.subject_embed = nn.Embedding(num_subjects, embed_dim)
        self.task_embed = nn.Embedding(num_tasks, embed_dim)

        cond_total = embed_dim * 2

        self.l1_size = seq_len // 4
        self.l2_size = seq_len // 2
        self.l3_size = seq_len # Target size
        
        self.init_time_dim = max(4, seq_len // 8) 
        
        self.fc = nn.Linear(noise_dim + cond_total, base_channels * self.init_time_dim)

        # Upsampling path
        self.ups = nn.Sequential(
            # Layer 1
            nn.Upsample(size=self.l1_size, mode='linear', align_corners=False),
            nn.Conv1d(base_channels, 128, kernel_size=5, padding=2),
            nn.InstanceNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 2
            nn.Upsample(size=self.l2_size, mode='linear', align_corners=False),
            nn.Conv1d(128, 64, kernel_size=5, padding=2),
            nn.InstanceNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),

            # Layer 3 (Final Target Size)
            nn.Upsample(size=self.l3_size, mode='linear', align_corners=False),
            nn.Conv1d(64, 32, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),

            # Refinement
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.InstanceNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.to_signal = nn.Sequential(
            nn.Conv1d(32, out_channels, kernel_size=1),
            nn.Tanh() 
        )

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, z, subject_ids, task_ids):
        subj_e = self.subject_embed(subject_ids)
        task_e = self.task_embed(task_ids)
        cond = torch.cat([subj_e, task_e], dim=1)

        h = torch.cat([z, cond], dim=1)
        
        # Dynamic View based on init_time_dim calculated in __init__
        h = self.fc(h).view(h.size(0), -1, self.init_time_dim) 
        
        h = self.ups(h)
        x = self.to_signal(h)

        return x


class CWGANGPCritic(nn.Module):
    def __init__(
        self,
        num_subjects=10,
        num_tasks=2,
        embed_dim=64,
        in_channels=30,
        cond_channels=1, 
        minibatch_out_features=5,
        minibatch_intermediate_features=16,
    ):
        super().__init__()
        self.subject_embed = nn.Embedding(num_subjects, embed_dim)
        self.task_embed = nn.Embedding(num_tasks, embed_dim)
        self.cond_map = nn.Linear(embed_dim * 2, cond_channels) 

        self.backbone = nn.Sequential(
            nn.Conv1d(in_channels + cond_channels, 64, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(128, 256, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(256, 512, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # self.minibatch_discrimination = MinibatchDiscrimination1d(
        #     in_features=512,
        #     out_features=minibatch_out_features,
        #     intermediate_features=minibatch_intermediate_features
        # )

        self.to_score = nn.Linear(512, 1)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        if isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x, subject_ids, task_ids):
        # x shape is (B, C, T) -> T can be anything (102, 150, 500...)
        B, C, T = x.shape
        
        subj_e = self.subject_embed(subject_ids)
        task_e = self.task_embed(task_ids)
        cond_e = torch.cat([subj_e, task_e], dim=1)

        # 1. Project to single time step: (B, cond_channels)
        cond_val = self.cond_map(cond_e) 
        
        # 2. Reshape to (B, cond_channels, 1)
        cond_val = cond_val.view(B, -1, 1)
        
        # 3. Repeat/Expand to match T: (B, cond_channels, T)
        cond_series = cond_val.expand(-1, -1, T)

        x_in = torch.cat([x, cond_series], dim=1)

        features = self.backbone(x_in)
        features_pooled = features.mean(dim=2) 
        # features_with_mb = self.minibatch_discrimination(features_pooled)

        return self.to_score(features_pooled)

# class CWGANGPGenerator(nn.Module):
#     """
#     Conditional Generator with embedding-based conditioning
#     For MI vs ME classification (2 tasks)
#     """
#     def __init__(self, 
#                  noise_dim=128,
#                  num_subjects=10,
#                  num_tasks=2,          # MI and ME
#                  out_channels=30,
#                  seq_len=153,
#                  subject_emb_dim=8,
#                  task_emb_dim=2):      # Reduced from 4 to 2
#         super().__init__()
        
#         self.noise_dim = noise_dim
#         self.out_channels = out_channels
#         self.seq_len = seq_len
        
#         # Embeddings
#         self.subject_embedding = nn.Embedding(num_subjects, subject_emb_dim)
#         self.task_embedding = nn.Embedding(num_tasks, task_emb_dim)
        
#         # Input: noise + subject_emb + task_emb
#         input_dim = noise_dim + subject_emb_dim + task_emb_dim  # 128 + 8 + 2 = 138
#         hidden_dim = seq_len  # 153
#         output_dim = seq_len * out_channels  # 153 * 30 = 4590
        
#         # Network
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, output_dim)

#         self.apply(self.init_weights)

#     def init_weights(self, m):
#         if isinstance(m, (nn.Conv1d, nn.Linear)):
#             nn.init.xavier_uniform_(m.weight)
#             if m.bias is not None:
#                 nn.init.zeros_(m.bias)
#         elif isinstance(m, nn.Embedding):
#             nn.init.normal_(m.weight, std=0.02)

#     def forward(self, z, subject_ids, task_ids):
#         """
#         Args:
#             z: (batch_size, noise_dim)
#             subject_ids: (batch_size,) - indices [0, 9]
#             task_ids: (batch_size,) - indices [0, 1] (0=MI, 1=ME)
#         Returns:
#             generated: (batch_size, seq_len, out_channels)
#         """
#         batch_size = z.size(0)
        
#         # Get embeddings
#         subj_emb = self.subject_embedding(subject_ids)  # (batch, 8)
#         task_emb = self.task_embedding(task_ids)        # (batch, 2)
        
#         # Concatenate all inputs
#         x = torch.cat([z, subj_emb, task_emb], dim=1)  # (batch, 138)
        
#         # Forward pass
#         x = self.fc1(x)
#         x = F.leaky_relu(x, negative_slope=0.2)
#         x = self.fc2(x)
#         x = torch.tanh(x)
        
#         # Reshape to (batch, seq_len, channels)
#         x = x.view(batch_size, self.out_channels, self.seq_len)
        
#         return x

# class CWGANGPCritic(nn.Module):
#     """
#     Conditional Critic with embedding-based conditioning
#     For MI vs ME classification (2 tasks)
#     """
#     def __init__(self,
#                  num_subjects=10,
#                  num_tasks=2,
#                  in_channels=30,
#                  seq_len=153,
#                  subject_emb_dim=8,
#                  task_emb_dim=2):
#         super().__init__()
        
#         self.seq_len = seq_len
#         self.in_channels = in_channels
        
#         # Embeddings
#         self.subject_embedding = nn.Embedding(num_subjects, subject_emb_dim)
#         self.task_embedding = nn.Embedding(num_tasks, task_emb_dim)
        
#         # Input: flattened signal + embeddings
#         input_dim = (seq_len * in_channels) + subject_emb_dim + task_emb_dim
#         # = 4590 + 8 + 2 = 4600
#         hidden_dim = seq_len  # 153
        
#         # Network
#         self.fc1 = nn.Linear(input_dim, hidden_dim)
#         self.fc2 = nn.Linear(hidden_dim, 1)

#         self.apply(self.init_weights)

#     def init_weights(self, m):
#         if isinstance(m, (nn.Conv1d, nn.Linear)):
#             nn.init.xavier_uniform_(m.weight)
#             if m.bias is not None:
#                 nn.init.zeros_(m.bias)
#         elif isinstance(m, nn.Embedding):
#             nn.init.normal_(m.weight, std=0.02)

#     def forward(self, x, subject_ids, task_ids):
#         """
#         Args:
#             x: (batch_size, seq_len, in_channels)
#             subject_ids: (batch_size,)
#             task_ids: (batch_size,)
#         Returns:
#             score: (batch_size, 1)
#         """
#         batch_size = x.size(0)
        
#         # Flatten input signal
#         x_flat = x.view(batch_size, -1)
        
#         # Get embeddings
#         subj_emb = self.subject_embedding(subject_ids)
#         task_emb = self.task_embedding(task_ids)
        
#         # Concatenate
#         x = torch.cat([x_flat, subj_emb, task_emb], dim=1)
        
#         # Forward pass
#         x = self.fc1(x)
#         x = F.leaky_relu(x, negative_slope=0.2)
#         x = self.fc2(x)
        
#         return x
    
class MinibatchDiscrimination1d(nn.Module):
    def __init__(self, in_features, out_features=5, intermediate_features=16):
        super(MinibatchDiscrimination1d, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.intermediate_features = intermediate_features
        
        self.T = nn.Parameter(
            torch.randn(in_features, out_features, intermediate_features) * 0.1
        )
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # Compute M_i = x_i * T
        M = x.mm(self.T.view(self.in_features, -1))
        M = M.view(batch_size, self.out_features, self.intermediate_features)
        
        # Compute pairwise L1 distances
        M_expanded_i = M.unsqueeze(1)  # (B, 1, out_features, intermediate_features)
        M_expanded_j = M.unsqueeze(0)  # (1, B, out_features, intermediate_features)
        distances = torch.abs(M_expanded_i - M_expanded_j).sum(dim=3)
        
        # Apply negative exponential and sum
        closeness = torch.exp(-distances)
        minibatch_features = closeness.sum(dim=1) - 1  # Subtract 1 to exclude self
        
        # Concatenate with original features
        output = torch.cat([x, minibatch_features], dim=1)
        return output



class MLP(nn.Module):
    def __init__(self, input_size, output_size=2, hidden1_units=128, hidden2_units=32, dropout_rate=0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, hidden1_units),
            nn.BatchNorm1d(hidden1_units),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden1_units, hidden2_units),
            nn.BatchNorm1d(hidden2_units),
            nn.ReLU(),
 
            nn.Linear(hidden2_units, output_size)
        )
    
    def forward(self, x):
        return self.layers(x)
    

# class SimpleMLP(nn.Module):
#     def __init__(self, input_size, hidden_units=128, output_size=2):
#         super().__init__()
#         self.fc1 = nn.Linear(input_size, hidden_units)
#         self.relu = nn.LeakyReLU()
#         self.fc2 = nn.Linear(hidden_units, output_size)

#     def forward(self, x):
#         x = self.relu(self.fc1(x))
#         return self.fc2(x)


class CNNLSTM(nn.Module):
    def __init__(self, n_channels=30, n_timesteps=102, n_outputs=2, cnn_dropout=0.15, fc_dropout=0.3):
        super(CNNLSTM, self).__init__()
        
        # --- 1. CNN Block (Feature Extraction) ---
        # Input: (Batch, 30, 102)
        self.cnn = nn.Sequential(
            # Layer 1
            nn.Conv1d(in_channels=n_channels, out_channels=32, kernel_size=21, padding=10),
            nn.BatchNorm1d(32),
            nn.ELU(), 
            nn.MaxPool1d(kernel_size=2), # Downsample time: 102 -> 51
            nn.Dropout(cnn_dropout), 
            
            # Layer 2
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=2), # Downsample time: 51 -> 25
            nn.Dropout(cnn_dropout),
        )
        
        # --- 2. LSTM Block (Temporal Dynamics) ---
        # Input to LSTM will be (Batch, Time_Steps=25, Features=64)
        self.lstm = nn.LSTM(
            input_size=64, 
            hidden_size=32, 
            num_layers=1, 
            batch_first=True,
            dropout=0.0 
        )
        
        # --- 3. Classifier Head ---
        self.fc = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(fc_dropout),
            nn.Linear(16, n_outputs)
        )

    def forward(self, x):
        # x shape: (Batch, Channels, Time) -> (B, 30, 102)
        cnn_out = self.cnn(x) # Output: (B, 64, 25)
        lstm_in = cnn_out.permute(0, 2, 1) # -> (B, 25, 64)
        _, (hn, _) = self.lstm(lstm_in) # hn shape: (num_layers, Batch, Hidden) -> (1, B, 64)
        last_hidden = hn[-1] # -> (B, 64)
        logits = self.fc(last_hidden)

        return logits
    


class fNIRSNet(nn.Module):
    def __init__(self, C=30, n_classes=2, n_timesteps=102, dropout_rate=0.2):
        super(fNIRSNet, self).__init__()
        
       
        # 1. Temporal Convolution
        # Kernel length 10 covers significant temporal context (adjust based on sampling rate)
        self.temporal = nn.Sequential(nn.Conv2d(1, 8, kernel_size=(1, 15), padding=(0, 7), bias=False), nn.InstanceNorm2d(8))
        
        # 2. Spatial Convolution (Depthwise)
        # We learn filters for the 30 channels separately for each of the 8 temporal features
        self.spatial = nn.Sequential(nn.Conv2d(8, 16, kernel_size=(C, 1), groups=8, bias=False),
                                     nn.InstanceNorm2d(16),
                                     nn.ELU(),
                                     nn.AvgPool2d((1, 2)),
                                     nn.Dropout(dropout_rate))
        
        # 3. Separable Convolution (Mixes temporal and spatial info efficiently)
        self.seperable = nn.Sequential(nn.Conv2d(16, 16, kernel_size=(1, 15), padding=(0, 7), groups=16, bias=False), # Depthwise
                                       nn.Conv2d(16, 16, kernel_size=(1, 1)), # Pointwise
                                       nn.InstanceNorm2d(16),
                                       nn.ELU(),
                                       nn.AvgPool2d((1, 4)),
                                       nn.Dropout(dropout_rate))
        
        # 4. Classification
        self.flatten = nn.Flatten()
        
        flatten_dim = 16 * ((n_timesteps // 2) // 4)  # Adjust based on pooling operations 
        
        self.fc = nn.Sequential(
            nn.Linear(flatten_dim, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes)
        )

    def forward(self, x):
        # Layer 1: Temporal 
        x = self.temporal(x)
        # Layer 2: Spatial
        x = self.spatial(x)
        # Layer 3: Separable
        x = self.seperable(x)
        # Classification        
        x = self.flatten(x)
        x = self.fc(x)
        return x