import torch
import torch.nn as nn
import math

from . import config


class CycleEncoder(nn.Module):
    def __init__(self, in_channels=None, d_cycle=None):
        super().__init__()
        if in_channels is None:
            in_channels = config.N_TS_CHANNELS
        if d_cycle is None:
            d_cycle = config.D_CYCLE

        channels = config.CYCLE_ENC_CHANNELS
        kernels  = config.CYCLE_ENC_KERNELS
        strides  = config.CYCLE_ENC_STRIDES

        layers = []
        ch_in = in_channels
        for ch_out, k, s in zip(channels, kernels, strides):
            layers.extend([
                nn.Conv1d(ch_in, ch_out, kernel_size=k, stride=s, padding=k // 2),
                nn.BatchNorm1d(ch_out),
                nn.ReLU(),
            ])
            ch_in = ch_out

        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(channels[-1], d_cycle)

    def forward(self, x):
        h = self.conv(x)
        h = self.pool(h)
        h = h.squeeze(-1)
        return self.proj(h)


class PatchEmbedding(nn.Module):
    def __init__(self, n_features, patch_len, patch_stride, d_model):
        super().__init__()
        self.patch_len    = patch_len
        self.patch_stride = patch_stride
        self.projection   = nn.Linear(patch_len * n_features, d_model)

    def forward(self, x):
        B, L, F = x.shape
        patches = []
        for start in range(0, L - self.patch_len + 1, self.patch_stride):
            patch = x[:, start:start + self.patch_len, :]
            patch = patch.reshape(B, -1)
            patches.append(patch)
        patches = torch.stack(patches, dim=1)
        return self.projection(patches)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class DynamicsTransition(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, z, u):
        zu    = torch.cat([z, u], dim=-1)
        delta = self.net(zu)
        return z + delta


class BatteryWorldModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.use_cycle_encoder = config.USE_CYCLE_ENCODER

        if self.use_cycle_encoder:
            self.cycle_encoder = CycleEncoder(
                in_channels = config.N_TS_CHANNELS,
                d_cycle     = config.D_CYCLE,
            )

        self.patch_embedding = PatchEmbedding(
            n_features   = config.N_FEATURES,
            patch_len    = config.PATCH_LEN,
            patch_stride = config.PATCH_STRIDE,
            d_model      = config.D_MODEL,
        )

        self.pos_encoding = PositionalEncoding(
            d_model = config.D_MODEL,
            dropout = config.DROPOUT,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = config.D_MODEL,
            nhead           = config.N_HEADS,
            dim_feedforward = config.D_FF,
            dropout         = config.DROPOUT,
            batch_first     = True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = config.N_LAYERS,
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.dynamics = DynamicsTransition(d_model=config.D_MODEL)

        self.head_current = nn.Sequential(
            nn.Linear(config.D_MODEL, config.D_MODEL // 2),
            nn.ReLU(),
            nn.Linear(config.D_MODEL // 2, 1),
        )

    def forward(self, x_raw, x_summary):
        B = x_summary.shape[0]

        if self.use_cycle_encoder:
            W, T, C = x_raw.shape[1], x_raw.shape[2], x_raw.shape[3]
            # the weights depend on this exact layout, do not reorder
            x_flat = x_raw.reshape(B * W, C, T)
            cycle_emb = self.cycle_encoder(x_flat)
            cycle_emb = cycle_emb.reshape(B, W, -1)
        else:
            cycle_emb = x_summary

        patches = self.patch_embedding(cycle_emb)
        patches = self.pos_encoding(patches)
        encoded = self.transformer(patches)
        z_k = self.pool(
            encoded.transpose(1, 2)
        ).squeeze(-1)

        y_current = self.head_current(z_k).squeeze(-1)

        u_k = x_summary[:, -1, 1:2]

        z = self.dynamics(z_k, u_k)
        future_sohs = []
        for _ in range(config.PRED_HORIZON):
            soh_h = self.head_current(z).squeeze(-1)
            future_sohs.append(soh_h)
            z = self.dynamics(z, u_k)

        y_future = torch.stack(future_sohs, dim=1)
        z_next   = self.dynamics(z_k, u_k)

        return {
            "y_current": y_current,
            "y_future":  y_future,
            "latent":    z_k,
            "z_next":    z_next,
        }
