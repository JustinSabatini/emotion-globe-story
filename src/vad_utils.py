from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

REQUIRED_COLUMNS = ("emotion", "valence", "arousal", "dominance")
VAD_COLUMNS = ["valence", "arousal", "dominance"]
VMF_COLUMNS = ["vmf_mu_valence", "vmf_mu_arousal", "vmf_mu_dominance"]


class SVAE(torch.nn.Module):
    def __init__(self, input_dim: int = 3, latent_dim: int = 2) -> None:
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 8),
            torch.nn.ReLU(),
        )
        self.mu_layer = torch.nn.Linear(8, latent_dim)
        self.logvar_layer = torch.nn.Linear(8, latent_dim)
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(latent_dim, 8),
            torch.nn.ReLU(),
            torch.nn.Linear(8, input_dim),
        )
        self.supervised_head = torch.nn.Linear(latent_dim, 1)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x)
        return self.mu_layer(hidden), self.logvar_layer(hidden)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        intensity = self.supervised_head(z)
        return recon, mu, logvar, intensity


@dataclass
class DecodedStep:
    source_emotion: str
    target_emotion: str
    step_index: int
    valence: float
    arousal: float
    dominance: float
    decoded_emotion: str


def load_vad_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df


def load_vad_pairs(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = ["source_emotion", "target_emotion", *VMF_COLUMNS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required pair columns: {missing}")
    return df


def add_intensity(df: pd.DataFrame) -> pd.DataFrame:
    vad = df[VAD_COLUMNS].to_numpy(dtype=float)
    intensity = np.linalg.norm(vad, axis=1)
    return df.assign(intensity=intensity)


def build_cluster_centers(
    df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 7,
) -> pd.DataFrame:
    vad = df[VAD_COLUMNS].to_numpy(dtype=float)
    model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=random_state)
    model.fit(vad)
    centers = pd.DataFrame(
        model.cluster_centers_,
        columns=VAD_COLUMNS,
    )
    centers["cluster"] = [f"cluster-{idx + 1}" for idx in centers.index]
    return centers


def train_svae(
    df: pd.DataFrame,
    latent_dim: int = 2,
    epochs: int = 350,
    learning_rate: float = 0.01,
    random_state: int = 7,
) -> tuple[SVAE, pd.DataFrame]:
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    vad = df[VAD_COLUMNS].to_numpy(dtype=np.float32)
    tensor_vad = torch.from_numpy(vad)

    if "intensity" not in df.columns:
        df = add_intensity(df)
    intensity = torch.from_numpy(df["intensity"].to_numpy(dtype=np.float32)).unsqueeze(1)

    model = SVAE(input_dim=vad.shape[1], latent_dim=latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    mse = torch.nn.MSELoss()

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        recon, mu, logvar, pred_intensity = model(tensor_vad)
        recon_loss = mse(recon, tensor_vad)
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        supervised_loss = mse(pred_intensity, intensity)
        loss = recon_loss + kld + supervised_loss
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(tensor_vad)

    encoded = df.copy()
    for idx in range(latent_dim):
        encoded[f"svae_{idx + 1}"] = mu[:, idx].numpy()
    return model, encoded


def encode_vad_with_svae(
    df: pd.DataFrame,
    latent_dim: int = 2,
    epochs: int = 350,
    learning_rate: float = 0.01,
    random_state: int = 7,
) -> pd.DataFrame:
    _, encoded = train_svae(
        df,
        latent_dim=latent_dim,
        epochs=epochs,
        learning_rate=learning_rate,
        random_state=random_state,
    )
    return encoded


def _nearest_emotion(vad_vector: np.ndarray, reference_df: pd.DataFrame) -> str:
    reference_vad = reference_df[VAD_COLUMNS].to_numpy(dtype=float)
    dists = np.linalg.norm(reference_vad - vad_vector, axis=1)
    idx = int(np.argmin(dists))
    return str(reference_df.iloc[idx]["emotion"])


def decode_vmf_guided_path(
    model: SVAE,
    vad_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    steps_per_pair: int = 6,
    kappa: float = 8.0,
) -> pd.DataFrame:
    # Higher kappa => stronger alignment to the pair direction.
    directional_weight = kappa / (kappa + 1.0)
    emotion_to_vad = vad_df.set_index("emotion")[VAD_COLUMNS]

    decoded_steps: list[DecodedStep] = []
    for pair in pairs_df.itertuples(index=False):
        source = str(pair.source_emotion)
        target = str(pair.target_emotion)
        if source not in emotion_to_vad.index:
            continue

        source_vad = emotion_to_vad.loc[source].to_numpy(dtype=np.float32)
        vmf_mu = np.array([
            float(pair.vmf_mu_valence),
            float(pair.vmf_mu_arousal),
            float(pair.vmf_mu_dominance),
        ], dtype=np.float32)

        for step_idx, step_scale in enumerate(np.linspace(0.0, 0.65, steps_per_pair), start=1):
            moved = source_vad + directional_weight * step_scale * vmf_mu
            moved = np.clip(moved, 0.0, 1.0)

            x_tensor = torch.from_numpy(moved.reshape(1, -1)).to(dtype=torch.float32)
            with torch.no_grad():
                mu, _ = model.encode(x_tensor)
                decoded = model.decode(mu).numpy().reshape(-1)
            decoded = np.clip(decoded, 0.0, 1.0)

            decoded_emotion = _nearest_emotion(decoded, vad_df)
            decoded_steps.append(
                DecodedStep(
                    source_emotion=source,
                    target_emotion=target,
                    step_index=step_idx,
                    valence=float(decoded[0]),
                    arousal=float(decoded[1]),
                    dominance=float(decoded[2]),
                    decoded_emotion=decoded_emotion,
                )
            )

    return pd.DataFrame([step.__dict__ for step in decoded_steps])
