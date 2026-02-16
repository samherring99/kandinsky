"""
Configuration for tri-modal CLIP training.
Small Kaggle dataset config → swap to VGG-Sound+ later.
"""

from dataclasses import dataclass
import torch


@dataclass
class Config:
    # Model
    text_model: str = "distilbert-base-multilingual-cased"
    transformer_embed_dim: int = 768
    embed_dim: int = 512
    max_text_len: int = 64

    # Audio
    audio_sample_rate: int = 16000
    audio_max_len_sec: float = 10.0  # max audio clip length in seconds
    n_mels: int = 128
    audio_encoder_type: str = "mel_cnn"  # "mel_cnn" for now, "snac" later

    # Training
    batch_size: int = 16  # small for Kaggle dataset
    num_epochs: int = 10
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    grad_clip: float = 1.0

    # Data
    data_dir: str = "data/kaggle"
    dataset: str = "kaggle"  # "kaggle" or "vggsound_plus"

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Logging
    log_every: int = 10
    save_every: int = 1  # save checkpoint every N epochs
    checkpoint_dir: str = "checkpoints"

    @property
    def audio_max_samples(self) -> int:
        return int(self.audio_sample_rate * self.audio_max_len_sec)

