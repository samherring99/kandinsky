"""
Tri-modal encoders: Vision, Text, Audio → shared embedding space.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from transformers import AutoModel
import torchaudio


class Projection(nn.Module):
    """Projects encoder features into shared embedding space."""

    def __init__(self, d_in: int, d_out: int, p: float = 0.5):
        super().__init__()
        self.linear1 = nn.Linear(d_in, d_out, bias=False)
        self.linear2 = nn.Linear(d_out, d_out, bias=False)
        self.layer_norm = nn.LayerNorm(d_out)
        self.drop = nn.Dropout(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embed1 = self.linear1(x)
        embed2 = self.drop(self.linear2(F.gelu(embed1)))
        return self.layer_norm(embed1 + embed2)


class VisionEncoder(nn.Module):
    """ResNet34 backbone → projection to shared space."""

    def __init__(self, d_out: int):
        super().__init__()
        base = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        d_in = base.fc.in_features
        base.fc = nn.Identity()
        self.base = base
        self.projection = Projection(d_in, d_out)

        # Freeze backbone
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.base(x)
        projected = self.projection(features)
        return F.normalize(projected, dim=-1)


class TextEncoder(nn.Module):
    """DistilBERT backbone → projection to shared space."""

    def __init__(self, model_name: str, d_transformer: int, d_out: int):
        super().__init__()
        self.base = AutoModel.from_pretrained(model_name)
        self.projection = Projection(d_transformer, d_out)

        # Freeze backbone
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.base(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token
        cls_out = out.last_hidden_state[:, 0, :]
        projected = self.projection(cls_out)
        return F.normalize(projected, dim=-1)


class AudioEncoder(nn.Module):
    """
    Mel-spectrogram CNN encoder → projection to shared space.
    Simple and effective for the small Kaggle experiment.
    Can swap to SNAC/HuBERT/AST for VGG-Sound+ later.
    """

    def __init__(self, d_out: int, n_mels: int = 128, sample_rate: int = 16000):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=1024,
            hop_length=512,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

        # Simple CNN over mel spectrograms
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.projection = Projection(256, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: raw waveform (B, T) or (B, 1, T)
        """
        if x.dim() == 3:
            x = x.squeeze(1)  # (B, T)

        # Compute mel spectrogram
        mel = self.mel_spec(x)  # (B, n_mels, time)
        mel = self.amplitude_to_db(mel)
        mel = mel.unsqueeze(1)  # (B, 1, n_mels, time) — treat as 1-channel image

        # CNN feature extraction
        features = self.cnn(mel)  # (B, 256, 1, 1)
        features = features.squeeze(-1).squeeze(-1)  # (B, 256)

        projected = self.projection(features)
        return F.normalize(projected, dim=-1)

