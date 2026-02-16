"""
Dataset loaders for tri-modal (image, text, audio) data.
Currently supports: Kaggle Multimodal Media Quality Dataset.
TODO: Add VGG-Sound+ loader for cluster training.
"""

import os
import csv
import glob
import random
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from torchvision import transforms
from PIL import Image


class KaggleMultimodalDataset(Dataset):
    """
    Loads the Kaggle Multimodal Media Content Quality Dataset.
    
    Expected structure under data_dir:
      data/kaggle/
        multimodal_text_dataset.csv    ← text + metadata
        Audio/                         ← audio files  
        Images/                        ← image directories
    
    Since the dataset has 1200 text entries, 110 audio files, and ~17k images
    across 45 directories, we create synthetic triples by:
    1. Using each text entry as anchor
    2. Pairing with a random audio from the audio pool
    3. Pairing with a random image from the image pool
    
    For contrastive learning this is fine — alignment comes from the loss,
    not from pre-existing semantic matching. The key is that each index
    returns a *consistent* triple within an epoch.
    """

    def __init__(self, data_dir: str, split: str = "train",
                 audio_max_samples: int = 160000,
                 audio_sample_rate: int = 16000,
                 train_ratio: float = 0.85,
                 seed: int = 42):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.audio_max_samples = audio_max_samples
        self.target_sr = audio_sample_rate

        # Image transforms
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Load text entries
        self.texts = self._load_texts()

        # Collect audio files
        audio_dir = self.data_dir / "Audio"
        self.audio_files = sorted(glob.glob(str(audio_dir / "**" / "*.*"), recursive=True))
        self.audio_files = [f for f in self.audio_files
                            if f.lower().endswith(('.wav', '.mp3', '.flac', '.ogg', '.m4a'))]

        # Collect image files
        images_dir = self.data_dir / "Images"
        self.image_files = sorted(glob.glob(str(images_dir / "**" / "*.*"), recursive=True))
        self.image_files = [f for f in self.image_files
                            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]

        print(f"Found {len(self.texts)} text entries, "
              f"{len(self.audio_files)} audio files, "
              f"{len(self.image_files)} image files")

        # Train/val split
        rng = random.Random(seed)
        indices = list(range(len(self.texts)))
        rng.shuffle(indices)
        split_idx = int(len(indices) * train_ratio)

        if split == "train":
            self.indices = indices[:split_idx]
        else:
            self.indices = indices[split_idx:]

        # Create deterministic audio/image assignments per index
        self.rng = random.Random(seed + (0 if split == "train" else 1))

        print(f"Split '{split}': {len(self.indices)} samples")

    def _load_texts(self) -> list:
        """Load text entries from CSV."""
        csv_path = self.data_dir / "multimodal_text_dataset.csv"
        if not csv_path.exists():
            # Try to find any CSV
            csvs = list(self.data_dir.glob("*.csv"))
            if csvs:
                csv_path = csvs[0]
            else:
                raise FileNotFoundError(f"No CSV found in {self.data_dir}")

        texts = []
        with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Try common column names for text content
                text = (row.get("text") or row.get("Text") or
                        row.get("content") or row.get("Content") or
                        row.get("caption") or row.get("Caption") or
                        row.get("description") or "")
                if text.strip():
                    texts.append(text.strip())
        
        if not texts:
            # Fallback: just grab the first string column
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for v in row.values():
                        if isinstance(v, str) and len(v) > 10:
                            texts.append(v.strip())
                            break

        return texts

    def _load_audio(self, audio_path: str) -> torch.Tensor:
        """Load and preprocess audio to fixed length."""
        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception:
            # Return silence on error
            return torch.zeros(self.audio_max_samples)

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)

        # Resample if needed
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(sr, self.target_sr)
            waveform = resampler(waveform)

        # Pad or truncate to fixed length
        if waveform.shape[0] > self.audio_max_samples:
            waveform = waveform[:self.audio_max_samples]
        elif waveform.shape[0] < self.audio_max_samples:
            pad_len = self.audio_max_samples - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))

        return waveform

    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess image."""
        try:
            image = Image.open(image_path).convert("RGB")
            return self.image_transform(image)
        except Exception:
            # Return black image on error
            return torch.zeros(3, 224, 224)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]

        # Text
        text = self.texts[real_idx]

        # Deterministic but varied audio/image pairing
        audio_idx = real_idx % len(self.audio_files)
        image_idx = real_idx % len(self.image_files)

        audio = self._load_audio(self.audio_files[audio_idx])
        image = self._load_image(self.image_files[image_idx])

        return {
            "image": image,
            "text": text,
            "audio": audio,
        }


class VGGSoundPlusDataset(Dataset):
    """
    Placeholder for VGG-Sound+ dataset loader.
    Will be implemented when scaling to cluster training.
    
    VGG-Sound+ provides true aligned (image, text, audio) triples:
    - 200K entries from YouTube videos
    - Images: keyframes extracted from video
    - Audio: 10-second clips
    - Text: captions from BLIP-2 / templates
    """

    def __init__(self, data_dir: str, split: str = "train", **kwargs):
        raise NotImplementedError(
            "VGG-Sound+ loader not yet implemented. "
            "Download from https://ieee-dataport.org/documents/vggsoundplus "
            "and implement this class for cluster training."
        )


def build_dataloader(config, split: str = "train") -> DataLoader:
    """Factory function to create the right dataloader."""
    if config.dataset == "kaggle":
        dataset = KaggleMultimodalDataset(
            data_dir=config.data_dir,
            split=split,
            audio_max_samples=config.audio_max_samples,
            audio_sample_rate=config.audio_sample_rate,
        )
    elif config.dataset == "vggsound_plus":
        dataset = VGGSoundPlusDataset(
            data_dir=config.data_dir,
            split=split,
        )
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=(split == "train"),
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )

