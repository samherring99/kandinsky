"""
Kandinsky Multimodal Transformer
================================
An anything-to-anything transformer trained on Pokemon image-audio-text triplets.

Architecture:
    Input sequence: [TEXT_TOKENS | IMAGE_PATCHES | AUDIO_CODES]
    Each modality embedded independently → GPT2 transformer → per-modality output heads.

Losses:
    - Text:  CrossEntropy (reconstruct input token IDs)
    - Image: MSE (reconstruct patch pixel values)
    - Audio: CrossEntropy (predict discrete SNAC codebook indices)

Usage:
    python model.py --audio-path ./audio --epochs 100 --device cuda
"""

import argparse
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import torchvision.transforms.functional as TF
from torchvision.transforms import Resize

import torchaudio
from tqdm import tqdm

from datasets import load_dataset
from snac import SNAC
from transformers import GPT2Model, GPT2Config, AutoTokenizer


# ---------------------------------------------------------------------------
# Audio Tokenizer (SNAC wrapper)
# ---------------------------------------------------------------------------

class AudioTokenizer:
    """Wraps SNAC 32kHz for encoding/decoding audio to discrete codes.

    SNAC produces 4 VQ levels with codebook size 4096 each:
        Level 0 (coarsest): ~12 codes/sec
        Level 1:            ~24 codes/sec
        Level 2:            ~48 codes/sec
        Level 3 (finest):   ~96 codes/sec
        Total flattened:   ~180 codes/sec

    Codes are INTEGER indices in [0, 4095].
    """

    CODEBOOK_SIZE = 4096
    NUM_LEVELS = 4
    CODES_PER_SECOND = 180  # approximate total flat codes per second

    def __init__(self, device="cpu"):
        self.device = device
        self.model = SNAC.from_pretrained("hubertsiuzdak/snac_32khz").eval().to(device)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """Encode audio waveform to flattened SNAC codes.

        Args:
            audio: (batch, channels, samples) at 32kHz

        Returns:
            (batch, total_codes) integer tensor of codebook indices
        """
        with torch.inference_mode():
            codes = self.model.encode(audio.to(self.device))
        # codes: list of 4 tensors [(B, n), (B, 2n), (B, 4n), (B, 8n)]
        flat = torch.cat(codes, dim=-1)  # (B, 15n)
        return flat.cpu()

    def decode(self, flat_codes: torch.Tensor) -> torch.Tensor:
        """Decode flattened SNAC codes back to audio waveform."""
        total = flat_codes.shape[-1]
        divisor = 2 ** self.NUM_LEVELS - 1  # 15

        if total % divisor != 0:
            raise ValueError(
                f"Total codes {total} not divisible by {divisor}. "
                f"Trim or pad to a multiple of {divisor}."
            )

        k = total // divisor
        splits = [k * (2 ** i) for i in range(self.NUM_LEVELS)]
        codes = list(torch.split(flat_codes.to(self.device), splits, dim=-1))

        audio_hat = self.model.decode(codes)
        return audio_hat.cpu()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class ImageAudioTextDataset(Dataset):
    """Pokemon image-audio-text triplet dataset.

    - Images: reach-vb/pokemon-blip-captions (HuggingFace)
    - Audio:  Pokemon cry .wav files → SNAC discrete codes
    - Text:   BLIP captions
    """

    # Padding code for audio sequences shorter than max_audio_codes.
    # Uses index=CODEBOOK_SIZE (4096), which is outside the valid codebook [0, 4095].
    # The audio embedding table has size CODEBOOK_SIZE+1 to accommodate this.
    AUDIO_PAD_CODE = AudioTokenizer.CODEBOOK_SIZE  # 4096

    def __init__(
        self,
        audio_path: str,
        image_size: int = 128,
        max_audio_codes: int = 540,
        max_samples: Optional[int] = None,
        device: str = "cpu",
    ):
        self.audio_path = Path(audio_path)
        self.image_size = image_size
        self.max_audio_codes = max_audio_codes

        self.image_data = load_dataset("reach-vb/pokemon-blip-captions")
        self.resize = Resize((image_size, image_size))
        self.audio_tokenizer = AudioTokenizer(device=device)

        self.triples = self._build_triples(max_samples)

    def _build_triples(self, max_samples: Optional[int]) -> List[Dict]:
        image_dataset = self.image_data["train"]
        audio_files = sorted(self.audio_path.glob("*.wav"))

        n = min(len(image_dataset), len(audio_files))
        if max_samples:
            n = min(n, max_samples)

        triples = []
        for i in tqdm(range(n), desc="Building dataset"):
            # --- Audio ---
            waveform, sr = torchaudio.load(str(audio_files[i]))

            # Resample to 32kHz if needed
            if sr != 32000:
                waveform = torchaudio.transforms.Resample(sr, 32000)(waveform)

            # Ensure mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            # Encode raw audio to SNAC codes (no raw-audio padding needed!)
            audio_codes = self.audio_tokenizer.encode(waveform.unsqueeze(0))  # (1, total_codes)
            audio_codes = audio_codes.squeeze(0)  # (total_codes,)

            # Pad or truncate codes to fixed length
            if audio_codes.shape[0] > self.max_audio_codes:
                audio_codes = audio_codes[: self.max_audio_codes]
            elif audio_codes.shape[0] < self.max_audio_codes:
                pad = torch.full(
                    (self.max_audio_codes - audio_codes.shape[0],),
                    self.AUDIO_PAD_CODE,
                    dtype=audio_codes.dtype,
                )
                audio_codes = torch.cat([audio_codes, pad])

            # --- Image ---
            img = image_dataset[i]["image"]
            img_tensor = TF.to_tensor(img)
            if img_tensor.shape[0] == 4:  # RGBA → RGB
                img_tensor = img_tensor[:3]
            elif img_tensor.shape[0] == 1:  # Grayscale → RGB
                img_tensor = img_tensor.repeat(3, 1, 1)
            img_tensor = self.resize(img_tensor)

            triples.append(
                {
                    "image": img_tensor,        # (3, H, W) float
                    "audio_codes": audio_codes,  # (max_audio_codes,) long
                    "text": image_dataset[i]["text"],
                }
            )

        print(f"Built {len(triples)} triplets")
        return triples

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, idx):
        item = self.triples[idx]
        return item["image"], item["audio_codes"], item["text"]


# ---------------------------------------------------------------------------
# Model Components
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """Patchify image and project each patch to embedding dim.

    For image_size=128, patch_size=16: produces 8×8 = 64 image tokens.
    Each token represents a 16×16×3 = 768-dim patch.
    """

    def __init__(self, image_size=128, patch_size=16, in_channels=3, embed_dim=192):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_dim = in_channels * patch_size * patch_size
        self.projection = nn.Linear(self.patch_dim, embed_dim)

    def forward(self, x):
        """(B, 3, H, W) → (B, num_patches, embed_dim)"""
        B, C, H, W = x.shape
        p = self.patch_size

        # Reshape into patches
        x = x.unfold(2, p, p).unfold(3, p, p)         # (B, C, H//p, W//p, p, p)
        x = x.contiguous().view(B, C, -1, p, p)        # (B, C, num_patches, p, p)
        x = x.permute(0, 2, 1, 3, 4)                   # (B, num_patches, C, p, p)
        x = x.contiguous().view(B, -1, self.patch_dim)  # (B, num_patches, C*p*p)

        return self.projection(x)


class MultimodalTransformer(nn.Module):
    """Multimodal GPT2-based transformer for text-image-audio.

    Sequence layout: [TEXT_TOKENS | IMAGE_PATCHES | AUDIO_CODES]
    - Text:  nn.Embedding(vocab_size, H)         → CrossEntropy head
    - Image: PatchEmbedding (64 tokens for 128px) → MSE head (reconstruct patches)
    - Audio: nn.Embedding(4097, H)                → CrossEntropy head (predict SNAC codes)

    BUG FIXES over original:
    - Audio codes were fed as floats through nn.Linear → now discrete nn.Embedding
    - AudioEmbeddingLoss threw away its own projection → now proper CrossEntropy
    - Image was compressed to 1 token → now 64 patch tokens
    - All heads were applied to all positions → now per-modality slicing
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # --- Embeddings ---
        self.text_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)

        self.patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            in_channels=3,
            embed_dim=config.hidden_size,
        )
        self.num_image_tokens = (config.image_size // config.patch_size) ** 2

        # +1 for the PAD code at index 4096
        self.audio_embeddings = nn.Embedding(
            config.snac_vocab_size + 1, config.hidden_size, padding_idx=config.snac_vocab_size
        )

        # Modality type embeddings: 0=text, 1=image, 2=audio
        self.modality_embeddings = nn.Embedding(3, config.hidden_size)

        # --- Transformer backbone ---
        self.transformer = GPT2Model(config)

        # --- Output heads (per-modality) ---
        self.text_head = nn.Linear(config.hidden_size, config.vocab_size)

        self.image_head = nn.Linear(
            config.hidden_size,
            3 * config.patch_size * config.patch_size,  # predict patch pixels
        )

        # Predict SNAC codebook indices (classification over 4096 codes)
        self.audio_head = nn.Linear(config.hidden_size, config.snac_vocab_size)

    def forward(self, input_ids, images, audio_codes, attention_mask=None):
        """
        Args:
            input_ids:   (B, T_text)   text token IDs
            images:      (B, 3, H, W)  image tensors
            audio_codes: (B, T_audio)  SNAC code IDs (long, 0-4095, pad=4096)

        Returns:
            text_logits:  (B, T_text, vocab_size)
            image_preds:  (B, num_patches, patch_dim)
            audio_logits: (B, T_audio, snac_vocab_size)
        """
        B = input_ids.shape[0]
        device = input_ids.device

        # Embed each modality
        text_emb = self.text_embeddings(input_ids)     # (B, T_text, H)
        image_emb = self.patch_embed(images)            # (B, num_patches, H)
        audio_emb = self.audio_embeddings(audio_codes)  # (B, T_audio, H)

        T_text = text_emb.shape[1]
        T_image = image_emb.shape[1]
        T_audio = audio_emb.shape[1]
        T_total = T_text + T_image + T_audio

        assert T_total <= self.config.n_positions, (
            f"Total sequence length {T_total} exceeds max {self.config.n_positions}. "
            f"Text={T_text}, Image={T_image}, Audio={T_audio}"
        )

        # Concatenate: [text | image | audio]
        embeddings = torch.cat([text_emb, image_emb, audio_emb], dim=1)

        # Add modality type embeddings
        modality_ids = torch.cat(
            [
                torch.zeros(B, T_text, dtype=torch.long, device=device),
                torch.ones(B, T_image, dtype=torch.long, device=device),
                torch.full((B, T_audio), 2, dtype=torch.long, device=device),
            ],
            dim=1,
        )
        embeddings = embeddings + self.modality_embeddings(modality_ids)

        # Attention mask
        if attention_mask is None:
            attention_mask = torch.ones(B, T_total, device=device)

        # Transformer
        outputs = self.transformer(inputs_embeds=embeddings, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # (B, T_total, H)

        # Apply heads only to their modality's positions
        text_hidden = hidden[:, :T_text, :]
        image_hidden = hidden[:, T_text : T_text + T_image, :]
        audio_hidden = hidden[:, T_text + T_image :, :]

        text_logits = self.text_head(text_hidden)    # (B, T_text, vocab_size)
        image_preds = self.image_head(image_hidden)  # (B, num_patches, patch_dim)
        audio_logits = self.audio_head(audio_hidden)  # (B, T_audio, 4096)

        return text_logits, image_preds, audio_logits


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def images_to_patch_targets(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert images to flattened patch targets for MSE loss.

    (B, 3, H, W) → (B, num_patches, 3*patch_size*patch_size)
    """
    B, C, H, W = images.shape
    p = patch_size
    x = images.unfold(2, p, p).unfold(3, p, p)
    x = x.contiguous().view(B, C, -1, p, p)
    x = x.permute(0, 2, 1, 3, 4)
    x = x.contiguous().view(B, -1, C * p * p)
    return x


def build_config(
    hidden_size: int = 192,
    n_head: int = 6,
    n_layer: int = 6,
    image_size: int = 128,
    patch_size: int = 16,
    max_audio_codes: int = 540,
) -> GPT2Config:
    """Build GPT2Config with multimodal extensions."""
    config = GPT2Config(
        vocab_size=50257,  # GPT2 tokenizer vocab
        n_positions=1024,
        n_embd=hidden_size,
        n_head=n_head,
        n_layer=n_layer,
        n_inner=hidden_size * 4,
    )
    # Custom attributes for our model
    config.hidden_size = hidden_size
    config.image_size = image_size
    config.patch_size = patch_size
    config.snac_vocab_size = AudioTokenizer.CODEBOOK_SIZE  # 4096
    config.max_audio_codes = max_audio_codes
    return config


# ---------------------------------------------------------------------------
# Masked Modality Training
# ---------------------------------------------------------------------------

# Modality indices
MOD_TEXT = 0
MOD_IMAGE = 1
MOD_AUDIO = 2
ALL_MODALITIES = [MOD_TEXT, MOD_IMAGE, MOD_AUDIO]


def mask_modalities(
    input_ids: torch.Tensor,
    images: torch.Tensor,
    audio_codes: torch.Tensor,
    mask_prob: float,
    pad_token_id: int,
    audio_pad_code: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[List[int]]]:
    """Randomly mask modalities per sample in a batch.

    For each sample, with probability `mask_prob`, we blank out 1 or 2
    modalities (chosen at random). This forces the model to learn cross-modal
    generation — e.g., reconstruct text from just image + audio.

    The remaining modality provides the "source" signal. At least 1 modality
    is always kept as input context.

    Masking strategies per sample:
        - 50% chance: mask 1 modality  (keep 2 as context)
        - 50% chance: mask 2 modalities (keep 1 as context)

    Args:
        input_ids:   (B, T_text) text token IDs
        images:      (B, 3, H, W) image tensors
        audio_codes: (B, T_audio) SNAC code IDs
        mask_prob:   probability of applying masking for each sample
        pad_token_id: token ID to fill blanked text (e.g., eos_token_id)
        audio_pad_code: code to fill blanked audio (4096)

    Returns:
        masked_input_ids, masked_images, masked_audio_codes, masks_applied
        masks_applied: list of lists — which modalities were masked per sample
    """
    B = input_ids.shape[0]
    masked_input_ids = input_ids.clone()
    masked_images = images.clone()
    masked_audio_codes = audio_codes.clone()
    masks_applied = []

    for i in range(B):
        if random.random() < mask_prob:
            # Decide how many to mask: 1 or 2
            num_to_mask = random.choice([1, 2])
            to_mask = random.sample(ALL_MODALITIES, num_to_mask)

            if MOD_TEXT in to_mask:
                masked_input_ids[i] = pad_token_id
            if MOD_IMAGE in to_mask:
                masked_images[i] = 0.0
            if MOD_AUDIO in to_mask:
                masked_audio_codes[i] = audio_pad_code

            masks_applied.append(to_mask)
        else:
            masks_applied.append([])  # no masking — reconstruction mode

    return masked_input_ids, masked_images, masked_audio_codes, masks_applied


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(
    audio_path: str,
    epochs: int = 100,
    batch_size: int = 4,
    lr: float = 1e-4,
    hidden_size: int = 192,
    image_size: int = 128,
    patch_size: int = 16,
    max_audio_codes: int = 540,
    max_samples: Optional[int] = None,
    save_every: int = 10,
    mask_prob: float = 0.0,
    device: str = "cpu",
):
    """Main training loop.

    Args:
        mask_prob: Probability of masking modalities per sample (0.0 = no masking,
            pure reconstruction; 0.5 = 50% of samples get random masking; 1.0 =
            always mask). When masking is applied, 1-2 random modalities are blanked
            and the model must generate them from the remaining modality/modalities.
            This enables any-to-any cross-modal generation.
    """

    # --- Config ---
    config = build_config(
        hidden_size=hidden_size,
        image_size=image_size,
        patch_size=patch_size,
        max_audio_codes=max_audio_codes,
    )

    num_image_tokens = (image_size // patch_size) ** 2
    print(f"Config: hidden={hidden_size}, heads={config.n_head}, layers={config.n_layer}")
    print(f"Image: {image_size}x{image_size}, patch={patch_size}, tokens={num_image_tokens}")
    print(f"Audio: max {max_audio_codes} SNAC codes, vocab={config.snac_vocab_size}")
    if mask_prob > 0:
        print(f"🎭 Masked modality training ENABLED (mask_prob={mask_prob})")
    else:
        print(f"Masked modality training disabled (reconstruction only)")

    # --- Dataset ---
    dataset = ImageAudioTextDataset(
        audio_path=audio_path,
        image_size=image_size,
        max_audio_codes=max_audio_codes,
        max_samples=max_samples,
        device=device,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # --- Model ---
    model = MultimodalTransformer(config).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # --- Losses ---
    text_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    image_loss_fn = nn.MSELoss()
    audio_loss_fn = nn.CrossEntropyLoss(
        ignore_index=ImageAudioTextDataset.AUDIO_PAD_CODE
    )

    # --- Optimizer ---
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # --- Training loop ---
    model.train()
    Path("checkpoints").mkdir(exist_ok=True)

    # Track masking statistics
    mask_stats = {"total": 0, "masked": 0, "text_masked": 0, "image_masked": 0, "audio_masked": 0}

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_text_loss = 0.0
        epoch_image_loss = 0.0
        epoch_audio_loss = 0.0
        n_batches = 0

        for batch in tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}"):
            images, audio_codes, texts = batch
            images = images.float().to(device)
            audio_codes = audio_codes.long().to(device)

            # Tokenize text
            encoded = tokenizer(
                list(texts),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
            )
            input_ids = encoded.input_ids.to(device)

            # --- Apply modality masking ---
            if mask_prob > 0:
                input_ids_masked, images_masked, audio_codes_masked, masks = mask_modalities(
                    input_ids, images, audio_codes,
                    mask_prob=mask_prob,
                    pad_token_id=tokenizer.eos_token_id,
                    audio_pad_code=ImageAudioTextDataset.AUDIO_PAD_CODE,
                )
                # Update stats
                for m in masks:
                    mask_stats["total"] += 1
                    if m:
                        mask_stats["masked"] += 1
                    if MOD_TEXT in m:
                        mask_stats["text_masked"] += 1
                    if MOD_IMAGE in m:
                        mask_stats["image_masked"] += 1
                    if MOD_AUDIO in m:
                        mask_stats["audio_masked"] += 1
            else:
                input_ids_masked = input_ids
                images_masked = images
                audio_codes_masked = audio_codes

            optimizer.zero_grad()

            # Forward with (potentially masked) inputs
            text_logits, image_preds, audio_logits = model(
                input_ids_masked, images_masked, audio_codes_masked
            )

            # --- Losses are computed against ORIGINAL (unmasked) targets ---
            # This is the key insight: the model receives masked inputs but must
            # reconstruct the REAL targets, forcing cross-modal generation.

            # Text loss (predict original token IDs)
            text_loss = text_loss_fn(
                text_logits.reshape(-1, text_logits.size(-1)),
                input_ids.reshape(-1),  # original targets
            )

            # Image loss (reconstruct original patches)
            patch_targets = images_to_patch_targets(images, patch_size).to(device)  # original targets
            image_loss = image_loss_fn(image_preds, patch_targets)

            # Audio loss (predict original SNAC codes)
            audio_loss = audio_loss_fn(
                audio_logits.reshape(-1, audio_logits.size(-1)),
                audio_codes.reshape(-1),  # original targets
            )

            # Combined loss
            loss = text_loss + image_loss + audio_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            epoch_text_loss += text_loss.item()
            epoch_image_loss += image_loss.item()
            epoch_audio_loss += audio_loss.item()
            n_batches += 1

        # Per-epoch logging
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {epoch_loss / n_batches:.4f} | "
            f"Text: {epoch_text_loss / n_batches:.4f} | "
            f"Image: {epoch_image_loss / n_batches:.4f} | "
            f"Audio: {epoch_audio_loss / n_batches:.4f}"
        )

        # Save checkpoint
        if (epoch + 1) % save_every == 0:
            ckpt_path = f"checkpoints/epoch_{epoch + 1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "mask_prob": mask_prob,
                },
                ckpt_path,
            )
            print(f"  → Saved checkpoint: {ckpt_path}")

    # Print masking summary
    if mask_prob > 0 and mask_stats["total"] > 0:
        total = mask_stats["total"]
        print(f"\n🎭 Masking summary:")
        print(f"  Samples seen: {total}")
        print(f"  Masked: {mask_stats['masked']} ({100*mask_stats['masked']/total:.1f}%)")
        print(f"  Text masked:  {mask_stats['text_masked']} ({100*mask_stats['text_masked']/total:.1f}%)")
        print(f"  Image masked: {mask_stats['image_masked']} ({100*mask_stats['image_masked']/total:.1f}%)")
        print(f"  Audio masked: {mask_stats['audio_masked']} ({100*mask_stats['audio_masked']/total:.1f}%)")

    print("Training complete!")
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Kandinsky multimodal model")
    parser.add_argument(
        "--audio-path", type=str, required=True, help="Path to directory of .wav files"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--max-audio-codes", type=int, default=540)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument(
        "--mask-prob",
        type=float,
        default=0.0,
        help=(
            "Probability of masking modalities per sample (0.0=off, 0.5=recommended). "
            "Enables any-to-any cross-modal generation by randomly blanking 1-2 "
            "modalities during training."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    train(
        audio_path=args.audio_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden_size=args.hidden_size,
        image_size=args.image_size,
        patch_size=args.patch_size,
        max_audio_codes=args.max_audio_codes,
        max_samples=args.max_samples,
        save_every=args.save_every,
        mask_prob=args.mask_prob,
        device=args.device,
    )





