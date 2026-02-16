"""
Training script for tri-modal CLIP model.
Usage: python train.py [--epochs N] [--batch-size N] [--lr F]
"""

import os
import argparse
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from config import Config
from encoders import VisionEncoder, TextEncoder, AudioEncoder
from losses import trimodal_loss, compute_retrieval_metrics
from dataset import build_dataloader


class TrimodalCLIP(torch.nn.Module):
    """Tri-modal CLIP model wrapping all three encoders."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.vision_encoder = VisionEncoder(config.embed_dim)
        self.text_encoder = TextEncoder(
            config.text_model, config.transformer_embed_dim, config.embed_dim
        )
        self.audio_encoder = AudioEncoder(
            config.embed_dim,
            n_mels=config.n_mels,
            sample_rate=config.audio_sample_rate,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.text_model)

        # Learnable temperature
        self.log_temperature = torch.nn.Parameter(torch.tensor(0.07).log())

    @property
    def temperature(self):
        return self.log_temperature.exp().clamp(min=0.01, max=100.0)

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(
            texts,
            max_length=self.config.max_text_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(next(self.parameters()).device)
        return self.text_encoder(tokens["input_ids"], tokens["attention_mask"])

    def forward(self, images, texts, audio):
        image_embed = self.vision_encoder(images)
        text_embed = self.encode_text(texts)
        audio_embed = self.audio_encoder(audio)
        return image_embed, text_embed, audio_embed


def train_one_epoch(model, dataloader, optimizer, config, epoch):
    model.train()
    total_loss = 0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        images = batch["image"].to(config.device)
        texts = batch["text"]  # list of strings
        audio = batch["audio"].to(config.device)

        image_embed, text_embed, audio_embed = model(images, texts, audio)

        loss_dict = trimodal_loss(
            image_embed, text_embed, audio_embed,
            temperature=model.temperature,
        )
        loss = loss_dict["loss"]

        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % config.log_every == 0 or batch_idx == 0:
            print(
                f"  [Epoch {epoch+1}] Batch {batch_idx+1}/{len(dataloader)} | "
                f"Loss: {loss.item():.4f} | "
                f"IT: {loss_dict['loss_image_text'].item():.4f} | "
                f"IA: {loss_dict['loss_image_audio'].item():.4f} | "
                f"TA: {loss_dict['loss_text_audio'].item():.4f} | "
                f"τ: {model.temperature.item():.4f}"
            )

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(model, dataloader, config):
    model.eval()
    all_image_embeds = []
    all_text_embeds = []
    all_audio_embeds = []

    for batch in dataloader:
        images = batch["image"].to(config.device)
        texts = batch["text"]
        audio = batch["audio"].to(config.device)

        image_embed, text_embed, audio_embed = model(images, texts, audio)
        all_image_embeds.append(image_embed)
        all_text_embeds.append(text_embed)
        all_audio_embeds.append(audio_embed)

    image_embeds = torch.cat(all_image_embeds)
    text_embeds = torch.cat(all_text_embeds)
    audio_embeds = torch.cat(all_audio_embeds)

    # Loss
    loss_dict = trimodal_loss(image_embeds, text_embeds, audio_embeds,
                              temperature=model.temperature)

    # Retrieval metrics
    metrics = {}
    metrics.update(compute_retrieval_metrics(image_embeds, text_embeds, "img", "txt"))
    metrics.update(compute_retrieval_metrics(image_embeds, audio_embeds, "img", "aud"))
    metrics.update(compute_retrieval_metrics(text_embeds, audio_embeds, "txt", "aud"))

    return loss_dict, metrics


def main():
    parser = argparse.ArgumentParser(description="Train tri-modal CLIP")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint")
    args = parser.parse_args()

    config = Config()
    if args.epochs:
        config.num_epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.lr = args.lr
    if args.data_dir:
        config.data_dir = args.data_dir

    print(f"=" * 60)
    print(f"Tri-Modal CLIP Training")
    print(f"=" * 60)
    print(f"Device: {config.device}")
    print(f"Dataset: {config.dataset} ({config.data_dir})")
    print(f"Batch size: {config.batch_size}")
    print(f"Epochs: {config.num_epochs}")
    print(f"LR: {config.lr}")
    print(f"Embed dim: {config.embed_dim}")
    print(f"=" * 60)

    # Data
    print("\nLoading data...")
    train_loader = build_dataloader(config, split="train")
    val_loader = build_dataloader(config, split="val")

    # Model
    print("Building model...")
    model = TrimodalCLIP(config).to(config.device)

    # Only optimize projection layers + audio CNN + temperature
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in trainable_params)
    print(f"Total params: {total_params:,} | Trainable: {trainable_count:,} "
          f"({100*trainable_count/total_params:.1f}%)")

    optimizer = torch.optim.AdamW(trainable_params, lr=config.lr,
                                   weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.num_epochs, eta_min=config.lr * 0.01
    )

    # Resume from checkpoint
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=config.device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    # Training loop
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(start_epoch, config.num_epochs):
        t0 = time.time()

        train_loss = train_one_epoch(model, train_loader, optimizer, config, epoch)
        val_loss_dict, val_metrics = validate(model, val_loader, config)
        scheduler.step()

        elapsed = time.time() - t0
        val_loss = val_loss_dict["loss"].item()

        print(f"\n{'─' * 60}")
        print(f"Epoch {epoch+1}/{config.num_epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Time: {elapsed:.1f}s")
        print(f"Val Retrieval Metrics:")
        for k, v in val_metrics.items():
            print(f"  {k}: {v:.4f}")
        print(f"{'─' * 60}\n")

        # Save checkpoint
        if (epoch + 1) % config.save_every == 0 or val_loss < best_val_loss:
            ckpt_path = os.path.join(config.checkpoint_dir, f"epoch_{epoch+1}.pt")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_metrics": val_metrics,
                "config": config,
            }, ckpt_path)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = os.path.join(config.checkpoint_dir, "best.pt")
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "val_loss": val_loss,
                    "val_metrics": val_metrics,
                    "config": config,
                }, best_path)
                print(f"  ★ New best model saved (val_loss={val_loss:.4f})")

    print("\n🎉 Training complete!")
    print(f"Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()

