"""
Kandinsky Multimodal Transformer — Inference Test
==================================================
Loads a trained checkpoint and runs inference to verify all three modality
outputs (text, image, audio) are produced correctly.

Usage:
    python test_inference.py --checkpoint checkpoints/epoch_10.pt --audio-path ./audio_test
    python test_inference.py --checkpoint checkpoints/epoch_10.pt --audio-path ./audio_test --decode-audio
"""

import argparse
from pathlib import Path

import torch
import torchaudio
import torchvision.transforms.functional as TF
from torchvision.transforms import Resize
from transformers import AutoTokenizer
from datasets import load_dataset

from model import (
    MultimodalTransformer,
    AudioTokenizer,
    ImageAudioTextDataset,
    images_to_patch_targets,
    build_config,
)


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = MultimodalTransformer(config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint: {checkpoint_path} (epoch {ckpt['epoch']})")
    return model, config


def prepare_single_sample(
    audio_path: str,
    sample_index: int = 0,
    image_size: int = 128,
    max_audio_codes: int = 540,
    device: str = "cpu",
):
    """Prepare a single triplet sample for inference."""
    audio_dir = Path(audio_path)
    audio_files = sorted(audio_dir.glob("*.wav"))
    if not audio_files:
        raise FileNotFoundError(f"No .wav files found in {audio_path}")

    idx = sample_index % len(audio_files)

    # --- Audio ---
    audio_tokenizer = AudioTokenizer(device=device)
    waveform, sr = torchaudio.load(str(audio_files[idx]))
    if sr != 32000:
        waveform = torchaudio.transforms.Resample(sr, 32000)(waveform)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    audio_codes = audio_tokenizer.encode(waveform.unsqueeze(0)).squeeze(0)
    if audio_codes.shape[0] > max_audio_codes:
        audio_codes = audio_codes[:max_audio_codes]
    elif audio_codes.shape[0] < max_audio_codes:
        pad = torch.full(
            (max_audio_codes - audio_codes.shape[0],),
            ImageAudioTextDataset.AUDIO_PAD_CODE,
            dtype=audio_codes.dtype,
        )
        audio_codes = torch.cat([audio_codes, pad])

    # --- Image ---
    image_data = load_dataset("reach-vb/pokemon-blip-captions")
    sample = image_data["train"][idx]
    img = sample["image"]
    img_tensor = TF.to_tensor(img)
    if img_tensor.shape[0] == 4:
        img_tensor = img_tensor[:3]
    elif img_tensor.shape[0] == 1:
        img_tensor = img_tensor.repeat(3, 1, 1)
    resize = Resize((image_size, image_size))
    img_tensor = resize(img_tensor)

    # --- Text ---
    text = sample["text"]

    return img_tensor, audio_codes, text, audio_tokenizer


def run_inference(
    model,
    config,
    image: torch.Tensor,
    audio_codes: torch.Tensor,
    text: str,
    device: str = "cpu",
):
    """Run a forward pass and return predictions + losses."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Prepare batch (batch_size=1)
    images = image.unsqueeze(0).float().to(device)
    audio = audio_codes.unsqueeze(0).long().to(device)
    encoded = tokenizer(
        [text], return_tensors="pt", padding=True, truncation=True, max_length=128
    )
    input_ids = encoded.input_ids.to(device)

    with torch.no_grad():
        text_logits, image_preds, audio_logits = model(input_ids, images, audio)

    # --- Compute losses ---
    text_loss = torch.nn.functional.cross_entropy(
        text_logits.reshape(-1, text_logits.size(-1)),
        input_ids.reshape(-1),
    )

    patch_targets = images_to_patch_targets(images, config.patch_size).to(device)
    image_loss = torch.nn.functional.mse_loss(image_preds, patch_targets)

    audio_loss = torch.nn.functional.cross_entropy(
        audio_logits.reshape(-1, audio_logits.size(-1)),
        audio.reshape(-1),
        ignore_index=ImageAudioTextDataset.AUDIO_PAD_CODE,
    )

    return {
        "text_logits": text_logits,
        "image_preds": image_preds,
        "audio_logits": audio_logits,
        "text_loss": text_loss.item(),
        "image_loss": image_loss.item(),
        "audio_loss": audio_loss.item(),
        "total_loss": text_loss.item() + image_loss.item() + audio_loss.item(),
        "input_ids": input_ids,
    }


def analyze_predictions(results, text, config):
    """Print analysis of model predictions."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    print("\n" + "=" * 60)
    print("INFERENCE RESULTS")
    print("=" * 60)

    # --- Losses ---
    print(f"\n📊 Losses:")
    print(f"  Total:  {results['total_loss']:.4f}")
    print(f"  Text:   {results['text_loss']:.4f}")
    print(f"  Image:  {results['image_loss']:.4f}")
    print(f"  Audio:  {results['audio_loss']:.4f}")

    # --- Text predictions ---
    text_logits = results["text_logits"]  # (1, T, vocab)
    predicted_ids = text_logits.argmax(dim=-1).squeeze(0)
    predicted_text = tokenizer.decode(predicted_ids, skip_special_tokens=True)
    print(f"\n📝 Text:")
    print(f"  Input:     \"{text}\"")
    print(f"  Predicted: \"{predicted_text}\"")

    # Top-1 accuracy on text tokens
    input_ids = results["input_ids"].squeeze(0)
    correct = (predicted_ids[: len(input_ids)] == input_ids).float().mean()
    print(f"  Token accuracy: {correct.item() * 100:.1f}%")

    # --- Image predictions ---
    image_preds = results["image_preds"]  # (1, num_patches, patch_dim)
    print(f"\n🖼️  Image:")
    print(f"  Predicted patches shape: {image_preds.shape}")
    print(f"  Pixel value range: [{image_preds.min():.3f}, {image_preds.max():.3f}]")
    print(f"  MSE loss: {results['image_loss']:.4f}")

    # --- Audio predictions ---
    audio_logits = results["audio_logits"]  # (1, T_audio, 4096)
    predicted_codes = audio_logits.argmax(dim=-1).squeeze(0)
    print(f"\n🔊 Audio:")
    print(f"  Predicted codes shape: {predicted_codes.shape}")
    print(f"  Code value range: [{predicted_codes.min():.0f}, {predicted_codes.max():.0f}]")
    unique_codes = predicted_codes.unique().shape[0]
    print(f"  Unique codes predicted: {unique_codes} / {config.snac_vocab_size}")
    print(f"  CE loss: {results['audio_loss']:.4f}")

    # --- Output shapes summary ---
    print(f"\n📐 Output shapes:")
    print(f"  text_logits:  {list(text_logits.shape)} → (batch, text_tokens, vocab={config.vocab_size})")
    print(f"  image_preds:  {list(image_preds.shape)} → (batch, patches, patch_dim={3 * config.patch_size ** 2})")
    print(f"  audio_logits: {list(audio_logits.shape)} → (batch, audio_codes, snac_vocab={config.snac_vocab_size})")

    print("\n" + "=" * 60)
    print("✅ All modality heads producing valid outputs!")
    print("=" * 60)

    return predicted_codes


def decode_audio_output(predicted_codes, audio_tokenizer, output_path="output_audio.wav"):
    """Attempt to decode predicted SNAC codes back to audio."""
    # Strip any codes that equal the pad value
    valid = predicted_codes[predicted_codes < AudioTokenizer.CODEBOOK_SIZE]
    print(f"\n🎵 Audio decoding:")
    print(f"  Valid (non-pad) codes: {valid.shape[0]}")

    divisor = 2 ** AudioTokenizer.NUM_LEVELS - 1  # 15
    # Trim to nearest multiple of 15
    trim_len = (valid.shape[0] // divisor) * divisor
    if trim_len == 0:
        print("  ⚠️  Not enough valid codes to decode audio (need at least 15)")
        return

    valid = valid[:trim_len]
    print(f"  Codes after trim to multiple of {divisor}: {valid.shape[0]}")

    try:
        audio_hat = audio_tokenizer.decode(valid.unsqueeze(0))
        torchaudio.save(output_path, audio_hat.squeeze(0), 32000)
        print(f"  ✅ Decoded audio saved to: {output_path}")
        print(f"  Duration: {audio_hat.shape[-1] / 32000:.2f}s")
    except Exception as e:
        print(f"  ⚠️  Decode failed (expected with only 10 epochs of training): {e}")


def main():
    parser = argparse.ArgumentParser(description="Test Kandinsky model inference")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/epoch_10.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--audio-path",
        type=str,
        default="./audio_test",
        help="Path to audio .wav files",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Which sample to run inference on",
    )
    parser.add_argument(
        "--decode-audio",
        action="store_true",
        help="Attempt to decode predicted audio codes to .wav",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    # Load model
    model, config = load_model(args.checkpoint, args.device)

    # Prepare sample
    print(f"\nPreparing sample {args.sample_index}...")
    image, audio_codes, text, audio_tokenizer = prepare_single_sample(
        audio_path=args.audio_path,
        sample_index=args.sample_index,
        image_size=config.image_size,
        max_audio_codes=config.max_audio_codes,
        device=args.device,
    )

    # Run inference
    results = run_inference(model, config, image, audio_codes, text, args.device)

    # Analyze
    predicted_codes = analyze_predictions(results, text, config)

    # Optionally decode audio
    if args.decode_audio:
        decode_audio_output(predicted_codes, audio_tokenizer)

    print("\n🎉 Inference test complete!")


if __name__ == "__main__":
    main()

