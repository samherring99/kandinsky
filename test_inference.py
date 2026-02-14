"""
Kandinsky Multimodal Transformer — Inference Test
==================================================
Loads a trained checkpoint and runs inference across different modality
combinations: reconstruction (all→all) and cross-modal generation
(image→text, audio→text, text→image, image→audio, etc.).

Modes:
    all            Feed all 3 modalities, check reconstruction (original behavior)
    image_to_text  Feed real image + blank text/audio → generate text
    audio_to_text  Feed real audio + blank text/image → generate text
    text_to_image  Feed real text + blank image/audio → generate image patches
    text_to_audio  Feed real text + blank image/audio → generate audio codes
    image_to_audio Feed real image + blank text/audio → generate audio codes
    audio_to_image Feed real audio + blank text/image → generate image patches

Usage:
    # Reconstruction (original behavior)
    python test_inference.py --checkpoint checkpoints/epoch_50.pt --audio-path ./audio

    # Cross-modal: image → text
    python test_inference.py --checkpoint checkpoints/epoch_50.pt --audio-path ./audio --mode image_to_text

    # Cross-modal: audio → text
    python test_inference.py --checkpoint checkpoints/epoch_50.pt --audio-path ./audio --mode audio_to_text

    # Run ALL modes at once
    python test_inference.py --checkpoint checkpoints/epoch_50.pt --audio-path ./audio --mode all_modes

    # Decode generated audio to .wav
    python test_inference.py --checkpoint checkpoints/epoch_50.pt --audio-path ./audio --mode text_to_audio --decode-audio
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


# All supported cross-modal modes
CROSS_MODAL_MODES = [
    "image_to_text",
    "audio_to_text",
    "text_to_image",
    "text_to_audio",
    "image_to_audio",
    "audio_to_image",
]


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


def make_blank_inputs(config, text_length: int = 10, device: str = "cpu"):
    """Create blank/masked inputs for modalities we want to generate.

    - Blank text: all PAD (eos) tokens — the model should fill these in
    - Blank image: zeros — the model should reconstruct from cross-attention
    - Blank audio: all PAD codes (4096) — the model should predict real codes
    """
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    blank_text_ids = torch.full(
        (1, text_length), tokenizer.eos_token_id, dtype=torch.long, device=device
    )
    blank_image = torch.zeros(
        1, 3, config.image_size, config.image_size, dtype=torch.float, device=device
    )
    blank_audio = torch.full(
        (1, config.max_audio_codes),
        ImageAudioTextDataset.AUDIO_PAD_CODE,
        dtype=torch.long,
        device=device,
    )

    return blank_text_ids, blank_image, blank_audio


def run_cross_modal_inference(
    model,
    config,
    image: torch.Tensor,
    audio_codes: torch.Tensor,
    text: str,
    mode: str,
    device: str = "cpu",
):
    """Run cross-modal inference: provide one modality, generate another.

    Modes:
        image_to_text:  real image  → predict text
        audio_to_text:  real audio  → predict text
        text_to_image:  real text   → predict image
        text_to_audio:  real text   → predict audio
        image_to_audio: real image  → predict audio
        audio_to_image: real audio  → predict image
    """
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Encode real text
    encoded = tokenizer(
        [text], return_tensors="pt", padding=True, truncation=True, max_length=128
    )
    real_text_ids = encoded.input_ids.to(device)
    real_image = image.unsqueeze(0).float().to(device)
    real_audio = audio_codes.unsqueeze(0).long().to(device)

    # Get blank inputs
    blank_text_ids, blank_image, blank_audio = make_blank_inputs(
        config, text_length=real_text_ids.shape[1], device=device
    )

    # Select which inputs to use based on mode
    source, target = mode.split("_to_")

    if source == "image":
        input_ids = blank_text_ids
        images = real_image
        audio = blank_audio
    elif source == "audio":
        input_ids = blank_text_ids
        images = blank_image
        audio = real_audio
    elif source == "text":
        input_ids = real_text_ids
        images = blank_image
        audio = blank_audio
    else:
        raise ValueError(f"Unknown source modality: {source}")

    with torch.no_grad():
        text_logits, image_preds, audio_logits = model(input_ids, images, audio)

    # Compute target-side metrics
    results = {
        "mode": mode,
        "source": source,
        "target": target,
        "text_logits": text_logits,
        "image_preds": image_preds,
        "audio_logits": audio_logits,
        "real_text_ids": real_text_ids,
        "real_image": real_image,
        "real_audio": real_audio,
    }

    # Compute loss against the REAL target
    if target == "text":
        results["target_loss"] = torch.nn.functional.cross_entropy(
            text_logits.reshape(-1, text_logits.size(-1)),
            real_text_ids.reshape(-1),
        ).item()
    elif target == "image":
        patch_targets = images_to_patch_targets(real_image, config.patch_size).to(device)
        results["target_loss"] = torch.nn.functional.mse_loss(
            image_preds, patch_targets
        ).item()
    elif target == "audio":
        results["target_loss"] = torch.nn.functional.cross_entropy(
            audio_logits.reshape(-1, audio_logits.size(-1)),
            real_audio.reshape(-1),
            ignore_index=ImageAudioTextDataset.AUDIO_PAD_CODE,
        ).item()

    return results


def run_reconstruction_inference(
    model,
    config,
    image: torch.Tensor,
    audio_codes: torch.Tensor,
    text: str,
    device: str = "cpu",
):
    """Run a forward pass with all modalities (reconstruction mode)."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    images = image.unsqueeze(0).float().to(device)
    audio = audio_codes.unsqueeze(0).long().to(device)
    encoded = tokenizer(
        [text], return_tensors="pt", padding=True, truncation=True, max_length=128
    )
    input_ids = encoded.input_ids.to(device)

    with torch.no_grad():
        text_logits, image_preds, audio_logits = model(input_ids, images, audio)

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
        "mode": "all",
        "text_logits": text_logits,
        "image_preds": image_preds,
        "audio_logits": audio_logits,
        "text_loss": text_loss.item(),
        "image_loss": image_loss.item(),
        "audio_loss": audio_loss.item(),
        "total_loss": text_loss.item() + image_loss.item() + audio_loss.item(),
        "input_ids": input_ids,
    }


def print_reconstruction_results(results, text, config):
    """Print analysis for reconstruction mode (all → all)."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    print("\n" + "=" * 60)
    print("RECONSTRUCTION (all → all)")
    print("=" * 60)

    print(f"\n📊 Losses:")
    print(f"  Total:  {results['total_loss']:.4f}")
    print(f"  Text:   {results['text_loss']:.4f}")
    print(f"  Image:  {results['image_loss']:.4f}")
    print(f"  Audio:  {results['audio_loss']:.4f}")

    text_logits = results["text_logits"]
    predicted_ids = text_logits.argmax(dim=-1).squeeze(0)
    predicted_text = tokenizer.decode(predicted_ids, skip_special_tokens=True)
    input_ids = results["input_ids"].squeeze(0)
    correct = (predicted_ids[: len(input_ids)] == input_ids).float().mean()

    print(f"\n📝 Text:")
    print(f'  Input:     "{text}"')
    print(f'  Predicted: "{predicted_text}"')
    print(f"  Token accuracy: {correct.item() * 100:.1f}%")

    print(f"\n🖼️  Image:  MSE = {results['image_loss']:.4f}")
    print(f"\n🔊 Audio:  CE = {results['audio_loss']:.4f}")

    return text_logits.argmax(dim=-1).squeeze(0), results["audio_logits"].argmax(dim=-1).squeeze(0)


def print_cross_modal_results(results, text, config):
    """Print analysis for cross-modal generation."""
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    source = results["source"]
    target = results["target"]
    mode = results["mode"]

    emoji = {"text": "📝", "image": "🖼️ ", "audio": "🔊"}

    print("\n" + "=" * 60)
    print(f"CROSS-MODAL: {emoji[source]} {source.upper()} → {emoji[target]} {target.upper()}")
    print("=" * 60)

    loss_name = "CE" if target != "image" else "MSE"
    print(f"\n📊 Target loss ({loss_name}): {results['target_loss']:.4f}")

    if target == "text":
        text_logits = results["text_logits"]
        predicted_ids = text_logits.argmax(dim=-1).squeeze(0)
        predicted_text = tokenizer.decode(predicted_ids, skip_special_tokens=True)
        real_ids = results["real_text_ids"].squeeze(0)
        correct = (predicted_ids[: len(real_ids)] == real_ids).float().mean()

        print(f'\n  Ground truth: "{text}"')
        print(f'  Generated:    "{predicted_text}"')
        print(f"  Token accuracy: {correct.item() * 100:.1f}%")

    elif target == "image":
        image_preds = results["image_preds"]
        print(f"\n  Predicted patches shape: {list(image_preds.shape)}")
        print(f"  Pixel value range: [{image_preds.min():.3f}, {image_preds.max():.3f}]")

    elif target == "audio":
        audio_logits = results["audio_logits"]
        predicted_codes = audio_logits.argmax(dim=-1).squeeze(0)
        valid_mask = results["real_audio"].squeeze(0) != ImageAudioTextDataset.AUDIO_PAD_CODE
        valid_preds = predicted_codes[valid_mask]
        valid_real = results["real_audio"].squeeze(0)[valid_mask]
        code_accuracy = (valid_preds == valid_real).float().mean()

        print(f"\n  Predicted codes: {predicted_codes.shape[0]}")
        unique_codes = predicted_codes.unique().shape[0]
        print(f"  Unique codes: {unique_codes} / {config.snac_vocab_size}")
        print(f"  Code accuracy (vs real): {code_accuracy.item() * 100:.1f}%")
        return predicted_codes

    return None


def decode_audio_output(predicted_codes, audio_tokenizer, output_path="output_audio.wav"):
    """Decode predicted SNAC codes back to audio."""
    valid = predicted_codes[predicted_codes < AudioTokenizer.CODEBOOK_SIZE]
    print(f"\n🎵 Audio decoding:")
    print(f"  Valid (non-pad) codes: {valid.shape[0]}")

    divisor = 2 ** AudioTokenizer.NUM_LEVELS - 1  # 15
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
        print(f"  ⚠️  Decode failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Test Kandinsky model inference")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/epoch_50.pt",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--audio-path",
        type=str,
        default="./audio",
        help="Path to audio .wav files",
    )
    parser.add_argument(
        "--sample-index",
        type=int,
        default=0,
        help="Which sample to run inference on",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all_modes",
        choices=["all", "all_modes"] + CROSS_MODAL_MODES,
        help=(
            "Inference mode: 'all' = reconstruction, "
            "'all_modes' = run reconstruction + all cross-modal, "
            "or a specific cross-modal like 'image_to_text'"
        ),
    )
    parser.add_argument(
        "--decode-audio",
        action="store_true",
        help="Decode predicted audio codes to .wav (for audio-generating modes)",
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

    # Determine which modes to run
    if args.mode == "all_modes":
        modes_to_run = ["all"] + CROSS_MODAL_MODES
    else:
        modes_to_run = [args.mode]

    print(f"\n🚀 Running modes: {', '.join(modes_to_run)}")
    print(f"📋 Sample {args.sample_index}: \"{text}\"")

    for mode in modes_to_run:
        if mode == "all":
            # Reconstruction
            results = run_reconstruction_inference(
                model, config, image, audio_codes, text, args.device
            )
            print_reconstruction_results(results, text, config)
        else:
            # Cross-modal
            results = run_cross_modal_inference(
                model, config, image, audio_codes, text, mode, args.device
            )
            predicted_codes = print_cross_modal_results(results, text, config)

            # Decode audio if requested and this mode generates audio
            if args.decode_audio and mode.endswith("_to_audio") and predicted_codes is not None:
                output_name = f"output_{mode}_sample{args.sample_index}.wav"
                decode_audio_output(predicted_codes, audio_tokenizer, output_name)

    print("\n" + "=" * 60)
    print("🎉 Inference test complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

