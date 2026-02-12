"""
Dataset creation / inspection script for Kandinsky.

Builds the ImageAudioTextDataset and prints shapes + stats.
Can also save the preprocessed dataset to disk to avoid re-encoding SNAC every run.

Usage:
    python create_dataset.py --audio-path ./audio
    python create_dataset.py --audio-path ./audio --save-to ./cached_dataset.pt
"""

import argparse
import torch
from model import ImageAudioTextDataset, AudioTokenizer


def main():
    parser = argparse.ArgumentParser(description="Build and inspect the Kandinsky dataset")
    parser.add_argument("--audio-path", type=str, required=True, help="Path to .wav files")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-audio-codes", type=int, default=540)
    parser.add_argument("--save-to", type=str, default=None, help="Save preprocessed dataset to .pt file")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    dataset = ImageAudioTextDataset(
        audio_path=args.audio_path,
        image_size=args.image_size,
        max_audio_codes=args.max_audio_codes,
        max_samples=args.max_samples,
        device=args.device,
    )

    print(f"\nDataset size: {len(dataset)} triplets")

    # Inspect first sample
    image, audio_codes, text = dataset[0]
    print(f"\nSample 0:")
    print(f"  Image shape:  {image.shape}  (dtype={image.dtype})")
    print(f"  Audio codes:  {audio_codes.shape}  (dtype={audio_codes.dtype})")
    print(f"  Audio range:  [{audio_codes.min().item()}, {audio_codes.max().item()}]")
    print(f"  Caption:      {text}")

    # Stats across dataset
    pad_code = ImageAudioTextDataset.AUDIO_PAD_CODE
    non_pad_counts = []
    for i in range(len(dataset)):
        _, ac, _ = dataset[i]
        non_pad = (ac != pad_code).sum().item()
        non_pad_counts.append(non_pad)

    print(f"\nAudio code stats (out of {args.max_audio_codes} max):")
    print(f"  Min non-pad codes: {min(non_pad_counts)}")
    print(f"  Max non-pad codes: {max(non_pad_counts)}")
    print(f"  Mean non-pad codes: {sum(non_pad_counts) / len(non_pad_counts):.1f}")

    # Optionally save to disk
    if args.save_to:
        torch.save(dataset.triples, args.save_to)
        print(f"\nSaved preprocessed dataset to {args.save_to}")


if __name__ == "__main__":
    main()

