"""
Tests for the Kandinsky multimodal transformer.

Validates model architecture, forward/backward pass, and loss computation
using dummy data (no audio files needed).

Usage:
    python test_model.py
"""

import torch
import torch.nn as nn
from model import (
    MultimodalTransformer,
    PatchEmbedding,
    AudioTokenizer,
    ImageAudioTextDataset,
    build_config,
    images_to_patch_targets,
)


def test_patch_embedding():
    """PatchEmbedding should convert (B, 3, 128, 128) → (B, 64, hidden)."""
    pe = PatchEmbedding(image_size=128, patch_size=16, embed_dim=192)
    x = torch.randn(2, 3, 128, 128)
    out = pe(x)
    assert out.shape == (2, 64, 192), f"Expected (2, 64, 192), got {out.shape}"
    print("✅ PatchEmbedding: (2, 3, 128, 128) → (2, 64, 192)")


def test_patch_targets():
    """images_to_patch_targets should produce matching shapes."""
    images = torch.randn(2, 3, 128, 128)
    targets = images_to_patch_targets(images, patch_size=16)
    assert targets.shape == (2, 64, 768), f"Expected (2, 64, 768), got {targets.shape}"
    print("✅ Patch targets: (2, 3, 128, 128) → (2, 64, 768)")


def test_forward_pass():
    """Model forward pass should produce correctly shaped outputs."""
    config = build_config(hidden_size=192, n_head=6, n_layer=2)
    model = MultimodalTransformer(config)

    B = 2
    T_text = 20
    T_audio = 540

    input_ids = torch.randint(0, 50257, (B, T_text))
    images = torch.randn(B, 3, 128, 128)
    audio_codes = torch.randint(0, 4096, (B, T_audio))

    text_logits, image_preds, audio_logits = model(input_ids, images, audio_codes)

    expected_image_tokens = 64  # (128/16)^2
    assert text_logits.shape == (B, T_text, 50257), f"Text: {text_logits.shape}"
    assert image_preds.shape == (B, expected_image_tokens, 768), f"Image: {image_preds.shape}"
    assert audio_logits.shape == (B, T_audio, 4096), f"Audio: {audio_logits.shape}"

    print(f"✅ Forward pass shapes correct:")
    print(f"   Text:  {text_logits.shape}")
    print(f"   Image: {image_preds.shape}")
    print(f"   Audio: {audio_logits.shape}")


def test_forward_with_padding():
    """Forward pass works when audio codes contain PAD tokens (4096)."""
    config = build_config(hidden_size=192, n_head=6, n_layer=2)
    model = MultimodalTransformer(config)

    B = 2
    input_ids = torch.randint(0, 50257, (B, 10))
    images = torch.randn(B, 3, 128, 128)

    # Some real codes, some padding
    audio_codes = torch.randint(0, 4096, (B, 540))
    audio_codes[:, 200:] = 4096  # pad everything after position 200

    text_logits, image_preds, audio_logits = model(input_ids, images, audio_codes)
    assert audio_logits.shape == (B, 540, 4096)
    print("✅ Forward pass with padded audio codes works")


def test_backward_pass():
    """Full forward + backward pass should complete without errors."""
    config = build_config(hidden_size=192, n_head=6, n_layer=2)
    model = MultimodalTransformer(config)

    B = 2
    T_text = 15
    T_audio = 540

    input_ids = torch.randint(0, 50257, (B, T_text))
    images = torch.randn(B, 3, 128, 128)
    audio_codes = torch.randint(0, 4096, (B, T_audio))

    # Forward
    text_logits, image_preds, audio_logits = model(input_ids, images, audio_codes)

    # Compute losses
    text_loss = nn.CrossEntropyLoss()(
        text_logits.reshape(-1, text_logits.size(-1)),
        input_ids.reshape(-1),
    )

    patch_targets = images_to_patch_targets(images, patch_size=16)
    image_loss = nn.MSELoss()(image_preds, patch_targets)

    audio_loss = nn.CrossEntropyLoss(ignore_index=4096)(
        audio_logits.reshape(-1, audio_logits.size(-1)),
        audio_codes.reshape(-1),
    )

    loss = text_loss + image_loss + audio_loss
    loss.backward()

    # Check gradients exist
    has_grad = sum(1 for p in model.parameters() if p.grad is not None)
    total = sum(1 for p in model.parameters())
    print(f"✅ Backward pass complete. {has_grad}/{total} params have gradients")
    print(f"   Text loss:  {text_loss.item():.4f}")
    print(f"   Image loss: {image_loss.item():.4f}")
    print(f"   Audio loss: {audio_loss.item():.4f}")
    print(f"   Total loss: {loss.item():.4f}")


def test_sequence_length_budget():
    """Verify total sequence fits within GPT2's 1024 position limit."""
    config = build_config()

    max_text_tokens = 128  # max_length in tokenizer
    image_tokens = (config.image_size // config.patch_size) ** 2  # 64
    audio_tokens = config.max_audio_codes  # 540

    total = max_text_tokens + image_tokens + audio_tokens
    print(f"Sequence budget: text({max_text_tokens}) + image({image_tokens}) + audio({audio_tokens}) = {total}")
    assert total <= config.n_positions, f"Total {total} exceeds max {config.n_positions}!"
    print(f"✅ Fits within {config.n_positions} positions ({config.n_positions - total} spare)")


def test_model_size():
    """Report model parameter count."""
    config = build_config(hidden_size=192, n_head=6, n_layer=6)
    model = MultimodalTransformer(config)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✅ Model size: {total:,} params ({trainable:,} trainable)")

    # Breakdown by component
    components = {
        "text_embeddings": model.text_embeddings,
        "patch_embed": model.patch_embed,
        "audio_embeddings": model.audio_embeddings,
        "modality_embeddings": model.modality_embeddings,
        "transformer": model.transformer,
        "text_head": model.text_head,
        "image_head": model.image_head,
        "audio_head": model.audio_head,
    }
    for name, module in components.items():
        n = sum(p.numel() for p in module.parameters())
        print(f"   {name}: {n:,}")


if __name__ == "__main__":
    print("=" * 60)
    print("Kandinsky Model Tests (dummy data, no audio files needed)")
    print("=" * 60)
    print()

    test_patch_embedding()
    print()
    test_patch_targets()
    print()
    test_forward_pass()
    print()
    test_forward_with_padding()
    print()
    test_backward_pass()
    print()
    test_sequence_length_budget()
    print()
    test_model_size()

    print()
    print("=" * 60)
    print("All tests passed! ✅")
    print("=" * 60)

