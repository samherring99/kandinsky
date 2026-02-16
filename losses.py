"""
Tri-modal contrastive loss functions.
Extends standard CLIP (2-way) loss to 3-way (image, text, audio).
"""

import torch
import torch.nn.functional as F


def pairwise_clip_loss(embed_a: torch.Tensor, embed_b: torch.Tensor,
                       temperature: float = 0.07) -> torch.Tensor:
    """
    Standard symmetric CLIP contrastive loss between two sets of embeddings.
    Matches embed_a[i] with embed_b[i] as positive pairs.
    """
    # Cosine similarity matrix
    logits = (embed_a @ embed_b.T) / temperature
    n = logits.shape[0]
    labels = torch.arange(n, device=logits.device)

    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.T, labels)

    return (loss_ab + loss_ba) / 2


def trimodal_loss(image_embed: torch.Tensor,
                  text_embed: torch.Tensor,
                  audio_embed: torch.Tensor,
                  temperature: float = 0.07) -> dict:
    """
    Tri-modal contrastive loss: all 3 pairwise CLIP losses.
    Returns individual losses + combined loss for logging.
    """
    loss_it = pairwise_clip_loss(image_embed, text_embed, temperature)
    loss_ia = pairwise_clip_loss(image_embed, audio_embed, temperature)
    loss_ta = pairwise_clip_loss(text_embed, audio_embed, temperature)

    total_loss = (loss_it + loss_ia + loss_ta) / 3

    return {
        "loss": total_loss,
        "loss_image_text": loss_it,
        "loss_image_audio": loss_ia,
        "loss_text_audio": loss_ta,
    }


def compute_retrieval_metrics(embed_a: torch.Tensor, embed_b: torch.Tensor,
                               name_a: str = "a", name_b: str = "b") -> dict:
    """Compute top-1/top-5 retrieval accuracy between two embedding sets."""
    sim = embed_a @ embed_b.T
    n = sim.shape[0]
    labels = torch.arange(n, device=sim.device)

    # a → b retrieval
    top1_ab = (sim.argmax(dim=1) == labels).float().mean()
    top5_ab = (sim.topk(min(5, n), dim=1).indices == labels.unsqueeze(1)).any(dim=1).float().mean()

    # b → a retrieval
    top1_ba = (sim.argmax(dim=0) == labels).float().mean()
    top5_ba = (sim.T.topk(min(5, n), dim=1).indices == labels.unsqueeze(1)).any(dim=1).float().mean()

    return {
        f"R@1_{name_a}2{name_b}": top1_ab.item(),
        f"R@5_{name_a}2{name_b}": top5_ab.item(),
        f"R@1_{name_b}2{name_a}": top1_ba.item(),
        f"R@5_{name_b}2{name_a}": top5_ba.item(),
    }

