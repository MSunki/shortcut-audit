import torch
from captum.attr import IntegratedGradients, Saliency


def attribution_map(model, image, target, method="ig"):
    """
    image: tensor [1, C, H, W], already preprocessed
    target: class index being explained
    returns: nonnegative spatial attribution map [H, W]
    """
    model.eval()
    x = image.detach().clone().requires_grad_(True)

    if method == "ig":
        explainer = IntegratedGradients(model)
        attribution = explainer.attribute(
            x,
            baselines=torch.zeros_like(x),
            target=int(target),
            n_steps=32,
            internal_batch_size=8,
        )

    elif method == "saliency":
        explainer = Saliency(model)
        attribution = explainer.attribute(
            x,
            target=int(target),
            abs=True,
        )

    else:
        raise ValueError(f"Unknown method: {method}")

    # Collapse color channels to a spatial importance map.
    # Absolute magnitude is a consistent initial convention.
    heatmap = attribution.detach().abs().sum(dim=1)[0]

    total = heatmap.sum()
    if total > 0:
        heatmap = heatmap / total

    return heatmap


def foreground_mass(heatmap, mask):
    """Fraction of attribution magnitude inside foreground."""
    mask = torch.as_tensor(
        mask, device=heatmap.device, dtype=torch.float32
    )

    total = heatmap.sum()
    if total <= 0:
        return float("nan")

    return ((heatmap * mask).sum() / total).item()


def chance_adjusted_localization(mass, mask):
    """Same chance-adjustment convention as Week 3."""
    area = torch.as_tensor(mask).float().mean().item()
    if area >= 1.0:
        return float("nan")

    return (mass - area) / (1.0 - area)
