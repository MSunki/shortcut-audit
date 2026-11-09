import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Saliency

BASELINES = ("black", "gray", "blur")


def make_baseline(x, kind="black"):
    """Reference input for Integrated Gradients.

    black: all zeros (the original week-4 choice)
    gray:  uniform mid-gray (0.5) - avoids favouring bright pixels over dark ones
    blur:  heavily blurred copy of the image - keeps average colour, removes shape and texture

    Do NOT use a background-only image as the baseline: IG multiplies by (x - baseline), which
    would be zero outside the object, so all attribution would land on the object by construction.
    """
    if kind == "black":
        return torch.zeros_like(x)
    if kind == "gray":
        return torch.full_like(x, 0.5)
    if kind == "blur":
        b = x
        for _ in range(3):
            b = F.avg_pool2d(b, kernel_size=9, stride=1, padding=4, count_include_pad=False)
        return b
    raise ValueError(f"Unknown baseline: {kind} (choose from {BASELINES})")


def attribution_map(model, image, target, method="ig", baseline="black", n_steps=32,
                    return_delta=False):
    """
    image: tensor [1, C, H, W], already preprocessed
    target: class index being explained
    returns: nonnegative spatial attribution map [H, W], normalised to sum to 1
             (and, for IG with return_delta=True, the relative convergence error)

    Relative convergence error = |sum(attributions) - (f(x) - f(baseline))| / |f(x) - f(baseline)|.
    IG is exact when this is 0; above ~0.05, increase n_steps.
    """
    model.eval()
    x = image.detach().clone().requires_grad_(True)
    rel_delta = None

    if method == "ig":
        base = make_baseline(x.detach(), baseline)
        explainer = IntegratedGradients(model)
        attribution, delta = explainer.attribute(
            x,
            baselines=base,
            target=int(target),
            n_steps=n_steps,
            internal_batch_size=8,
            return_convergence_delta=True,
        )
        with torch.no_grad():
            gap = (model(x) - model(base))[0, int(target)].abs().clamp_min(1e-8)
        rel_delta = (delta.abs()[0] / gap).item()

    elif method == "saliency":
        explainer = Saliency(model)
        attribution = explainer.attribute(
            x,
            target=int(target),
            abs=True,
        )

    else:
        raise ValueError(f"Unknown method: {method}")

    # Collapse colour channels to a spatial importance map (absolute magnitude).
    heatmap = attribution.detach().abs().sum(dim=1)[0]

    total = heatmap.sum()
    if total > 0:
        heatmap = heatmap / total

    if return_delta:
        return heatmap, rel_delta
    return heatmap


def dilate_mask(mask, pixels=1):
    """Grow a binary mask by `pixels` in every direction (sensitivity check for edge attribution)."""
    m = torch.as_tensor(mask, dtype=torch.float32)[None, None]
    k = 2 * pixels + 1
    return (F.max_pool2d(m, kernel_size=k, stride=1, padding=pixels)[0, 0] > 0)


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
