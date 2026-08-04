from __future__ import annotations

import torch


def _cosine(prediction: torch.Tensor, target: torch.Tensor, epsilon: float = 1e-30) -> torch.Tensor:
    numerator = torch.sum(prediction * target, dim=-1)
    pred_norm = torch.linalg.vector_norm(prediction, dim=-1)
    target_norm = torch.linalg.vector_norm(target, dim=-1)
    denominator = pred_norm * target_norm
    both_zero = (pred_norm <= epsilon) & (target_norm <= epsilon)
    similarity = numerator / denominator.clamp_min(epsilon)
    return torch.where(both_zero, torch.ones_like(similarity), similarity)


def score_components(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    pred_pas = (torch.abs(torch.fft.fft(prediction, dim=1, norm="ortho")) ** 2).permute(0, 2, 3, 1)
    target_pas = (torch.abs(torch.fft.fft(target, dim=1, norm="ortho")) ** 2).permute(0, 2, 3, 1)
    pred_pdp = torch.abs(torch.fft.fft(prediction, dim=-1, norm="ortho")) ** 2
    target_pdp = torch.abs(torch.fft.fft(target, dim=-1, norm="ortho")) ** 2
    c1 = _cosine(pred_pas, target_pas).mean()
    c2 = _cosine(pred_pdp, target_pdp).mean()
    error = torch.sum(torch.abs(prediction - target) ** 2)
    energy = torch.sum(torch.abs(target) ** 2)
    c3 = error / energy.clamp_min(1e-20)
    score = 0.4 * c1 + 0.4 * c2 + 0.2 / (1.0 + c3)
    return {"c1_pas": c1, "c2_pdp": c2, "c3_nmse": c3, "score": score}
