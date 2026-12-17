"""Extract class-token attention and attention rollout from DeiT-Small."""

from importlib.metadata import version

import torch


SUPPORTED_TIMM = "1.0.32"


def _compose_rollout(matrices: list[torch.Tensor]) -> torch.Tensor:
    """Compose residual-adjusted attention in network order."""
    identity = torch.eye(matrices[0].shape[0], dtype=torch.float32)
    joint = identity
    for matrix in matrices:
        residual = matrix + identity
        residual = residual / residual.sum(dim=1, keepdim=True)
        joint = residual @ joint
    return joint


@torch.no_grad()
def deit_attention_maps(model, inputs: torch.Tensor) -> dict:
    """Return head-averaged attention maps and a forward parity check."""
    installed = version("timm")
    if installed != SUPPORTED_TIMM:
        raise ValueError(f"This extractor expects timm {SUPPORTED_TIMM}; found {installed}.")
    if inputs.ndim != 4 or inputs.shape[0] != 1:
        raise ValueError("Attention extraction expects a batch of exactly one image.")
    if model.num_prefix_tokens != 1 or tuple(model.patch_embed.grid_size) != (14, 14):
        raise ValueError("Expected non-distilled DeiT-Small with a 14 × 14 patch grid.")

    model.eval()
    modules = [block.attn for block in model.blocks]
    if len(modules) != 12 or any(
        not hasattr(module, "fused_attn") or not hasattr(module, "attn_drop")
        for module in modules
    ):
        raise ValueError("Expected 12 DeiT attention blocks with an explicit attention path.")

    reference_logits = model(inputs).detach().float().cpu()
    original_flags = [module.fused_attn for module in modules]
    captured = {}
    handles = []

    def capture(_module, _arguments, output, layer):
        if layer in captured or output.shape != (1, 6, 197, 197):
            raise ValueError(f"Unexpected attention capture at layer {layer + 1}: {output.shape}")
        captured[layer] = output[0].detach().float().mean(dim=0).cpu()

    try:
        for index, module in enumerate(modules):
            module.fused_attn = False
            handles.append(module.attn_drop.register_forward_hook(
                lambda layer, arguments, output, index=index: capture(layer, arguments, output, index)
            ))
        explicit_logits = model(inputs).detach().float().cpu()
    finally:
        for handle in handles:
            handle.remove()
        for module, original_flag in zip(modules, original_flags, strict=True):
            module.fused_attn = original_flag

    if set(captured) != set(range(len(modules))):
        raise ValueError("One or more DeiT layers did not return an attention matrix.")

    torch.testing.assert_close(explicit_logits, reference_logits, rtol=1e-4, atol=1e-4)
    top1 = int(reference_logits[0].argmax().item())
    if int(explicit_logits[0].argmax().item()) != top1:
        raise ValueError("The explicit attention path changed the Top-1 class.")

    matrices = [captured[layer] for layer in range(len(modules))]
    for layer, matrix in enumerate(matrices, start=1):
        if not torch.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError(f"Invalid attention values at layer {layer}.")
        torch.testing.assert_close(matrix.sum(dim=1), torch.ones(197), rtol=1e-4, atol=1e-4)

    raw = matrices[-1][0, 1:].reshape(14, 14)
    rollout = _compose_rollout(matrices)[0, 1:].reshape(14, 14)
    if not torch.isfinite(rollout).all():
        raise ValueError("Attention rollout contains nonfinite values.")

    return {
        "raw_attention": raw.numpy(),
        "attention_rollout": rollout.numpy(),
        "probabilities": reference_logits[0].softmax(dim=0).numpy(),
        "observed_top1_index": top1,
        "max_logit_difference": float((explicit_logits - reference_logits).abs().max().item()),
    }
