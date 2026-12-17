"""Class-targeted Grad-CAM and Grad-CAM++ for the custom ResNet-50."""

import torch


def grad_cam_pair(model, image, target_index: int) -> dict:
    """Generate both native maps from one forward pass and one gradient."""
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("CAM expects one image shaped [1, channels, height, width].")

    activation_buffer = []

    def capture_activation(_module, _inputs, output):
        activation_buffer.append(output)

    model.eval()
    with torch.inference_mode(False), torch.enable_grad():
        image = image.detach().clone().requires_grad_(True)
        handle = model.layer4[-1].register_forward_hook(capture_activation)
        try:
            logits = model(image)
        finally:
            handle.remove()

        if len(activation_buffer) != 1 or not 0 <= target_index < logits.shape[1]:
            raise ValueError("Invalid target class or unexpected target layer output.")
        activation = activation_buffer[0]
        (gradient,) = torch.autograd.grad(logits[0, target_index], activation)

    activation = activation[0].detach().float().cpu()
    gradient = gradient[0].detach().float().cpu()
    logits = logits[0].detach().float().cpu()
    if not all(torch.isfinite(value).all().item() for value in (activation, gradient, logits)):
        raise RuntimeError("The CAM forward or gradient produced nonfinite values.")

    # Grad-CAM weights each feature channel by its mean spatial gradient.
    weights = gradient.mean(dim=(1, 2), keepdim=True)
    grad_cam = (weights * activation).sum(dim=0).relu()

    # This layer feeds global average pooling and a linear classifier.
    # The classifier row divided by the number of positions gives an
    # independent check of the Grad-CAM weights for this architecture.
    height, width = activation.shape[-2:]
    reference_weights = model.fc.weight[target_index].detach().float().cpu()
    reference_map = (
        reference_weights[:, None, None] * activation
    ).sum(dim=0).div(height * width).relu()
    torch.testing.assert_close(grad_cam, reference_map, rtol=1e-4, atol=1e-6)
    max_error = float((grad_cam - reference_map).abs().max().item())

    # Grad-CAM++ uses position-specific weights for positive gradients.
    # This is the standard gradient-power form for the class score.
    gradient_squared = gradient.square()
    activation_sum = activation.sum(dim=(1, 2), keepdim=True)
    denominator = 2 * gradient_squared + activation_sum * gradient_squared * gradient
    valid = denominator.abs() > 1e-12
    safe_denominator = torch.where(valid, denominator, torch.ones_like(denominator))
    alpha = torch.where(valid, gradient_squared / safe_denominator, 0.0)
    weights_plus_plus = (alpha * gradient.relu()).sum(dim=(1, 2), keepdim=True)
    grad_cam_pp = (weights_plus_plus * activation).sum(dim=0).relu()

    if not torch.isfinite(grad_cam_pp).all().item():
        raise RuntimeError("Grad-CAM++ produced a nonfinite map.")

    return {
        "grad_cam": grad_cam.numpy(),
        "grad_cam_plus_plus": grad_cam_pp.numpy(),
        "target_probability": float(logits.softmax(dim=0)[target_index].item()),
        "observed_top1_index": int(logits.argmax().item()),
        "grad_cam_reference_max_error": max_error,
    }
