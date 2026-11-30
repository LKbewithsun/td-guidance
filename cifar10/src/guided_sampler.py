"""Classifier-guided DDPM sampling in the model's epsilon parameterisation."""

import torch
import torch.nn.functional as F


def sample_batch(unet, scheduler, classifier, labels, scale, grad_clip, generator):
    x = torch.randn(len(labels), 3, 32, 32, device=labels.device, generator=generator)
    for timestep in scheduler.timesteps:
        with torch.no_grad():
            eps = unet(x, timestep).sample
        if classifier is not None and scale != 0:
            index = int(timestep.item())
            times = torch.full_like(labels, index)
            with torch.enable_grad():
                state = x.detach().requires_grad_(True)
                log_probs = F.log_softmax(classifier(state, times).float(), dim=-1)
                (gradient,) = torch.autograd.grad(log_probs.gather(1, labels[:, None]).sum(), state)
            alpha = scheduler.alphas_cumprod[index].to(eps)
            eps = eps - scale * (1 - alpha).sqrt() * gradient.clamp(-grad_clip, grad_clip)
        with torch.no_grad():
            x = scheduler.step(eps, timestep, x, generator=generator).prev_sample
    return x
