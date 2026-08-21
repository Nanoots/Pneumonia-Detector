"""
Grad-CAM: which pixels pushed the logit up.

A classifier that scores well by reading scanner artefacts or text burned into
the corner will look perfect on paper, so we always show the heat map next to
the verdict instead of asking anyone to trust the number alone.
"""
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from dataset import IMG_SIZE, MEAN, STD
from model import target_layer


def grad_cam(net, arch, x, device):
    """x: 1x3xHxW normalised tensor -> HxW heat map in [0, 1]."""
    layer = target_layer(net, arch)
    acts, grads = {}, {}
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))
    try:
        net.zero_grad(set_to_none=True)
        logit = net(x.to(device)).squeeze()
        logit.backward()
        a, g = acts["v"][0], grads["v"][0]           # C x h x w
        weights = g.mean(dim=(1, 2), keepdim=True)   # channel importance
        cam = F.relu((weights * a).sum(0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam[None, None], size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear", align_corners=False)[0, 0]
        return cam.detach().cpu().numpy(), float(torch.sigmoid(logit.detach()).item())
    finally:
        h1.remove()
        h2.remove()


def overlay(x, cam, alpha=0.45):
    """Rebuild the 224px input image and blend the heat map over it."""
    img = x[0].cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * np.array(STD) + np.array(MEAN), 0, 1)
    heat = colormaps["jet"](cam)[..., :3]
    blend = np.clip((1 - alpha) * img + alpha * heat, 0, 1)
    return Image.fromarray((blend * 255).astype(np.uint8))
