"""Expected model outputs. Regenerate only when an output change is intended:

uv run python tests/reference_outputs.py
"""

from pathlib import Path

import numpy as np
import torch

from venhance.rife import Rife
from venhance.sr import Upscaler
from venhance.vendor.realesrgan_arch import RRDBNet, SRVGGNetCompact
from venhance.vendor.rife_arch import IFNet

PATH = Path(__file__).with_name("reference_outputs.npz")
RIFE_MODELS = ["rife-v4.7", "rife-v4.26"]
SR_MODELS = ["realesr-general", "realesr-anime", "realesrgan-x4plus"]
NETWORKS = {
    "ifnet": lambda: IFNet(arch_ver="4.7"),
    "compact": lambda: SRVGGNetCompact(num_feat=8, num_conv=2, upscale=4),
    "rrdb": lambda: RRDBNet(3, 3, scale=4, num_feat=8, num_block=1),
}


def make_frames():
    h, w = 48, 72
    y, x = np.mgrid[0:h, 0:w]

    def make(shift):
        r = (np.sin((x - shift) / 9) + 1) * 127
        g = (np.cos(y / 7) + 1) * 127
        return np.stack([r, g, (r + g) / 2], -1).astype(np.uint8)

    return make(0), make(4)


def run_model(name):
    a, b = make_frames()
    if name in RIFE_MODELS:
        rife = Rife(name, device="cpu")
        return rife.interpolate(rife.to_tensor(a), rife.to_tensor(b), 0.3)
    return Upscaler(name, device="cpu").upscale(a, (192, 288))


@torch.inference_mode()
def run_network(name):
    """Runs an architecture with fixed synthetic weights."""
    net = NETWORKS[name]().eval()
    rng = np.random.RandomState(0)
    for p in net.state_dict().values():
        fan_in = max(p[0].numel(), 1) if p.dim() > 1 else 100
        p.copy_(torch.from_numpy(rng.standard_normal(tuple(p.shape)) / fan_in**0.5))
    a, b = (
        torch.from_numpy(f).permute(2, 0, 1)[None].float() / 255 for f in make_frames()
    )
    if name != "ifnet":
        return net(a).numpy()
    return net(
        a, b, timestep=0.3, scale_list=[8, 4, 2, 1],
        training=False, fastmode=True, ensemble=False,
    ).numpy()


if __name__ == "__main__":
    outputs = {n: run_model(n) for n in RIFE_MODELS + SR_MODELS}
    outputs |= {n: run_network(n) for n in NETWORKS}
    np.savez_compressed(PATH, **outputs)
