import dataclasses
import inspect
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import torch
from reference_outputs import make_frames

from venhance import models, video_io
from venhance.rife import Rife
from venhance.sr import Upscaler
from venhance.vendor.realesrgan_arch import RRDBNet, SRVGGNetCompact
from venhance.vendor.rife_arch import IFNet

REAL_CACHE_DIR = models.CACHE_DIR


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(urllib.request, "urlopen", blocked)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


@pytest.fixture(scope="session")
def clips(tmp_path_factory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("clips")
    x264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    src = ["-f", "lavfi", "-i", "testsrc2=s=96x64:r=30:d=0.2"]
    sine = ["-f", "lavfi", "-i", "sine=d=0.2"]
    ffmpeg(*src, *sine, *x264, "-c:a", "aac", d / "av.mp4")
    ffmpeg(*src, *x264, d / "silent.mp4")
    ffmpeg(*sine, "-c:a", "aac", d / "audio.m4a")
    ffmpeg(
        *src, "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
        *x264, d / "bt709.mp4",
    )
    ffmpeg(
        *src, "-vf", r"setpts='if(lt(N\,3)\,N\,N*2)/30/TB'", "-fps_mode", "vfr",
        *x264, "-bf", "0", d / "vfr.mp4",
    )
    ffmpeg(
        "-f", "lavfi", "-i", "color=black:s=96x64:r=30:d=0.1",
        "-f", "lavfi", "-i", "color=white:s=96x64:r=30:d=0.1",
        "-filter_complex", "[0][1]concat", *x264, d / "cut.mp4",
    )
    ffmpeg("-i", d / "silent.mp4", "-c", "copy", d / "no_count.mkv")
    for angle in (90, -90, 180):
        ffmpeg(
            "-display_rotation", angle, "-i", d / "av.mp4", "-c", "copy",
            d / f"rotated{angle}.mp4",
        )
    ffmpeg("-i", d / "silent.mp4", "-c", "copy", "-bsf:v", "h264_mp4toannexb", d / "raw.h264")
    return {p.stem: p for p in d.iterdir()}


@pytest.fixture
def software_encoder(monkeypatch):
    encoders = {"hevc": "libx264", "h264": "libx264", "prores": "prores_ks"}
    for codec, encoder in encoders.items():
        monkeypatch.setitem(video_io._CODEC_ARGS, codec, ["-c:v", encoder])


@pytest.fixture
def ffmpeg_commands(monkeypatch):
    """Records every ffmpeg command line started by the pipeline."""
    commands = []
    popen = subprocess.Popen

    def record(cmd, *args, **kwargs):
        commands.append(cmd)
        return popen(cmd, *args, **kwargs)

    monkeypatch.setattr(video_io.subprocess, "Popen", record)
    return commands


@pytest.fixture
def created(monkeypatch):
    """Records the options each model wrapper is constructed with."""
    calls = {}
    for cls in (Rife, Upscaler):
        def init(self, *args, _cls=cls, _init=cls.__init__, **kwargs):
            bound = inspect.signature(_init).bind(self, *args, **kwargs)
            bound.apply_defaults()
            calls[_cls.__name__] = {
                k: v for k, v in bound.arguments.items() if k != "self"
            }
            _init(self, *args, **kwargs)

        monkeypatch.setattr(cls, "__init__", init)
    return calls


def _zeros(net):
    return {k: torch.zeros_like(v) for k, v in net.state_dict().items()}


@pytest.fixture(scope="session")
def fake_weights(tmp_path_factory):
    """Zero weights give known outputs: RIFE averages both frames and the
    compact SR model repeats pixels. realesr-anime and x4plus get random weights."""
    d = tmp_path_factory.mktemp("weights")
    torch.manual_seed(0)
    compact = SRVGGNetCompact(num_feat=8, num_conv=2, upscale=4)
    rrdb = RRDBNet(3, 3, scale=4, num_feat=8, num_block=1)
    rife = _zeros(IFNet(arch_ver="4.7"))
    torch.save({f"module.{k}": v for k, v in rife.items()}, d / "rife47.pth")
    rife = _zeros(IFNet(arch_ver="4.26"))
    rife |= {"teacher.conv.weight": torch.zeros(1), "caltime.0.weight": torch.zeros(1)}
    torch.save({f"module.{k}": v for k, v in rife.items()}, d / "rife426.pth")
    torch.save({"params": _zeros(compact)}, d / "realesr-general-x4v3.pth")
    torch.save({"params": compact.state_dict()}, d / "realesr-animevideov3.pth")
    torch.save({"params_ema": rrdb.state_dict()}, d / "RealESRGAN_x4plus.pth")
    return d


@pytest.fixture
def fake_models(monkeypatch, fake_weights):
    monkeypatch.setattr(models, "CACHE_DIR", fake_weights)
    for name, spec in list(models.SR_MODELS.items()):
        small = dataclasses.replace(spec, num_feat=8, num_conv=2, num_block=1)
        monkeypatch.setitem(models.SR_MODELS, name, small)


@pytest.fixture
def frames():
    return make_frames()
