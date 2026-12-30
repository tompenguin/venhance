import pickle
import warnings

import numpy as np
import pytest
import torch
from conftest import REAL_CACHE_DIR
from reference_outputs import NETWORKS, PATH, run_model, run_network
from reference_outputs import RIFE_MODELS as REFERENCE_RIFE
from reference_outputs import SR_MODELS as REFERENCE_SR

from venhance import models
from venhance.rife import Rife, resolve_device
from venhance.sr import Upscaler

needs_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="needs an Apple Silicon GPU"
)


class Unsafe:
    pass


def mean_diff(a, b):
    return np.abs(a.astype(int) - b.astype(int)).mean()


def psnr(a, b):
    return 10 * np.log10(255**2 / max(((a.astype(float) - b) ** 2).mean(), 1e-9))


def interpolate(rife, a, b, t=0.5):
    return rife.interpolate(rife.to_tensor(a), rife.to_tensor(b), t)


def box_downscale(img, s):
    h, w = img.shape[0] // s, img.shape[1] // s
    return img.reshape(h, s, w, s, 3).mean((1, 3))


@pytest.mark.parametrize(
    ("mps", "cuda", "expected"),
    [(True, True, "mps"), (False, True, "cuda"), (False, False, "cpu")],
)
def test_device_selection(monkeypatch, mps, cuda, expected):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert resolve_device().type == expected
    assert resolve_device("auto").type == expected
    assert resolve_device("cpu").type == "cpu"


def test_precision_defaults_to_fp32_on_cpu(fake_models):
    assert Rife("rife-v4.7", device="cpu").precision == "fp32"
    assert Upscaler("realesr-general", device="cpu").precision == "fp32"
    assert Rife("rife-v4.7", device="cpu", fp16=True).precision == "fp16"
    assert Upscaler("realesr-general", device="cpu", fp16=True).precision == "fp16"


def test_to_tensor(fake_models, frames):
    frame = frames[0]
    frame.flags.writeable = False
    rife = Rife("rife-v4.7", device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t = rife.to_tensor(frame)
    assert t.shape == (1, 3, 48, 72)
    np.testing.assert_allclose(t[0].permute(1, 2, 0).numpy() * 255, frame, atol=1e-3)


def test_rife_output_matches_input_frame_layout(fake_models, frames):
    a, b = frames
    out = interpolate(Rife("rife-v4.7", device="cpu"), a, b)
    assert out.shape == a.shape
    assert out.dtype == np.uint8
    expected = (a.astype(float) + b) / 2
    assert np.abs(out - expected).max() <= 1


def test_upscaler_smaller_scale_averages_down(fake_models, frames):
    a = frames[0]
    out = Upscaler("realesr-general", device="cpu").upscale(a, (96, 144))
    np.testing.assert_array_equal(out, a.repeat(2, 0).repeat(2, 1))


def test_upscaler_downscales_by_averaging(fake_models, frames):
    upscaler = Upscaler("realesr-anime", device="cpu")
    full = upscaler.upscale(frames[0], (192, 288))
    half = upscaler.upscale(frames[0], (96, 144))
    clipped = (full == 0) | (full == 255)
    unclipped = box_downscale(clipped, 2) == 0
    assert unclipped.mean() > 0.2
    assert np.abs(half - box_downscale(full, 2))[unclipped].max() <= 1


@pytest.mark.parametrize("wrapper, name", [(Rife, "rife-v4.7"), (Upscaler, "realesr-general")])
def test_incomplete_or_unsafe_weights_are_rejected(
    monkeypatch, tmp_path, wrapper, name
):
    monkeypatch.setattr(models, "CACHE_DIR", tmp_path)
    path = tmp_path / models.ALL_MODELS[name].filename
    torch.save({"params": {}}, path)
    with pytest.raises(RuntimeError, match="state_dict"):
        wrapper(name, device="cpu")
    torch.save({"params": {}, "extra": Unsafe()}, path)
    with pytest.raises(pickle.UnpicklingError):
        wrapper(name, device="cpu")


def test_tiled_output_matches_untiled(fake_models, frames):
    a = frames[0]
    whole = Upscaler("realesr-anime", device="cpu", tile=0).upscale(a, (192, 288))
    tiled = Upscaler("realesr-anime", device="cpu", tile=8).upscale(a, (192, 288))
    assert whole.std() > 1
    assert np.abs(whole.astype(int) - tiled).max() <= 1


def test_default_tile_size(fake_models):
    assert Upscaler("realesr-general", device="cpu").tile == 0
    assert Upscaler("realesrgan-x4plus", device="cpu").tile == 512
    assert Upscaler("realesrgan-x4plus", device="cpu", tile=64).tile == 64


def test_rrdb_model_shape(fake_models, frames):
    out = Upscaler("realesrgan-x4plus", device="cpu").upscale(frames[0], (96, 144))
    assert out.shape == (96, 144, 3)
    assert out.dtype == np.uint8


@pytest.fixture
def real_weights(request, monkeypatch):
    path = REAL_CACHE_DIR / models.ALL_MODELS[request.param].filename
    if not path.exists():
        pytest.skip(f"weights not downloaded: venhance models download {request.param}")
    monkeypatch.setattr(models, "CACHE_DIR", REAL_CACHE_DIR)
    return request.param


RIFE_MODELS = [
    "rife-v4.7",
    pytest.param(
        "rife-v4.26",
        marks=pytest.mark.xfail(
            strict=True, raises=RuntimeError,
            reason="weights contain keys the network does not accept",
        ),
    ),
]


def check_interpolation(rife, frames):
    a, b = frames
    out = interpolate(rife, a, b)
    assert out.shape == a.shape
    y, x = np.mgrid[0:48, 0:72]
    middle = (np.sin((x - 2) / 9) + 1) * 127
    assert np.abs(out[..., 0] - middle).mean() < 6
    np.testing.assert_array_less(mean_diff(interpolate(rife, a, a), a), 3)
    early, late = interpolate(rife, a, b, 0.1), interpolate(rife, a, b, 0.9)
    assert mean_diff(early, a) < mean_diff(early, b)
    assert mean_diff(late, b) < mean_diff(late, a)


@pytest.mark.parametrize("real_weights", RIFE_MODELS, indirect=True)
def test_real_rife_weights(real_weights, frames):
    check_interpolation(Rife(real_weights, device="cpu"), frames)


@pytest.mark.parametrize("real_weights", list(models.SR_MODELS), indirect=True)
def test_real_sr_weights(real_weights, frames):
    a = frames[0]
    out = Upscaler(real_weights, device="cpu").upscale(a, (192, 288))
    assert out.shape == (192, 288, 3)
    assert psnr(box_downscale(out, 4), a) > 22


@pytest.mark.parametrize("name", NETWORKS)
def test_network_output_is_unchanged(name):
    expected = np.load(PATH)[name]
    out = run_network(name)
    assert out.shape == expected.shape
    error = np.sqrt(((out - expected) ** 2).mean())
    assert error < 1e-3 * expected.std()


@pytest.mark.parametrize("real_weights", REFERENCE_RIFE + REFERENCE_SR, indirect=True)
def test_real_weights_output_is_unchanged(real_weights):
    assert psnr(run_model(real_weights), np.load(PATH)[real_weights]) > 50


@needs_mps
@pytest.mark.parametrize("real_weights", RIFE_MODELS, indirect=True)
def test_mps_fp16_rife(real_weights, frames):
    fast = Rife(real_weights)
    assert (fast.device.type, fast.precision) == ("mps", "fp16")
    check_interpolation(fast, frames)
    reference = Rife(real_weights, device="cpu")
    assert psnr(interpolate(fast, *frames), interpolate(reference, *frames)) > 35


@needs_mps
@pytest.mark.parametrize("real_weights", list(models.SR_MODELS), indirect=True)
def test_mps_fp16_sr(real_weights, frames):
    fast = Upscaler(real_weights)
    assert (fast.device.type, fast.precision) == ("mps", "fp16")
    size = (192, 288)
    reference = Upscaler(real_weights, device="cpu").upscale(frames[0], size)
    assert psnr(fast.upscale(frames[0], size), reference) > 35
