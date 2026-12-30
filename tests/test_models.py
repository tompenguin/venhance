import dataclasses
import hashlib
import io
import runpy
import urllib.request

import pytest

from venhance import models

PAYLOAD = b"weights" * 1000


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "CACHE_DIR", tmp_path / "new" / "models")
    return tmp_path / "new" / "models"


@pytest.fixture
def server(monkeypatch):
    requests = []

    class Response(io.BytesIO):
        headers = {"Content-Length": str(len(PAYLOAD))}

    def urlopen(req):
        requests.append(req.full_url)
        assert req.get_header("User-agent") == "venhance"
        return Response(PAYLOAD)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    return requests


def test_registry_is_consistent():
    assert models.DEFAULT_MODEL in models.MODELS
    assert models.DEFAULT_SR_MODEL in models.SR_MODELS
    assert not set(models.MODELS) & set(models.SR_MODELS)
    filenames = [s.filename for s in models.ALL_MODELS.values()]
    assert len(set(filenames)) == len(filenames)
    for name, spec in models.ALL_MODELS.items():
        assert spec.name == name
        assert len(bytes.fromhex(spec.sha256)) == 32


def test_download_stores_verified_file(cache, server, monkeypatch, capsys):
    spec = dataclasses.replace(
        models.ALL_MODELS["rife-v4.7"], sha256=hashlib.sha256(PAYLOAD).hexdigest()
    )
    monkeypatch.setitem(models.ALL_MODELS, "rife-v4.7", spec)
    assert not models.is_downloaded("rife-v4.7")

    path = models.ensure_model("rife-v4.7")
    shown = capsys.readouterr().out
    assert "download rife47.pth" in shown and "100%" in shown

    assert path == cache / "rife47.pth"
    assert path.read_bytes() == PAYLOAD
    assert models.is_downloaded("rife-v4.7")
    assert [p.name for p in cache.iterdir()] == ["rife47.pth"]
    models.ensure_model("rife-v4.7", quiet=True)
    assert server == [spec.url]


def test_checksum_mismatch_leaves_nothing_behind(cache, server):
    cache.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        models.ensure_model("rife-v4.7", quiet=True)
    assert list(cache.iterdir()) == []


def test_download_urls():
    rife = "https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models"
    esrgan = "https://github.com/xinntao/Real-ESRGAN/releases/download"
    assert {name: spec.url for name, spec in models.ALL_MODELS.items()} == {
        "rife-v4.7": f"{rife}/rife47.pth",
        "rife-v4.26": f"{rife}/rife426.pth",
        "realesr-general": f"{esrgan}/v0.2.5.0/realesr-general-x4v3.pth",
        "realesr-anime": f"{esrgan}/v0.2.5.0/realesr-animevideov3.pth",
        "realesrgan-x4plus": f"{esrgan}/v0.1.0/RealESRGAN_x4plus.pth",
    }


def test_cache_location(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("VENHANCE_CACHE", raising=False)
    default = runpy.run_path(models.__file__, run_name="venhance.fresh")["CACHE_DIR"]
    assert default == tmp_path / ".cache" / "venhance" / "models"
    monkeypatch.setenv("VENHANCE_CACHE", str(tmp_path / "custom"))
    custom = runpy.run_path(models.__file__, run_name="venhance.fresh")["CACHE_DIR"]
    assert custom == tmp_path / "custom" / "models"
