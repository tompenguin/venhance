import dataclasses
import subprocess
import sys
from fractions import Fraction

import numpy as np
import pytest

from venhance.interpolate import (
    InterpOptions,
    InterpStats,
    interp_stream,
    is_scene_cut,
    run_interp,
)
from venhance.pipeline import RunOptions, run_pipeline
from venhance.probe import probe
from venhance.upscale import UpscaleOptions, output_dimensions, run_upscale
from venhance.video_io import FrameReader


def read_all(path):
    with FrameReader(probe(path)) as reader:
        return list(reader)


class BlendRife:
    def __init__(self):
        self.times = []

    def to_tensor(self, frame):
        return frame.astype(float)

    def interpolate(self, a, b, t):
        self.times.append(t)
        return (a * (1 - t) + b * t).round().astype(np.uint8)


def stream(values, src, dst, threshold=0.0):
    rife, stats = BlendRife(), InterpStats()
    source = [np.full((16, 16, 3), v, np.uint8) for v in values]
    out = interp_stream(iter(source), rife, Fraction(src), Fraction(dst), threshold, stats)
    return [int(f[0, 0, 0]) for f in out], rife, stats


def test_stream_doubles_frames():
    out, rife, stats = stream([0, 100, 200], 30, 60)
    assert out == [0, 50, 100, 150, 200, 200]
    assert rife.times == [0.5, 0.5]
    assert (stats.n_src, stats.n_out, stats.n_cuts) == (3, 6, 0)


def test_stream_uses_fractional_times():
    out, _, _ = stream([0, 100, 200], 24, 60)
    assert out == [0, 40, 80, 120, 160, 200, 200, 200]


def test_stream_duplicates_across_scene_cut():
    out, rife, stats = stream([0, 10, 250, 240], 10, 40, threshold=0.15)
    assert stats.n_cuts == 1
    assert out[4:8] == [10, 10, 250, 250]
    assert len(rife.times) == 6


def test_scene_cut_picks_the_nearer_frame():
    out, _, _ = stream([10, 250], 24, 60, threshold=0.15)
    assert out[:3] == [10, 10, 250]


def test_stream_without_frames():
    with pytest.raises(RuntimeError, match="could not decode any frames"):
        stream([], 30, 60)


def test_scene_cut_threshold():
    black, gray = np.zeros((16, 16, 3), np.uint8), np.full((16, 16, 3), 51, np.uint8)
    assert is_scene_cut(black, gray, 0.15)
    assert is_scene_cut(gray, black, 0.15)
    assert not is_scene_cut(black, gray, 51 / 255)
    assert not is_scene_cut(black, gray, 0)


def test_output_dimensions_are_even(clips):
    info = probe(clips["silent"])
    assert output_dimensions(info, 2) == (192, 128)
    assert output_dimensions(info, 1.3) == (124, 82)


@pytest.mark.parametrize(("threshold", "blended"), [(0.15, 0), (0, 1)])
def test_interp_scene_cut(
    clips, tmp_path, fake_models, software_encoder, threshold, blended
):
    out = tmp_path / "out.mp4"
    run_interp(
        clips["cut"], out,
        InterpOptions(factor=Fraction(2), scene_threshold=threshold, device="cpu"),
    )
    levels = [f.mean() for f in read_all(out)]
    assert len(levels) == 12
    assert sum(50 < v < 200 for v in levels) == blended


def test_interp_and_upscale(clips, tmp_path, fake_models, software_encoder):
    out = tmp_path / "out.mp4"
    run_pipeline(clips["bt709"], out, RunOptions(fps=Fraction(60), device="cpu"))
    info = probe(out)
    assert (info.width, info.height, info.fps, info.nb_frames) == (192, 128, 60, 12)
    assert info.color_space == "bt709"
    first, source = read_all(out)[0], read_all(clips["bt709"])[0]
    small = first.reshape(64, 2, 96, 2, 3).mean((1, 3))
    assert np.abs(small - source).mean() < 8


def test_default_output_names(clips, tmp_path, fake_models, software_encoder):
    src = tmp_path / "in.mp4"
    src.write_bytes(clips["silent"].read_bytes())
    sixty = Fraction(60)
    outputs = [
        run_interp(src, None, InterpOptions(fps=sixty, device="cpu")),
        run_upscale(src, None, UpscaleOptions(scale=1.5, device="cpu")),
        run_pipeline(src, None, RunOptions(fps=sixty, device="cpu")),
    ]
    assert [p.name for p in outputs] == ["in_60fps.mp4", "in_1.5x.mp4", "in_60fps_2x.mp4"]
    assert all(p.exists() for p in outputs)


@pytest.mark.parametrize(
    ("run", "opts", "message"),
    [
        (run_interp, InterpOptions(fps=Fraction(30)), "not greater"),
        (run_pipeline, RunOptions(), "exactly one"),
        (run_pipeline, RunOptions(fps=Fraction(30)), "not greater"),
        (run_pipeline, RunOptions(fps=Fraction(60), scale=1), "--scale"),
        (run_pipeline, RunOptions(fps=Fraction(60), sr_model="nope"), "unknown"),
        (run_upscale, UpscaleOptions(scale=1), "--scale"),
    ],
)
def test_invalid_options(clips, tmp_path, run, opts, message):
    out = tmp_path / "out.mp4"
    with pytest.raises(ValueError, match=message):
        run(clips["silent"], out, opts)
    assert not out.exists()


@pytest.mark.parametrize(
    ("run", "opts"),
    [
        (run_interp, InterpOptions(fps=Fraction(60))),
        (run_upscale, UpscaleOptions()),
        (run_pipeline, RunOptions(fps=Fraction(60))),
    ],
)
def test_never_overwrites_the_input(clips, run, opts):
    before = clips["silent"].read_bytes()
    with pytest.raises(ValueError, match="same as the input"):
        run(clips["silent"], clips["silent"], opts)
    assert clips["silent"].read_bytes() == before


@pytest.fixture(params=["smpte2084", "arib-std-b67"])
def hdr_clip(request, tmp_path):
    path = tmp_path / "hdr.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x192:r=30:d=0.2",
         "-vf", "scale=out_color_matrix=bt2020:out_range=tv,format=yuv420p10le,"
         f"setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc={request.param}:range=tv",
         "-c:v", "libx265", "-x265-params", "log-level=error", str(path)], check=True,
    )
    return path


def check_hdr_tags(src, out):
    run_pipeline(src, out, RunOptions(fps=Fraction(60), device="cpu"))
    before, after = probe(src), probe(out)
    assert before.color_trc in ("smpte2084", "arib-std-b67")
    for tag in ("color_space", "color_primaries", "color_trc", "color_range"):
        assert getattr(after, tag) == getattr(before, tag)


def test_hdr_tags_are_kept(hdr_clip, tmp_path, fake_models, software_encoder):
    check_hdr_tags(hdr_clip, tmp_path / "out.mp4")


@pytest.mark.skipif(sys.platform != "darwin", reason="needs VideoToolbox (macOS)")
def test_videotoolbox_keeps_hdr_tags(hdr_clip, tmp_path, fake_models):
    check_hdr_tags(hdr_clip, tmp_path / "out.mp4")


@pytest.mark.skipif(sys.platform != "darwin", reason="needs VideoToolbox (macOS)")
@pytest.mark.parametrize(
    ("codec", "name", "tag"),
    [("hevc", "hevc", "hvc1"), ("h264", "h264", "avc1"), ("prores", "prores", "apcn")],
)
def test_videotoolbox_encoding(tmp_path, fake_models, codec, name, tag):
    src = tmp_path / "in.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x192:r=30:d=0.2",
         "-vf", "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True,
    )
    out = tmp_path / ("out.mov" if codec == "prores" else "out.mp4")
    run_pipeline(src, out, RunOptions(fps=Fraction(60), codec=codec, device="cpu"))
    info = probe(out)
    assert (info.codec, info.width, info.height, info.fps) == (name, 640, 384, 60)
    assert (info.color_primaries, info.color_trc) == ("bt709", "bt709")
    assert len(read_all(out)) == 12
    stream_tag = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_tag_string", "-of", "csv=p=0", str(out)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert stream_tag == tag


@pytest.mark.parametrize(
    ("run", "opts", "wrappers"),
    [
        (run_interp, InterpOptions(factor=Fraction(2)), ["Rife"]),
        (run_upscale, UpscaleOptions(scale=1.25, tile=32), ["Upscaler"]),
        (run_pipeline, RunOptions(factor=Fraction(2), scale=1.25, tile=32), ["Rife", "Upscaler"]),
    ],
)
def test_options_reach_models_and_encoder(
    clips, tmp_path, fake_models, software_encoder, created, ffmpeg_commands,
    run, opts, wrappers,
):
    opts = dataclasses.replace(opts, codec="prores", quality=80, fp16=False, device="cpu")
    out = tmp_path / "out.mov"
    run(clips["silent"], out, opts)
    assert probe(out).codec == "prores"
    assert list(created) == wrappers
    for name in wrappers:
        assert created[name]["device"] == "cpu"
        assert created[name]["fp16"] is False
    if "Upscaler" in wrappers:
        assert created["Upscaler"]["tile"] == 32
        assert (probe(out).width, probe(out).height) == (120, 80)

    run(clips["silent"], tmp_path / "out.mp4", dataclasses.replace(opts, codec="h264"))
    encode = ffmpeg_commands[-1]
    assert encode[encode.index("-q:v") + 1] == "80"


@pytest.mark.parametrize(
    ("run", "opts", "size"),
    [
        (run_interp, InterpOptions(factor=Fraction(2), device="cpu"), (64, 96)),
        (run_upscale, UpscaleOptions(device="cpu"), (128, 192)),
        (run_pipeline, RunOptions(factor=Fraction(2), device="cpu"), (128, 192)),
    ],
)
def test_rotated_video_keeps_its_picture(
    clips, tmp_path, fake_models, software_encoder, run, opts, size
):
    out = tmp_path / "out.mp4"
    run(clips["rotated90"], out, opts)
    info = probe(out)
    assert (info.width, info.height) == size
    first = read_all(out)[0]
    k = size[0] // 64
    small = first.reshape(96, k, 64, k, 3).mean((1, 3))
    upright = np.rot90(read_all(clips["av"])[0])
    assert np.abs(small - upright).mean() < 10
