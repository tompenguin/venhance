import shutil
import subprocess
from fractions import Fraction

import numpy as np
import pytest

from venhance import video_io
from venhance.probe import FfmpegNotFoundError, probe
from venhance.video_io import FrameReader, FrameWriter


def read_all(path):
    with FrameReader(probe(path)) as reader:
        return list(reader)


def audio_md5(path):
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-c", "copy",
         "-f", "md5", "-"],
        check=True, capture_output=True, text=True,
    ).stdout


def test_reader_yields_writable_rgb_frames(clips):
    frames = read_all(clips["av"])
    assert len(frames) == 6
    for f in frames:
        assert f.shape == (64, 96, 3)
        assert f.dtype == np.uint8
        assert f.flags.writeable


def test_reader_converts_vfr_to_constant_rate(clips):
    info = probe(clips["vfr"])
    assert len(read_all(clips["vfr"])) == pytest.approx(info.duration * info.fps, abs=1)


@pytest.mark.parametrize("clip", ["av", "bt709"])
def test_round_trip(clips, tmp_path, software_encoder, clip):
    source = probe(clips[clip])
    original = read_all(clips[clip])
    out = tmp_path / "out.mp4"
    with FrameWriter(out, source, source.fps) as writer:
        for f in original:
            writer.write(f)

    result = read_all(out)
    assert len(result) == len(original)
    for a, b in zip(original, result):
        assert np.abs(a.astype(int) - b).mean() < 8

    if source.has_audio:
        assert audio_md5(out) == audio_md5(clips[clip])
    info = probe(out)
    assert info.fps == source.fps
    assert info.has_audio == source.has_audio
    assert (info.color_space, info.color_primaries, info.color_trc) == (
        source.color_space, source.color_primaries, source.color_trc
    )


def test_writer_uses_requested_size_and_rate(clips, tmp_path, software_encoder):
    out = tmp_path / "out.mp4"
    source = probe(clips["silent"])
    rate = Fraction(60000, 1001)
    with FrameWriter(out, source, rate, width=48, height=32) as writer:
        for _ in range(5):
            writer.write(np.zeros((32, 48, 3), np.uint8))
    info = probe(out)
    assert (info.width, info.height, info.fps, info.nb_frames) == (48, 32, rate, 5)


def test_unsupported_codec(clips, tmp_path):
    source = probe(clips["av"])
    with pytest.raises(ValueError, match="unsupported codec"):
        FrameWriter(tmp_path / "out.mp4", source, source.fps, codec="vp9")


def test_reader_surfaces_ffmpeg_error(clips, tmp_path):
    info = probe(clips["av"])
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    object.__setattr__(info, "path", bad)
    with pytest.raises(RuntimeError, match="(?s)ffmpeg exited with an error.*Invalid data"):
        with FrameReader(info) as reader:
            list(reader)


def test_writer_surfaces_ffmpeg_error(clips, tmp_path, software_encoder):
    source = probe(clips["av"])
    with pytest.raises(RuntimeError, match="(?s)ffmpeg exited with an error.*No such file"):
        with FrameWriter(tmp_path / "missing" / "out.mp4", source, source.fps):
            pass


def test_processes_are_killed_when_the_body_raises(clips, tmp_path, software_encoder):
    info = probe(clips["av"])
    reader = FrameReader(info)
    writer = FrameWriter(tmp_path / "out.mp4", info, info.fps)
    with pytest.raises(KeyError):
        with reader, writer:
            raise KeyError
    assert reader.proc.poll() is not None
    assert writer.proc.poll() is not None


RED = np.full((32, 32, 3), (200, 40, 60), np.uint8)


@pytest.mark.parametrize("color_range", ["tv", "pc"])
@pytest.mark.parametrize(
    ("space", "matrix"),
    [
        ("bt709", "bt709"),
        ("smpte170m", "smpte170m"),
        ("bt470bg", "bt601"),
        ("smpte240m", "smpte240m"),
        ("bt2020nc", "bt2020"),
        ("fcc", "fcc"),
    ],
)
def test_colors_follow_the_source_tags(
    clips, tmp_path, software_encoder, space, matrix, color_range
):
    tagged = tmp_path / "in.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "32x32",
         "-r", "10", "-i", "-",
         "-vf", f"scale=out_color_matrix={matrix}:out_range={color_range},format=yuv420p",
         "-c:v", "libx264", "-qp", "0", "-colorspace", space, "-color_range", color_range,
         str(tagged)],
        input=RED.tobytes() * 2, check=True,
    )
    info = probe(tagged)
    assert (info.color_space, info.color_range) == (space, color_range)
    np.testing.assert_allclose(read_all(tagged)[0], RED, atol=4)

    out = tmp_path / "out.mp4"
    with FrameWriter(out, info, info.fps) as writer:
        writer.write(RED)
    written = probe(out)
    assert (written.color_space, written.color_range) == (space, color_range)
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out),
         "-vf", f"scale=in_color_matrix={matrix}:in_range={color_range},format=rgb24",
         "-f", "rawvideo", "-"],
        capture_output=True, check=True,
    ).stdout
    np.testing.assert_allclose(
        np.frombuffer(decoded, np.uint8).reshape(32, 32, 3), RED, atol=6
    )


@pytest.mark.parametrize(
    ("codec", "expected"),
    [
        ("hevc", ["-c:v", "hevc_videotoolbox", "-tag:v", "hvc1", "-q:v", "65"]),
        ("h264", ["-c:v", "h264_videotoolbox", "-q:v", "65"]),
        ("prores", ["-c:v", "prores_videotoolbox", "-profile:v", "2", "-allow_sw", "1", "-vf"]),
    ],
)
def test_encoder_arguments(clips, tmp_path, monkeypatch, codec, expected):
    commands = []
    source = probe(clips["silent"])
    monkeypatch.setattr(
        video_io.subprocess, "Popen", lambda cmd, **kwargs: commands.append(cmd)
    )
    FrameWriter(tmp_path / "out.mov", source, source.fps, codec=codec)
    start = commands[0].index("-c:v")
    assert commands[0][start:start + len(expected)] == expected


def test_missing_ffmpeg(clips, monkeypatch):
    info = probe(clips["av"])
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(FfmpegNotFoundError, match="ffmpeg not found"):
        FrameReader(info)


@pytest.mark.parametrize(
    ("angle", "turns", "size"), [(90, 1, (64, 96)), (-90, -1, (64, 96)), (180, 2, (96, 64))]
)
def test_rotated_video_is_read_upright(clips, angle, turns, size):
    info = probe(clips[f"rotated{angle}"])
    assert (info.width, info.height) == size
    frames, originals = read_all(clips[f"rotated{angle}"]), read_all(clips["av"])
    assert len(frames) == len(originals)
    for frame, original in zip(frames, originals):
        assert np.abs(frame.astype(int) - np.rot90(original, turns)).mean() < 8
