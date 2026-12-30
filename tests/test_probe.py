import json
import subprocess
from fractions import Fraction

import pytest

from venhance import probe as probe_mod
from venhance.probe import FfmpegNotFoundError, _parse_rate, probe


def test_reads_video_metadata(clips):
    info = probe(clips["av"])
    assert (info.width, info.height) == (96, 64)
    assert info.fps == 30
    assert info.nb_frames == 6
    assert info.duration == pytest.approx(0.2, abs=0.01)
    assert (info.codec, info.pix_fmt) == ("h264", "yuv420p")
    assert info.has_audio
    assert not info.is_vfr


def test_reports_missing_audio(clips):
    assert not probe(clips["silent"]).has_audio


def test_color_tags(clips):
    tagged = probe(clips["bt709"])
    assert (
        tagged.color_space, tagged.color_primaries, tagged.color_trc, tagged.color_range
    ) == ("bt709", "bt709", "bt709", "tv")
    untagged = probe(clips["silent"])
    assert untagged.color_space is None
    assert untagged.color_primaries is None
    assert untagged.color_trc is None


def test_vfr_uses_average_rate(clips):
    info = probe(clips["vfr"])
    assert info.is_vfr
    assert 0 < info.fps < 30
    assert info.nb_frames == 6


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "missing.mp4")


def test_unreadable_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        probe(bad)


def test_missing_ffprobe(clips, monkeypatch):
    monkeypatch.setattr(probe_mod.shutil, "which", lambda name: None)
    with pytest.raises(FfmpegNotFoundError, match="brew install ffmpeg"):
        probe(clips["av"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("30000/1001", Fraction(30000, 1001)),
        ("25", Fraction(25)),
        ("1/2", Fraction(1, 2)),
        ("0/1", None),
        ("abc", None),
        (None, None),
    ],
)
def test_parse_rate(text, expected):
    assert _parse_rate(text) == expected


def probe_json(monkeypatch, path, stream, fmt=None):
    """Runs probe() against a hand-written ffprobe result."""
    data = {
        "streams": [{"codec_type": "video", "width": 96, "height": 64, **stream}],
        "format": fmt or {},
    }
    result = subprocess.CompletedProcess([], 0, json.dumps(data), "")
    monkeypatch.setattr(probe_mod.subprocess, "run", lambda *args, **kwargs: result)
    return probe(path)


def test_frame_count_is_estimated_from_the_duration(clips):
    info = probe(clips["no_count"])
    assert info.duration == pytest.approx(0.2, abs=0.01)
    assert info.nb_frames == 6


def test_unknown_length(clips):
    info = probe(clips["raw"])
    assert info.duration is None
    assert info.nb_frames is None


@pytest.mark.parametrize("missing", [{}, {"duration": "N/A", "nb_frames": "N/A"}])
def test_missing_fields_fall_back(clips, monkeypatch, missing):
    info = probe_json(
        monkeypatch, clips["av"],
        {"r_frame_rate": "25/1", "avg_frame_rate": "0/0", **missing}, {"duration": "2.0"},
    )
    assert info.fps == 25
    assert not info.is_vfr
    assert (info.duration, info.nb_frames) == (2.0, 50)
    assert (info.codec, info.pix_fmt) == ("?", "?")


def test_stream_values_win_over_estimates(clips, monkeypatch):
    info = probe_json(
        monkeypatch, clips["av"], {"r_frame_rate": "25/1", "duration": "1.0", "nb_frames": "7"},
        {"duration": "2.0"},
    )
    assert (info.duration, info.nb_frames) == (1.0, 7)


def test_unknown_frame_rate(clips, monkeypatch):
    with pytest.raises(ValueError, match="cannot determine frame rate"):
        probe_json(monkeypatch, clips["av"], {"r_frame_rate": "0/0"})


@pytest.mark.parametrize("value", ["unknown", "unspecified", "N/A"])
def test_unknown_color_tags_are_dropped(clips, monkeypatch, value):
    info = probe_json(
        monkeypatch, clips["av"], {"r_frame_rate": "25/1", "color_space": value}
    )
    assert info.color_space is None
