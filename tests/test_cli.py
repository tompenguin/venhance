import re
from fractions import Fraction
from pathlib import Path

import pytest
from typer.testing import CliRunner

from venhance import __version__, interpolate, models, pipeline, upscale
from venhance.cli import app
from venhance.probe import probe


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")

    def invoke(*args):
        result = CliRunner().invoke(app, [str(a) for a in args])
        text = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
        return result.exit_code, " ".join(text.split())

    return invoke


def capture(monkeypatch, module, name):
    calls = []
    monkeypatch.setattr(module, name, lambda *args: calls.append(args))
    return calls


def test_version(cli):
    assert cli("--version") == (0, f"venhance {__version__}")


def test_probe_failure(cli, clips):
    code, out = cli("probe", clips["audio"])
    assert code == 1
    assert "error: no video stream" in out


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["interp"], "exactly one"),
        (["interp", "--fps", "60", "--factor", "2"], "exactly one"),
        (["interp", "--fps", "24"], "not greater"),
        (["upscale", "--scale", "5"], "at most 4"),
        (["upscale", "--model", "nope"], "unknown super-resolution model"),
        (["run", "--fps", "60", "--sr-model", "nope"], "unknown super-resolution model"),
    ],
)
def test_invalid_options_exit_1(cli, clips, args, message):
    code, out = cli(args[0], clips["av"], *args[1:])
    assert code == 1
    assert "error:" in out and message in out


def test_unsupported_codec(cli, clips, tmp_path, fake_models):
    code, out = cli(
        "upscale", clips["av"], "--codec", "vp9", "--device", "cpu", "-o", tmp_path / "o.mp4"
    )
    assert code == 1
    assert "unsupported codec: vp9" in out


def test_defaults(cli, clips, monkeypatch):
    interp = capture(monkeypatch, interpolate, "run_interp")
    up = capture(monkeypatch, upscale, "run_upscale")
    run = capture(monkeypatch, pipeline, "run_pipeline")
    for command in ("interp", "upscale", "run"):
        assert cli(command, clips["av"])[0] == 0
    assert interp == [(clips["av"], None, interpolate.InterpOptions())]
    assert up == [(clips["av"], None, upscale.UpscaleOptions())]
    assert run == [(clips["av"], None, pipeline.RunOptions())]


def test_models_download(cli, fake_models):
    code, out = cli("models", "download", "realesr-anime")
    assert code == 0
    assert "OK" in out
    code, out = cli("models", "download", "nope")
    assert code == 1
    assert "unknown model" in out


def test_no_arguments_shows_the_commands(cli):
    out = cli()[1]
    assert all(c in out for c in ("probe", "interp", "upscale", "run", "models"))
    out = cli("models")[1]
    assert "list" in out and "download" in out


@pytest.mark.parametrize(
    ("clip", "rows"),
    [
        ("av", ["│ path │ /", "codec │ h264 (yuv420p)", "resolution │ 96x64", "fps │ 30.000 (30) │",
                "duration │ 0.20s", "frames │ 6 │", "audio │ yes │"]),
        ("vfr", ["(VFR: average) │", "audio │ no │"]),
        ("raw", ["duration │ ? ", "frames │ ? "]),
    ],
)
def test_probe(cli, clips, clip, rows):
    code, out = cli("probe", clips[clip])
    assert code == 0
    assert str(clips[clip]) in out
    for row in rows:
        assert row in out


@pytest.mark.parametrize("command", ["probe", "interp", "upscale", "run"])
def test_input_must_be_an_existing_file(cli, tmp_path, command):
    code, out = cli(command, tmp_path / "missing.mp4")
    assert code == 2
    assert "does not exist" in out
    code, out = cli(command, tmp_path)
    assert code == 2
    assert "is a directory" in out


@pytest.mark.parametrize("command", ["interp", "run"])
@pytest.mark.parametrize("option", ["--fps", "--factor"])
@pytest.mark.parametrize(
    ("value", "message"), [("abc", "cannot parse {} value"), ("0", "{} must be positive")]
)
def test_bad_rate(cli, clips, command, option, value, message):
    code, out = cli(command, clips["av"], option, value)
    assert code == 2
    assert message.format(option) in out


@pytest.mark.parametrize("text", ["1/2", "0.5"])
def test_rate_below_one_is_parsed(cli, clips, monkeypatch, text):
    calls = capture(monkeypatch, interpolate, "run_interp")
    assert cli("interp", clips["av"], "--factor", text)[0] == 0
    assert calls[0][2].factor == Fraction(1, 2)


COMMANDS = {
    "interp": (interpolate, "run_interp", interpolate.InterpOptions),
    "upscale": (upscale, "run_upscale", upscale.UpscaleOptions),
    "run": (pipeline, "run_pipeline", pipeline.RunOptions),
}


@pytest.mark.parametrize("command", COMMANDS)
def test_quality_range(cli, clips, monkeypatch, command):
    calls = capture(monkeypatch, *COMMANDS[command][:2])
    codes = [cli(command, clips["av"], "--quality", q)[0] for q in (0, 1, 100, 101)]
    assert codes == [2, 0, 0, 2]
    assert [c[2].quality for c in calls] == [1, 100]


@pytest.mark.parametrize(
    ("command", "args", "expected"),
    [
        (
            "interp",
            ["--fps", "60000/1001", "--model", "rife-v4.26", "--scene-threshold", "0.3"],
            {"fps": Fraction(60000, 1001), "model": "rife-v4.26", "scene_threshold": 0.3},
        ),
        ("interp", ["--factor", "2.5"], {"factor": Fraction(5, 2)}),
        (
            "upscale",
            ["--scale", "1.5", "--model", "realesr-anime", "--tile", "256"],
            {"scale": 1.5, "model": "realesr-anime", "tile": 256},
        ),
        (
            "run",
            ["--fps", "60", "--scale", "1.5", "--interp-model", "rife-v4.26",
             "--sr-model", "realesr-anime", "--scene-threshold", "0", "--tile", "256"],
            {"fps": Fraction(60), "scale": 1.5, "interp_model": "rife-v4.26",
             "sr_model": "realesr-anime", "scene_threshold": 0, "tile": 256},
        ),
        ("run", ["--factor", "3/2"], {"factor": Fraction(3, 2)}),
    ],
)
@pytest.mark.parametrize("output", ["-o", "--output"])
def test_options_are_forwarded(cli, clips, monkeypatch, command, args, expected, output):
    module, name, options = COMMANDS[command]
    calls = capture(monkeypatch, module, name)
    common = ["--codec", "prores", "--quality", "80", "--fp32", "--device", "mps"]
    code, out = cli(command, clips["av"], *args, *common, output, "out.mov")
    assert code == 0, out
    assert calls == [(
        clips["av"], Path("out.mov"),
        options(**expected, codec="prores", quality=80, fp16=False, device="mps"),
    )]


@pytest.mark.parametrize(
    ("args", "summary", "progress", "expected"),
    [
        (["interp", "--fps", "60"], "96x64 30fps -> 60fps", "/12 ", (96, 64, 60, 12)),
        (["upscale", "--scale", "2"], "96x64 -> 192x128", "6/6 ", (192, 128, 30, 6)),
        (["run", "--factor", "2"], "96x64 30fps -> 192x128 60fps", "/12 ", (192, 128, 60, 12)),
    ],
)
def test_end_to_end(
    cli, clips, tmp_path, fake_models, software_encoder, args, summary, progress, expected
):
    out = tmp_path / "out.mp4"
    code, text = cli(args[0], clips["av"], *args[1:], "--device", "cpu", "-o", out)
    assert code == 0, text
    assert summary in text
    assert progress in text
    assert "device: cpu (fp32)" in text
    assert "done" in text
    assert "VFR" not in text
    info = probe(out)
    assert (info.width, info.height, info.fps, info.nb_frames) == expected


@pytest.mark.parametrize("command", ["interp", "run"])
def test_input_of_unknown_length(
    cli, clips, tmp_path, fake_models, software_encoder, command
):
    out = tmp_path / "out.mp4"
    code, text = cli(command, clips["raw"], "--factor", "2", "--device", "cpu", "-o", out)
    assert code == 0, text
    assert probe(out).nb_frames >= 10


@pytest.mark.parametrize("command", ["interp", "run"])
def test_vfr_input_is_announced(
    cli, clips, tmp_path, fake_models, software_encoder, command
):
    code, text = cli(
        command, clips["vfr"], "--factor", "2", "--device", "cpu", "-o", tmp_path / "o.mp4"
    )
    assert code == 0, text
    assert "Input is VFR" in text


@pytest.mark.parametrize("command", COMMANDS)
def test_interrupt_exits_130(cli, clips, monkeypatch, command):
    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(*COMMANDS[command][:2], interrupted)
    code, out = cli(command, clips["av"])
    assert code == 130
    assert "incomplete" in out


def test_models_list(cli, fake_models):
    code, out = cli("models", "list")
    assert code == 0
    assert re.search("name ┃ kind ┃ file ┃ downloaded ┃", out)
    for row in (
        "rife-v4.7 (default) │ interp │ rife47.pth │ ✓ │",
        "rife-v4.26 │ interp │ rife426.pth │ - │",
        "realesr-general (default) │ upscale │ realesr-general-x4v3.pth │ ✓ │",
        "realesr-anime │ upscale │ realesr-animevideov3.pth │ ✓ │",
        "realesrgan-x4plus │ upscale │ RealESRGAN_x4plus.pth │ ✓ │",
    ):
        assert row in out


def test_errors_go_to_stderr(clips):
    result = CliRunner().invoke(app, ["interp", str(clips["av"])])
    assert "error:" in result.stderr
    assert "error:" not in result.stdout
