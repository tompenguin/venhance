from fractions import Fraction

from venhance import timemap


def collect(n_src: int, src: Fraction, dst: Fraction):
    out = []
    for pair in range(n_src - 1):
        out.extend(timemap.plan_pair(pair, len(out), src, dst))
    out.extend(timemap.plan_tail(n_src - 1, len(out), src, dst))
    return out


def test_exact_2x():
    frames = collect(4, Fraction(30), Fraction(60))
    # 4 src frames -> 8 out frames: copy,mid,copy,mid,copy,mid,copy(last),dup(last)
    assert len(frames) == 8
    assert [f.index for f in frames] == list(range(8))
    assert [(f.pair, f.t) for f in frames] == [
        (0, 0), (0, Fraction(1, 2)),
        (1, 0), (1, Fraction(1, 2)),
        (2, 0), (2, Fraction(1, 2)),
        (3, 0),  # snapped to source frame 3 by plan_pair(pair=2)
        (3, 0),  # tail duplicate
    ]
    assert sum(f.needs_interp for f in frames) == 3


def test_total_matches_plan_for_various_ratios():
    cases = [
        (10, Fraction(30), Fraction(60)),
        (10, Fraction(24), Fraction(60)),  # 2.5x
        (7, Fraction(30000, 1001), Fraction(60)),  # 29.97 -> 60
        (5, Fraction(25), Fraction(30)),
    ]
    for n_src, src, dst in cases:
        frames = collect(n_src, src, dst)
        assert len(frames) == timemap.total_output_frames(n_src, src, dst)
        assert [f.index for f in frames] == list(range(len(frames)))
        # duration preserved within one output frame
        assert abs(len(frames) / dst - n_src / src) < 1 / dst


def test_copies_reference_valid_source_frames():
    frames = collect(10, Fraction(24), Fraction(60))
    for f in frames:
        assert 0 <= f.pair <= 9
        assert 0 <= f.t < 1
        if not f.needs_interp:
            assert f.t <= timemap.EPS


def test_no_upsample_needed_below_ratio_two():
    # 25 -> 30: most output frames are interpolated at fractional t
    frames = collect(6, Fraction(25), Fraction(30))
    ts = {f.t for f in frames if f.needs_interp}
    assert ts == {Fraction(1, 6), Fraction(2, 6), Fraction(3, 6), Fraction(4, 6), Fraction(5, 6)}


def test_near_exact_positions_snap_to_source_frames():
    # 30.0001 -> 60 drifts slightly off the source frames
    src, dst = Fraction(300001, 10000), Fraction(60)
    frames = collect(5, src, dst)
    assert [f.pair for f in frames if not f.needs_interp][:5] == [0, 1, 2, 3, 4]
    assert all(f.t == 0 for f in frames if not f.needs_interp)
    just_below = list(timemap.plan_pair(0, 1, Fraction(9999, 10000), Fraction(1)))
    assert [(f.pair, f.t) for f in just_below] == [(1, 0)]


def test_snapping_tolerance_is_a_thousandth_of_a_frame():
    def first(position):
        return next(timemap.plan_pair(0, 1, position, Fraction(1)))

    thousandth = Fraction(1, 1000)
    assert [(f.pair, f.t) for f in (first(thousandth), first(1 - thousandth))] == [(0, 0), (1, 0)]
    for position in (2 * thousandth, 1 - 2 * thousandth):
        assert first(position).t == position
        assert first(position).needs_interp
    assert not timemap.OutputFrame(0, 0, thousandth).needs_interp
    assert not timemap.OutputFrame(0, 0, 1 - thousandth).needs_interp
