# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Tests for PeakEditor, run headless (Agg backend) with simulated key presses
and clicks.

After every edit of a random session, every output must match the markers
actually placed, in NeuroKit2 format. Run in an environment with numpy,
pandas, matplotlib and neurokit2:

    python .tests/test_editor.py
"""
import contextlib
import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from matplotlib.backend_bases import KeyEvent, MouseEvent

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from editor import PeakEditor


def press(ed, key, sample=None):
    """Press `key`, with the cursor on the signal at `sample` if given."""
    canvas = ed.fig.canvas
    canvas.draw()
    x = y = None
    if sample is not None:
        x, y = ed.ax.transData.transform((ed.timepoints[sample], ed.signal[sample]))
    with contextlib.redirect_stdout(io.StringIO()):
        canvas.callbacks.process(
            "key_press_event", KeyEvent("key_press_event", canvas, key, x=x, y=y)
        )


def check_outputs(ed, signals, signals_before, expected):
    """Assert that state and every output agree with `expected` {column: set}."""
    n = len(signals)
    for col, ref in expected.items():
        ref = np.array(sorted(ref), dtype=int)
        idx = ed.markers[col]
        assert np.issubdtype(idx.dtype, np.integer), f"{col}: dtype {idx.dtype}"
        assert np.array_equal(idx, ref), f"{col}: markers differ from expected"
        assert np.all(np.diff(idx) > 0), f"{col}: markers not sorted / unique"
        assert idx.size == 0 or (idx[0] >= 0 and idx[-1] < n), f"{col}: out of range"

        assert np.array_equal(ed.get_peak_indices(col), ref)
        mask = ed.get_new_peaks(col)
        assert mask.shape == (n,) and set(np.unique(mask)) <= {0, 1}
        assert np.array_equal(np.flatnonzero(mask), ref)
        times, amplitudes = ed.get_modified_peaks(col)
        assert np.allclose(times, ref / ed.sampling_rate)
        assert np.array_equal(amplitudes, ed.signal[ref])

    out = ed.get_new_signals()
    assert out.index.equals(signals.index)
    for col, ref in expected.items():
        assert np.array_equal(np.flatnonzero(out[col].values), sorted(ref)), col
        assert np.array_equal(
            out[f"{col}_OLD"].values, signals_before[col].values.astype(int)
        ), f"{col}_OLD differs from the original markers"
    others = [c for c in signals.columns if c not in expected]
    pd.testing.assert_frame_equal(out[others], signals[others])
    pd.testing.assert_frame_equal(signals, signals_before, obj="input DataFrame")


def random_session(signals, signal_column, columns, sfreq, n_ops=300, seed=0):
    """
    Random type switches, adds and deletes at random zoom levels (2-60 s),
    each checked against a set model. Returns (adds, deletes, refused adds).
    """
    rng = np.random.default_rng(seed)
    before = signals.copy(deep=True)
    ed = PeakEditor(signals, signal_column, columns, sampling_rate=sfreq)
    n = len(signals)
    expected = {c: set(np.flatnonzero(signals[c].values)) for c in columns}
    check_outputs(ed, signals, before, expected)

    n_add = n_del = n_refused = 0
    for _ in range(n_ops):
        span = rng.uniform(2, 60)
        start = rng.uniform(0, max(n / sfreq - span, 0))
        ed.ax.set_xlim(start, start + span)
        lo, hi = int(start * sfreq), min(int((start + span) * sfreq), n - 1)

        op = rng.choice(["switch", "add", "delete"], p=[0.1, 0.45, 0.45])
        if op == "switch":
            k = int(rng.integers(len(columns)))
            press(ed, str(k + 1), lo)
            assert ed.active == columns[k]
            continue

        col = ed.active
        old = set(expected[col])
        if op == "add":
            cursor = int(rng.integers(lo, hi))
            press(ed, "a", cursor)
            new = set(ed.markers[col].tolist())
            added = new - old
            assert old <= new and len(added) <= 1, "add changed more than one marker"
            if added:
                (sample,) = added
                window = ed.snap_window[col]
                if window is not None:
                    assert abs(sample - cursor) <= round(window * sfreq), "snapped too far"
                v = {"max": 1, "min": -1}[ed.snap[col]] * ed.signal
                if 0 < sample < n - 1:
                    assert v[sample] >= max(v[sample - 1], v[sample + 1]), "not on a peak"
                n_add += 1
            else:
                n_refused += 1
        else:
            visible = sorted(s for s in old if lo <= s <= hi)
            if not visible:
                continue
            target = int(rng.choice(visible))
            press(ed, "d", target)
            new = set(ed.markers[col].tolist())
            assert new < old and len(old - new) == 1, "delete must remove exactly one"
            (removed,) = old - new
            xy = ed.ax.transData.transform(
                [[ed.timepoints[s], ed.signal[s]] for s in (target, removed)]
            )
            assert np.hypot(*(xy[0] - xy[1])) <= ed.PICK_RADIUS_PX, "removed a far marker"
            n_del += 1
        expected[col] = new

        window = ed.snap_window[col]
        if window is not None:
            original = set(np.flatnonzero(before[col].values))
            idx = ed.markers[col]
            for i in np.flatnonzero(np.diff(idx) <= round(window * sfreq)):
                assert {idx[i], idx[i + 1]} <= original, (
                    f"near-duplicate markers {idx[i]}, {idx[i + 1]}"
                )
        for other in columns:
            if other != col:
                assert set(ed.markers[other].tolist()) == expected[other], (
                    f"editing {col} changed {other}"
                )
        check_outputs(ed, signals, before, expected)

    plt.close(ed.fig)
    return n_add, n_del, n_refused


def test_edge_cases():
    """Empty column, first / last sample, duplicate add, delete with no markers."""
    signals = pd.DataFrame({"S": np.sin(np.linspace(0, 20 * np.pi, 2000)), "P": 0})
    before = signals.copy(deep=True)
    ed = PeakEditor(signals, "S", "P", sampling_rate=100, snap=None)
    ed.ax.set_xlim(0, 20)
    press(ed, "d", 500)
    check_outputs(ed, signals, before, {"P": set()})
    for sample in (0, 1999, 0):
        press(ed, "a", sample)
    check_outputs(ed, signals, before, {"P": {0, 1999}})
    press(ed, "d", 0)
    press(ed, "d", 1999)
    check_outputs(ed, signals, before, {"P": set()})
    plt.close(ed.fig)


def test_save_signals():
    """save_signals writes old and new markers; csv / tsv / gz; no silent overwrite."""
    import tempfile
    from pathlib import Path

    signals = pd.DataFrame({"S": np.sin(np.linspace(0, 20 * np.pi, 2000)), "P": 0})
    signals.loc[[25, 225, 425], "P"] = 1
    ed = PeakEditor(signals, "S", "P", sampling_rate=100)
    press(ed, "d", 225)
    expected = ed.get_new_signals()
    assert expected["P"].sum() == 2 and expected["P_OLD"].sum() == 3

    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
        for name, sep in [("a.csv", ","), ("a.tsv", "\t"), ("a.tsv.gz", "\t"), ("a.CSV.gz", ",")]:
            path = ed.save_signals(Path(folder) / name)
            pd.testing.assert_frame_equal(pd.read_csv(path, sep=sep), expected, obj=name)

        path = Path(folder) / "a.csv"
        for call, error in [
            (lambda: ed.save_signals(path), FileExistsError),
            (lambda: ed.save_signals(Path(folder) / "a.xlsx"), ValueError),
            (lambda: ed.save_signals(Path(folder) / "a"), ValueError),
        ]:
            try:
                call()
            except error:
                continue
            raise AssertionError(f"expected {error.__name__}")
        ed.save_signals(path, overwrite=True)
    plt.close(ed.fig)


def test_invalid_arguments():
    """Bad inputs raise ValueError."""
    signals = pd.DataFrame({"S": np.zeros(100), "P": 0})
    bad = [
        dict(signals=signals.values),
        dict(signal_column="missing"),
        dict(peaks_column="missing"),
        dict(peaks_column=["P", "P"]),
        dict(peaks_column=[]),
        dict(snap="peak"),
        dict(snap_window=-1),
        dict(window=0),
        dict(sampling_rate=0),
        dict(snap={"Q": "max"}),
    ]
    for kwargs in bad:
        args = dict(signals=signals, signal_column="S", peaks_column="P", sampling_rate=100)
        args.update(kwargs)
        try:
            PeakEditor(**args)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {kwargs}")
    plt.close("all")


def test_navigation_and_overview():
    """Paging and zoom, heatmap values, click to jump, savefig."""
    sfreq, n = 100, 100 * 120
    t = np.arange(n) / sfreq
    signals = pd.DataFrame({"ECG_Clean": np.sin(2 * np.pi * t), "ECG_R_Peaks": 0})
    signals.loc[np.arange(25, n, 100), "ECG_R_Peaks"] = 1
    ed = PeakEditor(signals, "ECG_Clean", "ECG_R_Peaks", sampling_rate=sfreq)

    def xlim():
        return tuple(np.round(ed.ax.get_xlim(), 6))

    assert xlim() == (0, 10), "ECG opens on a 10 s window"
    steps = [
        ("right", (9, 19)),
        ("left", (0, 10)),
        ("left", (0, 10)),
        ("up", (2.5, 7.5)),
        ("down", (0, 10)),
        ("down", (0, 20)),
        ("up", (5, 15)),
    ]
    for key, expected in steps:
        press(ed, key)
        assert xlim() == expected, f"after {key}: {xlim()} != {expected}"
    for _ in range(20):
        press(ed, "right")
    assert xlim() == (110, 120), "paging stops at the end"
    assert (ed._view_box.get_x(), ed._view_box.get_width()) == (110, 10)

    assert np.allclose(ed._overview_mesh.get_array(), 0), "constant rate, no deviation"
    press(ed, "d", 25 + 100 * 115)
    deviation = np.asarray(ed._overview_mesh.get_array()).ravel()
    rate = 60 / np.diff(ed.markers["ECG_R_Peaks"] / sfreq)
    assert np.allclose(deviation, rate - rate.mean())
    assert deviation.argmin() == np.argmax(np.diff(ed.markers["ECG_R_Peaks"]))
    assert f"({rate.mean():.1f} bpm)" in ed._overview_title.get_text()

    ed.fig.canvas.draw()
    x, y = ed.ax_overview.transData.transform((50, 0.5))
    ed.fig.canvas.callbacks.process(
        "button_press_event", MouseEvent("button_press_event", ed.fig.canvas, x, y, button=1)
    )
    assert xlim() == (45, 55), "click in heatmap centres the view"

    ed.fig.savefig(io.BytesIO(), format="png")
    assert all(sc.get_animated() for sc in ed.scatters.values())

    rsp = pd.DataFrame({"RSP_Clean": np.sin(t), "RSP_Peaks": 0})
    rsp_editor = PeakEditor(rsp, "RSP_Clean", "RSP_Peaks", sampling_rate=sfreq)
    assert rsp_editor.ax.get_xlim() == (0, 60), "RSP opens on a 60 s window"
    plt.close("all")


if __name__ == "__main__":
    test_edge_cases()
    print("edge cases: OK")
    test_invalid_arguments()
    print("invalid arguments: OK")
    test_save_signals()
    print("save signals: OK")
    test_navigation_and_overview()
    print("navigation / overview: OK")

    ecg, _ = nk.ecg_process(
        nk.ecg_simulate(duration=120, sampling_rate=500, random_state=1), sampling_rate=500
    )
    counts = random_session(ecg, "ECG_Clean", ["ECG_R_Peaks"], 500, seed=1)
    print("ECG random session (adds, deletes, refused adds):", counts)

    rsp, _ = nk.rsp_process(
        nk.rsp_simulate(duration=180, sampling_rate=100, random_state=2), sampling_rate=100
    )
    counts = random_session(rsp, "RSP_Clean", ["RSP_Peaks", "RSP_Troughs"], 100, seed=2)
    print("RSP random session (adds, deletes, refused adds):", counts)
    print("All checks passed.")
