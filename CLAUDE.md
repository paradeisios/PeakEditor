# PeakEditor — project context

## What this is
An interactive peak inspector/editor for physiological time series, built on top of
[NeuroKit2](https://neuropsychology.github.io/NeuroKit/) output.

Typical workflow of the researcher using it:
1. Acquire an electrophysiology / physiological recording (ECG, respiration, pupil, PPG, ...).
2. Clean it with NeuroKit2 (e.g. `nk.ecg_process`, `nk.rsp_process`). This returns a
   `signals` DataFrame with a cleaned-signal column (e.g. `ECG_Clean`, `RSP_Clean`) and a
   binary peak column (e.g. `ECG_R_Peaks`, `RSP_Peaks`; 1 = peak, 0 = not).
3. Peak detection is sometimes wrong, so the researcher opens PeakEditor to **delete** or
   **add** peaks by hand (moving = delete + add).
4. Get the corrected peaks back in the same NeuroKit2 format (binary column / indices) for
   further analysis (HRV, breathing rate, ...).

Keep the NeuroKit2 conventions as the input/output contract: one row per sample, binary peak
columns, sample indices (not seconds) as the ground truth for peak positions.

## Scope / access rules
- Work **only inside this folder** (`PeakEditor/`). Don't read or write files elsewhere.
- Next step: **publish as a library** together with the user (packaging, name, licence).
- Planned direction: **many time series** (multiple signals / channels / recordings in one
  session). Discuss the design before starting it. Single-signal speed work (windowed
  navigation, blitting) is done.

## Repository layout
- `editor.py` — the whole tool: one class, `PeakEditor`. Documentation lives in docstrings
  (class docstring = user reference), no inline comments.
- `examples.py` — ECG and RSP on simulated data; `# %%` cells, runs in VS Code / Jupyter
  (`%matplotlib qt`) or as `python examples.py` (QtAgg, blocking).
- `test_editor.py` — headless tests (Agg + simulated key/mouse events); run
  `python test_editor.py` in physio-env (no pytest). Run after every change.
- `README.md` — user documentation. `gif/edit.gif` is outdated (old mouse controls).
- `TODO.txt` — planned features.
- `.gitignore` ignores `__pycache__/`. No packaging or dependency file yet.

## How `PeakEditor` currently works (`editor.py`)
- `PeakEditor(signals, signal_column, peaks_column, sampling_rate, figsize, snap, snap_window, window,
  overview, debug)`; `peaks_column`
  is a str or a list of up to 9 binary columns (e.g. `["RSP_Peaks", "RSP_Troughs"]`). Each
  column is a marker type mapped to number key 1..N in list order, with its own colour/legend
  entry. Empty columns are allowed (annotate from scratch).
- State: `self.markers = {column: sorted sample indices}` is the single source of truth;
  x/y for plotting are derived (`timepoints[idx]`, `signal[idx]`), so markers always sit on
  the signal. `self.active` = currently selected type. One scatter per type (`self.scatters`).
- Controls: keys `1..N` select active type (title + legend show it; inactive types dimmed);
  key `a` adds the active type, snapped to the most extreme local max (or min) within
  `SNAP_RADIUS_PX` px of the cursor (zoom-dependent), capped at `snap_window` seconds
  (`"auto"`: per signal type from `SNAP_WINDOWS_S` by column name — ECG R 0.1, Q/S 0.04,
  P/T 0.08, PPG 0.15, RSP 1.0, unknown = no cap). `snap="auto"`: None for onsets/offsets,
  "min" for troughs and ECG Q/S, else "max"; both accept a per-column dict; key `d` removes the
  nearest marker of the active type within `PICK_RADIUS_PX` pixels. Keyboard only, by design:
  mouse click/drag and Ctrl/Alt+click were removed (the user prefers keys; clicks clashed with
  the toolbar zoom mode, which was the cause of "nothing works"). Keys work in any toolbar
  mode. `debug=True` prints raw key events.
- Navigation: opens on a window (`window="auto"`: 60 s if RSP, else 10 s); left/right
  arrows page by `PAGE_STEP` (0.9) windows, up/down halve/double the window; y is fitted to the
  visible data. matplotlib's default handler is re-wrapped per figure so its left/right
  (view history) bindings don't fire; other default keys (o, p, h, s, ...) still work.
- Overview (`overview=True`): second axes with a 1-row `pcolormesh` of instantaneous rate
  (60/diff of marker times) minus mean, for the active type; `RdBu_r`, symmetric robust scale
  fixed while editing, reset on type switch. Black box = visible window (synced via
  `xlim_changed`). Left click in it centres the view there.
- Speed: markers and heatmap are `animated=True` and blitted over a background cached on
  `draw_event`, so edits don't redraw the signal (2 h @ 1 kHz: ~14 ms/edit vs ~1.3 s before).
  `fig.savefig` is wrapped to include animated artists.
- Outputs take an optional `column`; with `column=None` they return a plain value for a
  single column, or a dict `{column: ...}` for several: `get_new_peaks()` (int mask),
  `get_peak_indices()`, `get_modified_peaks()` (x, y). `get_new_signals()` updates every
  column and adds `<column>_OLD` (int). Also `get_signal()`, `show()`.
  `save_signals(path, overwrite=False)` writes `get_new_signals()` as csv/tsv (+ .gz) by
  extension, no index; refuses to overwrite by default. The old aliases
  `peaks_column`, `scatter` and the unused `update_plot()` were removed.
  The sampling rate argument and attribute are `sampling_rate` (NeuroKit2 naming), not `sfreq`.
- Requires an interactive backend (Qt). The figure is non-blocking in IPython, so outputs must
  be read *after* editing is done.

## Known issues / limitations
- Performance: zoomed out wide (minutes+), each full redraw still draws every visible sample
  (~0.9 s for 2 h @ 1 kHz); no min/max decimation yet (discussed, postponed).
- Only one signal per editor instance.

## Environment
- Python from miniforge (`python3` → 3.14). numpy, pandas, matplotlib are installed in the
  base env; **neurokit2 is not installed there** — check which env the user runs before
  executing examples.
- The user's env is `physio-env` (`~/mambaforge/envs/physio-env/bin/python`), with neurokit2.
- Style: NumPy-style docstrings; `# %%` cell markers in `examples.py` only.
