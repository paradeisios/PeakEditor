# PeakEditor — project context

## What this is
An interactive peak inspector/editor for physiological time series, built on top of
[NeuroKit2](https://neuropsychology.github.io/NeuroKit/) output.

Typical workflow of the researcher using it:
1. Acquire an electrophysiology / physiological recording (ECG, respiration, pupil, PPG, ...).
2. Clean it with NeuroKit2 (e.g. `nk.ecg_process`, `nk.rsp_process`). This returns a
   `signals` DataFrame with a cleaned-signal column (e.g. `ECG_Clean`, `RSP_Clean`) and a
   binary peak column (e.g. `ECG_R_Peaks`, `RSP_Peaks`; 1 = peak, 0 = not).
3. Peak detection is sometimes wrong, so the researcher opens PeakEditor to **move**
   **delete** or **add** peaks by hand (moving = delete + add).
4. Get the corrected peaks back in the same NeuroKit2 format (binary column / indices) for
   further analysis (HRV, breathing rate, ...).

Keep the NeuroKit2 conventions as the input/output contract: one row per sample, binary peak
columns, sample indices (not seconds) as the ground truth for peak positions.

## Scope / access rules
- Work **only inside this folder** (`PeakEditor/`). Don't read or write files elsewhere.
- Planned direction: **restructure for speed and for many time series** (multiple signals /
  channels / recordings in one session). Don't start the restructure without discussing the
  design first; for now, small focused changes.

## Repository layout
- `editor.py` — the whole tool: one class, `PeakEditor`.
- `examples.py` — usage on synthetic ECG and RSP. It is a `# %%` cell file with an IPython
  magic (`%matplotlib qt`), so run it cell by cell in VS Code / Jupyter, not with `python`.
- `README.md` — user-facing quick example + `gif/edit.gif` demo.
- `TODO.txt` — planned features: extra plots (continuous HR, RR, RR amplitude); show BIDS
  events on the timeline.
- No packaging, tests, or dependency file yet.

## How `PeakEditor` currently works (`editor.py`)
- `PeakEditor(signals, signal_column, peaks_column, sfreq, figsize=(14, 8))`; `peaks_column`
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
- Outputs take an optional `column`; with `column=None` they return a plain value for a
  single column, or a dict `{column: ...}` for several: `get_new_peaks()` (int mask),
  `get_peak_indices()`, `get_modified_peaks()` (x, y). `get_new_signals()` updates every
  column and adds `<column>_OLD` (int). Also `get_signal()`, `show()`.
- Requires an interactive backend (Qt). The figure is non-blocking in IPython, so outputs must
  be read *after* editing is done.

## Known issues / limitations
- Performance: the full-length signal is drawn in a single axis with no downsampling or
  windowing, and `draw_idle()` redraws the whole figure after every edit (no blitting).
  This is slow for long, high-`sfreq` recordings — the main target of the planned restructure.
- Only one signal per editor instance.

## Environment
- Python from miniforge (`python3` → 3.14). numpy, pandas, matplotlib are installed in the
  base env; **neurokit2 is not installed there** — check which env the user runs before
  executing examples.
- Style: NumPy-style docstrings, `# %%` cell markers.
