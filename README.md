# PeakEditor

Interactive correction of peaks detected by [NeuroKit2](https://neuropsychology.github.io/NeuroKit/).

Even the best peak detection algorithms make mistakes: a missed R peak, a T wave taken for an R peak, a breath detected twice. PeakEditor shows the cleaned signal with its detected peaks and lets you add and remove them from the keyboard, then gives the corrected peaks back in NeuroKit2 format, ready for HRV, breathing rate or any other analysis.

![Example](gif/edit.gif)

## Requirements

- Python with `numpy`, `pandas`, `matplotlib` and `neurokit2`
- An interactive matplotlib backend (Qt: `PyQt5`, `PyQt6` or `PySide6`)

PeakEditor is a single file: copy `editor.py` next to your script or notebook and import it.

## Quick start

```python
import neurokit2 as nk
from editor import PeakEditor

ecg = nk.ecg_simulate(duration=300, sampling_rate=1000)
signals, info = nk.ecg_process(ecg, sampling_rate=1000)

editor = PeakEditor(signals, "ECG_Clean", "ECG_R_Peaks", sampling_rate=1000)
editor.show()
```

Correct the peaks in the window, then read the result:

```python
new_signals = editor.get_new_signals()   # signals with corrected ECG_R_Peaks (+ ECG_R_Peaks_OLD)
r_peaks = editor.get_peak_indices()      # corrected sample indices
editor.save_signals("sub-01_ecg_edited.tsv.gz")   # all signals, original and corrected peaks
```

In Jupyter or the VS Code interactive window, run `%matplotlib qt` first. The window does not block there, so read the results in a later cell, after editing. In a plain `python` script, `editor.show()` blocks until the window is closed.

See [`examples.py`](examples.py) for ECG and respiration examples.

## Controls

Click on the figure once so that it receives key presses. All keys work while the toolbar zoom or pan tool is on.

| Action | Key |
|---|---|
| Add a marker of the active type at the peak under the cursor | `a` |
| Remove the marker of the active type under the cursor | `d` |
| Select the active marker type | `1`, `2`, ... (order of `peaks_column`) |
| Next / previous window | right / left arrow |
| Shorter / longer window (zoom in / out) | up / down arrow |
| Jump to a time | click in the rate heatmap |

The figure title shows the active type and the controls. To move a peak, remove it with `d` and add it again with `a`. The other matplotlib shortcuts (`o` zoom, `p` pan, `h` home, `s` save, ...) still work.

## Adding peaks: snapping

`a` does not place the marker exactly under the cursor: it searches a short stretch of signal around the cursor and places the marker on its highest point (lowest point for troughs). The stretch is 25 pixels on each side of the cursor, so it follows the zoom, but never wider than a physiological limit chosen from the column name:

| Column | Limit (each side) | Snaps to | Why |
|---|---|---|---|
| ECG R peaks | 0.10 s | maximum | beats are at least 0.3 s apart; the T wave comes 0.2-0.4 s after R |
| ECG Q / S peaks | 0.04 s | minimum | within ~40 ms of the R peak |
| ECG P / T peaks | 0.08 s | maximum | waves are ~80-160 ms wide |
| PPG peaks | 0.15 s | maximum | the diastolic peak follows 0.25-0.4 s later |
| RSP peaks / troughs | 1.0 s | maximum / minimum | breaths are at least 2 s apart |
| other columns | none | maximum | |
| onsets / offsets | | nearest sample | not peaks |

Nothing is added, and a message is printed, when:

- the highest point is at the edge of the stretch: the cursor is on a slope and the peak is further away. Move the cursor closer to the peak;
- a marker of the same type already lies within the limit: two peaks cannot be that close.

Change this with `snap` and `snap_window` (see below).

## Rate heatmap

Below the signal, a heatmap covers the whole recording. It shows the instantaneous rate of the active marker type (60 / time between consecutive markers, in bpm or breaths per minute) minus its mean rate:

- **red**: faster than average. An extra (false) peak shows as a red patch.
- **blue**: slower than average. A missed peak shows as a blue patch.

Look for strong colours, click on them to jump there, and correct the peaks. The heatmap updates after every edit. Its colour scale stays fixed while you edit, so colours stay comparable, and is reset when you switch the active type. The black box shows the visible window.

## Long recordings

PeakEditor opens on a window of the recording (10 s, or 60 s for respiration) rather than the whole of it, and you page through it with the arrow keys. Adding or removing a peak redraws only the markers and the heatmap, so it takes milliseconds even for a recording of several hours. Zooming far out with the toolbar on a long recording is slower, because every sample in view is drawn.

## Several marker types

Pass a list of columns to edit several marker types together, e.g. respiration peaks and troughs. Press `1`, `2`, ... to choose which one `a` and `d` act on; the other types are dimmed.

```python
signals, info = nk.rsp_process(rsp, sampling_rate=1000)
editor = PeakEditor(signals, "RSP_Clean", ["RSP_Peaks", "RSP_Troughs"], sampling_rate=1000)
editor.show()

masks = editor.get_new_peaks()                     # {"RSP_Peaks": mask, "RSP_Troughs": mask}
troughs = editor.get_peak_indices("RSP_Troughs")   # one column
new_signals = editor.get_new_signals()
```

Marker columns may be empty (all zeros), to annotate a signal from scratch.

## Parameters

`PeakEditor(signals, signal_column, peaks_column, sampling_rate, ...)`

| Parameter | Default | Description |
|---|---|---|
| `signals` | | DataFrame with one row per sample, e.g. from `nk.ecg_process` |
| `signal_column` | | column to display, e.g. `"ECG_Clean"` |
| `peaks_column` | | binary marker column, or a list of up to 9 |
| `sampling_rate` | | sampling frequency (Hz) |
| `figsize` | `(14, 8)` | figure size (inches) |
| `snap` | `"auto"` | `"max"`, `"min"`, `None` (nearest sample), or a dict per column |
| `snap_window` | `"auto"` | limit of the snap search in seconds, `None` (no limit), or a dict per column |
| `window` | `"auto"` | initial window length (s) |
| `overview` | `True` | show the rate heatmap |
| `debug` | `False` | print every key event, to diagnose a key that does not respond |

## Outputs

With a single marker column, the methods return the value for that column. With several, they return a dict `{column: value}`, or the value for one column if you pass `column=...`.

| Method | Returns |
|---|---|
| `get_new_signals()` | copy of `signals` with the corrected marker columns, plus `<column>_OLD` with the original ones |
| `get_new_peaks(column=None)` | binary mask (0 / 1 per sample), NeuroKit2 format |
| `get_peak_indices(column=None)` | sorted sample indices |
| `get_modified_peaks(column=None)` | `(times in s, signal amplitudes)` |
| `save_signals(path, overwrite=False)` | writes `get_new_signals()` (original and edited markers) to `.csv` / `.tsv`, optionally `.gz`; returns the path |

The input DataFrame is never modified.

## Tests

```
python .tests/test_editor.py
```

The tests run without a window. They simulate key presses on synthetic ECG and respiration, run hundreds of random edits, and check after each one that every output matches the markers placed.

## License

PeakEditor is free software, licensed under the [GNU Affero General Public License v3.0 or later](LICENSE) (AGPL-3.0-or-later). You may use, modify and share it; if you distribute a modified version, or let others use it over a network, you must make its source code available under the same license.

## Contact

Please let me know if you find it useful, find a bug or have a suggestion: boulakispar@gmail.com
