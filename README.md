# PeakEditor

Interactive correction of peaks detected by [NeuroKit2](https://neuropsychology.github.io/NeuroKit/).

Even the best peak detection algorithms make mistakes: a missed R peak, a T wave taken for an R peak, a breath detected twice. PeakEditor shows the cleaned signal with its detected peaks and lets you add and remove them from the keyboard, then gives the corrected peaks back in NeuroKit2 format, ready for HRV, breathing rate or any other analysis.

![Example](.gif/edit.gif)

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



## Rate heatmap

Below the signal, a heatmap covers the whole recording. It shows the instantaneous rate of the active marker type (60 / time between consecutive markers, in bpm or breaths per minute) minus its mean rate:

- **red**: faster than average. An extra (false) peak shows as a red patch.
- **blue**: slower than average. A missed peak shows as a blue patch.

Look for strong colours, click on them to jump there, and correct the peaks. The heatmap updates after every edit. Its colour scale stays fixed while you edit, so colours stay comparable, and is reset when you switch the active type. The black box shows the visible window.


## License

PeakEditor is free software, licensed under the [GNU Affero General Public License v3.0 or later](LICENSE) (AGPL-3.0-or-later). You may use, modify and share it; if you distribute a modified version, or let others use it over a network, you must make its source code available under the same license.

## Contact

Please let me know if you find it useful, find a bug or have a suggestion: boulakispar@gmail.com
