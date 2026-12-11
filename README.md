# PeakEditor

Interactive correction of peaks detected by [NeuroKit2](https://neuropsychology.github.io/NeuroKit/).

Even the best peak detection algorithms make mistakes: a missed R peak, a T wave taken for an R peak, a breath detected twice. PeakEditor shows the cleaned signal with its detected peaks and lets you add and remove them from the keyboard, then gives the corrected peaks back in NeuroKit2 format, ready for HRV, breathing rate or any other analysis.

![Example](.gif/edit.gif)

## Installation

```
pip install "peakeditor @ git+https://github.com/paradeisios/PeakEditor"
```

| Requirement | Minimum version |
|---|---|
| Python | 3.9 |
| numpy | 1.21 |
| pandas | 1.3 |
| matplotlib | 3.5 |
| Qt toolkit: PyQt5, PyQt6 or PySide6 (for the window) | any |
| neurokit2 (to produce the input; optional) | any |

## Quick start

```python
import neurokit2 as nk
from peakeditor import PeakEditor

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

## License

PeakEditor is free software, licensed under the [GNU Affero General Public License v3.0 or later](LICENSE) (AGPL-3.0-or-later). You may use, modify and share it; if you distribute a modified version, or let others use it over a network, you must make its source code available under the same license.

## Contact

Please let me know if you find it useful, find a bug or have a suggestion: boulakispar@gmail.com
