# %%
"""
PeakEditor examples on simulated ECG and respiration.

Run cell by cell in VS Code / Jupyter (the editor window does not block, so
read the outputs after editing), or as a script: ``python examples.py`` (each
window blocks until it is closed).
"""
import matplotlib

try:
    get_ipython().run_line_magic("matplotlib", "qt")
except NameError:
    matplotlib.use("QtAgg")

import neurokit2 as nk

from editor import PeakEditor

# %% ECG: 5 minutes, R peaks
ecg = nk.ecg_simulate(duration=300, sampling_rate=1000, method="ecgsyn")
signals, info = nk.ecg_process(ecg, sampling_rate=1000)

editor = PeakEditor(signals, "ECG_Clean", "ECG_R_Peaks", sfreq=1000)
editor.show()

# %% ECG results (after editing)
r_peaks = editor.get_peak_indices()
new_signals = editor.get_new_signals()
editor.save_signals("ecg_edited.tsv.gz", overwrite=True)

# %% Respiration: 5 minutes, peaks (key 1) and troughs (key 2)
rsp = nk.rsp_simulate(duration=300, sampling_rate=1000, method="breathmetrics")
signals, info = nk.rsp_process(rsp, sampling_rate=1000)

editor = PeakEditor(signals, "RSP_Clean", ["RSP_Peaks", "RSP_Troughs"], sfreq=1000)
editor.show()

# %% Respiration results (after editing): one entry per column
masks = editor.get_new_peaks()
troughs = editor.get_peak_indices("RSP_Troughs")
new_signals = editor.get_new_signals()
