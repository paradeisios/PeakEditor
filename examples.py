# SPDX-License-Identifier: AGPL-3.0-or-later
# %%
import matplotlib

try:
    get_ipython().run_line_magic("matplotlib", "qt")
except NameError:
    matplotlib.use("QtAgg")

import neurokit2 as nk

from peakeditor import PeakEditor

# %%
sampling_rate = 1000
duration = 300
noise = 0.2

# %% ECG
ecg = nk.ecg_simulate(duration=duration, noise=noise, sampling_rate=sampling_rate)
signals, info = nk.ecg_process(ecg, sampling_rate=sampling_rate)
ecg_editor = PeakEditor(
    signals, "ECG_Clean", "ECG_R_Peaks", sampling_rate=sampling_rate
)
ecg_editor.show()

# %% Respiration (key 1: peaks, key 2: troughs)
rsp = nk.rsp_simulate(duration=duration, noise=noise, sampling_rate=sampling_rate)
signals, info = nk.rsp_process(rsp, sampling_rate=sampling_rate)
rsp_editor = PeakEditor(
    signals, "RSP_Clean", ["RSP_Peaks", "RSP_Troughs"], sampling_rate=sampling_rate
)
rsp_editor.show()

# %% Save original and edited peaks (after editing)
ecg_editor.save_signals("ecg_edited.tsv.gz", overwrite=True)
rsp_editor.save_signals("rsp_edited.tsv.gz", overwrite=True)
