# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# %%
class PeakEditor:

    # Colours assigned to marker types in order (type 1, type 2, ...).
    COLORS = [
        "red",
        "tab:blue",
        "tab:green",
        "tab:orange",
        "tab:purple",
        "tab:brown",
        "tab:pink",
        "tab:olive",
        "tab:cyan",
    ]

    # Pixel radius for removing a marker with 'd'.
    PICK_RADIUS_PX = 10

    # Half-width (pixels) of the window around the cursor searched for a peak
    # when adding with 'a'. In pixels so it follows the zoom level: what you
    # see around the cursor is what is searched.
    SNAP_RADIUS_PX = 25

    # Maximum half-width (seconds) of that search window, by column name
    # (case-insensitive substring, first match wins). Caps the zoom-based
    # window so that, zoomed out, it cannot reach a neighbouring beat/breath.
    # Each value stays below half of the shortest physiological interval
    # between two events of the same type:
    SNAP_WINDOWS_S = [
        # ECG Q / S: deflections within ~40 ms of the R peak (QRS ~80-120 ms).
        ("ecg_q_", 0.04),
        ("ecg_s_", 0.04),
        # ECG P / T: waves ~80-160 ms wide; T peak ~200-400 ms after R.
        ("ecg_p_", 0.08),
        ("ecg_t_", 0.08),
        # ECG R: RR >= 0.3 s even at 200 bpm; +-100 ms covers the QRS and
        # misses the T wave and the neighbouring beats.
        ("ecg", 0.10),
        # PPG systolic peak: the diastolic peak / dicrotic notch follows
        # ~250-400 ms later; beats >= 0.3 s apart.
        ("ppg", 0.15),
        # Respiration: 6-30 breaths/min -> cycles of 2-10 s, so neighbouring
        # peaks (or troughs) are >= 2 s apart.
        ("rsp", 1.0),
    ]

    def __init__(
        self,
        signals,
        signal_column,
        peaks_column,
        sfreq,
        figsize=(14, 8),
        snap="auto",
        snap_window="auto",
        debug=False,
    ):
        """
        Initialize the PeakEditor object. It serves an extension to neurokit2
        and utilizes the output format of neurokit2 processing pipelines.

        Parameters
        ----------
        signals : pandas.DataFrame
            A dataframe containing the signal values and one or more binary
            marker columns.

        signal_column : str
            The column name in `signals` that contains the raw/clean signal values.

        peaks_column : str or list of str
            Column name(s) in `signals` containing binary values (1 = marker,
            0 = no marker), e.g. ``"ECG_R_Peaks"`` or
            ``["RSP_Peaks", "RSP_Troughs"]``. Each column becomes a marker type
            selectable with the number keys 1, 2, 3, ... in list order
            (at most 9). Columns may be empty (all zeros).

        sfreq : int
            Sampling frequency of the signal (Hz).

        figsize : tuple, default=(14, 8)
            Figure size for the matplotlib plot.

        snap : {"auto", "max", "min", None} or dict, default="auto"
            Where a marker added with ``a`` lands, within ``SNAP_RADIUS_PX``
            pixels of the cursor: ``"max"`` the highest local maximum,
            ``"min"`` the lowest local minimum, ``None`` the nearest sample.
            ``"auto"``, by column name (case-insensitive): ``None`` for
            onsets/offsets, ``"min"`` for troughs and ECG Q / S peaks,
            ``"max"`` otherwise. A dict ``{column: mode}`` sets it per column
            (missing columns: "auto").

        snap_window : {"auto", None} or float or dict, default="auto"
            Maximum half-width (seconds) of the snap search window. The window
            is ``SNAP_RADIUS_PX`` pixels (so it follows the zoom), but never
            wider than this. ``"auto"`` picks a physiological value from the
            column name (see ``SNAP_WINDOWS_S``: ECG R +-0.1 s, PPG +-0.15 s,
            RSP +-1 s, ...); unknown signals get no cap. ``None``: no cap.
            A dict ``{column: value}`` sets it per column.

        debug : bool, default=False
            Print every raw key event (key, position, toolbar mode). Useful when
            a control does not respond.

        Notes
        -----
        Controls (shown in the figure title and legend):

        - ``1`` .. ``9``: select the active marker type.
        - ``a`` with the cursor over the plot: add a marker of the active type
          at the nearest sample.
        - ``d`` with the cursor over the plot: remove the nearest marker of the
          active type.

        Key presses only reach the figure when it has keyboard focus (click on
        it once). All keys work while the toolbar pan/zoom tool is on.
        """

        if not isinstance(signals, pd.DataFrame):
            raise ValueError("`signals` must be a pandas DataFrame.")

        if signal_column not in signals.columns:
            raise ValueError(
                f"`signal_column='{signal_column}' not found in signals DataFrame."
            )

        if isinstance(peaks_column, str):
            peaks_columns = [peaks_column]
        else:
            peaks_columns = list(peaks_column)

        if not 1 <= len(peaks_columns) <= 9:
            raise ValueError("`peaks_column` must contain between 1 and 9 columns.")

        if len(set(peaks_columns)) != len(peaks_columns):
            raise ValueError("`peaks_column` contains duplicate column names.")

        for col in peaks_columns:
            if col not in signals.columns:
                raise ValueError(
                    f"`peaks_column='{col}' not found in signals DataFrame."
                )

        self.signals = signals
        self.signal = self.signals[signal_column].values

        self.signal_column = signal_column
        self.peaks_columns = peaks_columns
        # Kept for backwards compatibility (first / only marker column).
        self.peaks_column = peaks_columns[0]

        self.sfreq = sfreq

        self.n_samples = self.signals.shape[0]
        self.timepoints = np.arange(self.n_samples) / self.sfreq

        # Original binary columns and current marker sample indices per type.
        # Sample indices are the ground truth; x/y are derived from them.
        self.original = {
            col: self.signals[col].astype(bool).values for col in peaks_columns
        }
        self.markers = {
            col: np.flatnonzero(self.original[col]) for col in peaks_columns
        }

        self.active = peaks_columns[0]

        self.figsize = figsize
        self.debug = debug

        if not isinstance(snap, dict):
            snap = {col: snap for col in peaks_columns}
        self.snap = {}
        for col in peaks_columns:
            mode = snap.get(col, "auto")
            if mode == "auto":
                mode = self._auto_snap_mode(col)
            if mode not in ("max", "min", None):
                raise ValueError(
                    f"`snap` for '{col}' must be 'auto', 'max', 'min' or None, "
                    f"got {mode!r}."
                )
            self.snap[col] = mode

        if not isinstance(snap_window, dict):
            snap_window = {col: snap_window for col in peaks_columns}
        self.snap_window = {}
        for col in peaks_columns:
            win = snap_window.get(col, "auto")
            if win == "auto":
                win = self._auto_snap_window(col)
            if win is not None and not win > 0:
                raise ValueError(
                    f"`snap_window` for '{col}' must be 'auto', None or > 0 s, "
                    f"got {win!r}."
                )
            self.snap_window[col] = win

        # Create a figure to store everything and control axis
        self.fig, self.ax = plt.subplots(figsize=self.figsize)
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Amplitude")
        self.ax.grid(True)

        # Plot physiology signal
        self.line = self.ax.plot(
            self.timepoints,
            self.signal,
            color="grey",
            linestyle="--",
            alpha=0.7,
        )

        # One scatter per marker type
        self.scatters = {}
        for i, col in enumerate(peaks_columns):
            idx = self.markers[col]
            self.scatters[col] = self.ax.scatter(
                self.timepoints[idx],
                self.signal[idx],
                color=self.COLORS[i],
                s=50,
                zorder=3,
            )
        # Backwards compatibility: `scatter` is the first marker type.
        self.scatter = self.scatters[peaks_columns[0]]

        self._update_active_display()

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        if self.debug:
            self.fig.canvas.mpl_connect("key_press_event", self._debug_event)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _debug_event(self, event):
        """Print a raw event (enabled with ``debug=True``)."""
        print(
            f"[debug] {event.name}: key={event.key!r} "
            f"inaxes={event.inaxes is self.ax} xdata={event.xdata} "
            f"toolbar_mode={getattr(getattr(self.fig.canvas, 'toolbar', None), 'mode', None)!r}"
        )

    def _nearest_sample(self, xdata):
        """Nearest sample index to a time value (seconds)."""
        return int(np.clip(np.rint(xdata * self.sfreq), 0, self.n_samples - 1))

    @staticmethod
    def _auto_snap_mode(col):
        """Default snap mode from a NeuroKit2 column name."""
        name = col.lower()
        if "onset" in name or "offset" in name:
            return None
        if "trough" in name or "ecg_q_" in name or "ecg_s_" in name:
            return "min"
        return "max"

    @classmethod
    def _auto_snap_window(cls, col):
        """Default maximum snap half-width (s) from a column name, or None."""
        name = col.lower()
        for key, win in cls.SNAP_WINDOWS_S:
            if key in name:
                return win
        return None

    def _snap_sample(self, event, mode, max_window=None):
        """
        Sample index of the peak to add near the cursor.

        Searches ``SNAP_RADIUS_PX`` pixels left and right of the cursor,
        capped at ``max_window`` seconds (if not None), for
        local extrema (``mode="max"``: local maxima, ``"min"``: local minima)
        and returns the most extreme one. If the window holds no local
        extremum (e.g. a monotonic slope), returns the most extreme sample in
        the window. ``mode=None`` returns the nearest sample.
        """
        center = self._nearest_sample(event.xdata)
        if mode is None:
            return center

        to_data = self.ax.transData.inverted()
        x_lo = to_data.transform((event.x - self.SNAP_RADIUS_PX, event.y))[0]
        x_hi = to_data.transform((event.x + self.SNAP_RADIUS_PX, event.y))[0]
        lo = min(self._nearest_sample(x_lo), center)
        hi = max(self._nearest_sample(x_hi), center)
        if max_window is not None:
            half = int(round(max_window * self.sfreq))
            lo = max(lo, center - half)
            hi = min(hi, center + half)

        sign = 1 if mode == "max" else -1
        seg = sign * self.signal[lo:hi + 1]
        if seg.size >= 3:
            # Local extrema strictly inside the window (plateaus: first sample).
            inner = (seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:])
            cand = np.flatnonzero(inner) + 1
            if cand.size:
                return lo + int(cand[np.argmax(seg[cand])])
        return lo + int(np.argmax(seg))

    def _update_active_display(self):
        """Refresh title, legend and marker emphasis for the active type."""
        for i, col in enumerate(self.peaks_columns):
            sc = self.scatters[col]
            is_active = col == self.active
            sc.set_alpha(1.0 if is_active else 0.35)
            sc.set_label(f"[{i + 1}] {col}" + ("  (active)" if is_active else ""))

        n = len(self.peaks_columns)
        keys = "1" if n == 1 else f"1-{n}"
        active_num = self.peaks_columns.index(self.active) + 1
        self.ax.set_title(
            f"Active: [{active_num}] {self.active}    |    "
            f"keys {keys}: select type  ·  'a': add  ·  'd': remove  (cursor over plot)",
            fontsize=10,
        )
        self.ax.legend(loc="upper right")
        self.fig.canvas.draw_idle()

    def _redraw_markers(self, col):
        """Push the marker positions of one type to its scatter."""
        idx = self.markers[col]
        self.scatters[col].set_offsets(np.c_[self.timepoints[idx], self.signal[idx]])
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Event callbacks
    # ------------------------------------------------------------------
    def on_key(self, event):
        """
        Handle key presses.

        - Number keys 1..N select the active marker type.
        - ``a`` adds / ``d`` removes a marker of the active type at the cursor.

        Parameters
        ----------
        event : matplotlib.backend_bases.KeyEvent
            The key press event object.
        """
        if event.key in ("a", "d"):
            if event.inaxes != self.ax or event.xdata is None:
                return
            if event.key == "a":
                self.add_point(event)
            else:
                self.delete_point(event)
            return

        if event.key is not None and event.key.isdigit():
            num = int(event.key)
            if 1 <= num <= len(self.peaks_columns):
                self.active = self.peaks_columns[num - 1]
                self._update_active_display()
                print(f"Active marker type: [{num}] {self.active}")

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------
    def add_point(self, event):
        """
        Add a marker of the active type at the peak nearest the cursor.

        The marker snaps to a local maximum/minimum near the cursor depending
        on ``self.snap`` (see the ``snap`` parameter).

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The key press event indicating where to add the marker.
        """
        col = self.active
        new_indx = self._snap_sample(
            event, self.snap[col], self.snap_window[col]
        )
        if new_indx in self.markers[col]:
            print(f"{col} already has a marker at sample {new_indx}")
            return

        self.markers[col] = np.sort(np.append(self.markers[col], new_indx))
        self._redraw_markers(col)
        print(
            f"Added {col} marker at sample {new_indx} "
            f"({self.timepoints[new_indx]:.3f} s)"
        )

    def delete_point(self, event, dist_thresh=None):
        """
        Remove the marker of the active type closest to the cursor, if close enough.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The key press event indicating where to attempt deletion.
        dist_thresh : float, optional
            Maximum on-screen distance in pixels between cursor and marker.
            Defaults to `PICK_RADIUS_PX`. Measured in pixels so it does not
            depend on signal scale or zoom level.
        """
        if dist_thresh is None:
            dist_thresh = self.PICK_RADIUS_PX

        col = self.active
        idx = self.markers[col]
        if idx.size == 0:
            print(f"No {col} markers to remove")
            return

        xy_px = self.ax.transData.transform(
            np.c_[self.timepoints[idx], self.signal[idx]]
        )
        distances = np.hypot(xy_px[:, 0] - event.x, xy_px[:, 1] - event.y)
        closest = np.argmin(distances)

        if distances[closest] <= dist_thresh:
            bad_indx = idx[closest]
            self.markers[col] = np.delete(idx, closest)
            self._redraw_markers(col)
            print(
                f"Removed {col} marker at sample {bad_indx} "
                f"({self.timepoints[bad_indx]:.3f} s)"
            )
        else:
            print(f"Move the cursor closer to a {col} marker")

    def update_plot(self):
        """Refresh all scatter plots with the current marker positions."""
        for col in self.peaks_columns:
            self._redraw_markers(col)

    def show(self):
        """
        Display the interactive plot.

        Notes
        -----
        - Calls matplotlib's `plt.show()` to render the figure.
        - Blocks execution until the figure is closed (outside IPython).
        """
        plt.show()

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------
    def _per_column(self, func, column):
        """Apply `func` to one column, or to all columns as a dict if several."""
        if column is not None:
            if column not in self.markers:
                raise ValueError(f"Unknown marker column '{column}'.")
            return func(column)
        if len(self.peaks_columns) == 1:
            return func(self.peaks_columns[0])
        return {col: func(col) for col in self.peaks_columns}

    def get_modified_peaks(self, column=None):
        """
        Return the time and amplitude of the current markers.

        Parameters
        ----------
        column : str, optional
            Marker column to return. If None: the only column, or a dict
            ``{column: (peak_x, peak_y)}`` when several columns are edited.

        Returns
        -------
        peak_x : np.ndarray
            Marker times (s).
        peak_y : np.ndarray
            Signal amplitude at the markers.
        """
        return self._per_column(
            lambda c: (self.timepoints[self.markers[c]], self.signal[self.markers[c]]),
            column,
        )

    def get_signal(self):
        """
        Return the original signal used for plotting.

        Returns
        -------
        signal : np.ndarray
            The 1D signal array.
        """
        return self.signal

    def get_new_peaks(self, column=None):
        """
        Return a binary mask (NeuroKit2 format) of the markers after editing.

        Parameters
        ----------
        column : str, optional
            Marker column to return. If None: the only column, or a dict
            ``{column: mask}`` when several columns are edited.

        Returns
        -------
        peaks_mask : np.ndarray
            Array of 0s and 1s where 1 indicates a marker.
        """

        def mask(c):
            out = np.zeros(self.n_samples, dtype=int)
            out[self.markers[c]] = 1
            return out

        return self._per_column(mask, column)

    def get_peak_indices(self, column=None):
        """
        Return the sample indices of the current markers.

        Parameters
        ----------
        column : str, optional
            Marker column to return. If None: the only column, or a dict
            ``{column: indices}`` when several columns are edited.

        Returns
        -------
        peak_indx : np.ndarray
            Sorted sample indices in the original signal.
        """
        return self._per_column(lambda c: self.markers[c].copy(), column)

    def get_new_signals(self):
        """
        Return a copy of the original signals DataFrame with updated markers.

        Returns
        -------
        pandas.DataFrame
            Copy of the input signals where, for every edited marker column:
            - `<column>_OLD`: original markers (before editing), 0/1 int.
            - `<column>`: markers after manual editing, 0/1 int.
        """
        out_signals = self.signals.copy()
        for col in self.peaks_columns:
            out_signals[f"{col}_OLD"] = self.original[col].astype(int)
            out_signals[col] = self.get_new_peaks(col)
        return out_signals
