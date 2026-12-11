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

    # Pixel radius for picking (drag) and removing (Alt+click / 'd') a marker.
    PICK_RADIUS_PX = 10

    def __init__(
        self,
        signals,
        signal_column,
        peaks_column,
        sfreq,
        figsize=(14, 8),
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

        debug : bool, default=False
            Print every raw mouse/key event (button, key, modifiers, position).
            Useful when a control does not respond, e.g. because the window
            manager or touchpad driver swallows a modifier + click.

        Notes
        -----
        Controls (shown in the figure title and legend):

        - ``1`` .. ``9``: select the active marker type.
        - Ctrl + left click, or ``a`` with the cursor over the plot: add a
          marker of the active type at the nearest sample.
        - Alt + left click, or ``d`` with the cursor over the plot: remove the
          nearest marker of the active type.
        - Left click + hold on any marker: drag it (snaps to the signal).

        Key presses only reach the figure when it has keyboard focus (click on
        it once). Clicks are ignored while the toolbar pan/zoom tool is enabled.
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

        self.dragging = False
        self.drag_column = None
        self.selected_indx = None

        self.figsize = figsize
        self.debug = debug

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
                picker=True,
                pickradius=self.PICK_RADIUS_PX,
            )
        # Backwards compatibility: `scatter` is the first marker type.
        self.scatter = self.scatters[peaks_columns[0]]

        self._update_active_display()

        self.fig.canvas.mpl_connect("pick_event", self.on_pick)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

        if self.debug:
            for name in ("button_press_event", "button_release_event",
                         "key_press_event"):
                self.fig.canvas.mpl_connect(name, self._debug_event)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _modifiers(event):
        """Return the set of modifier keys held during a mouse event.

        Uses ``event.modifiers`` (matplotlib >= 3.8), which is read from the GUI
        event itself. ``event.key`` is only a fallback: it is filled only if the
        canvas had keyboard focus when the modifier was pressed.
        """
        keys = set(getattr(event, "modifiers", None) or ())
        keys |= set((event.key or "").lower().split("+"))
        mods = set()
        if keys & {"control", "ctrl"}:
            mods.add("ctrl")
        if "alt" in keys:
            mods.add("alt")
        if "shift" in keys:
            mods.add("shift")
        return mods

    def _debug_event(self, event):
        """Print a raw event (enabled with ``debug=True``)."""
        print(
            f"[debug] {event.name}: button={getattr(event, 'button', None)} "
            f"key={event.key!r} modifiers={set(getattr(event, 'modifiers', ()) or ())} "
            f"inaxes={event.inaxes is self.ax} xdata={event.xdata} "
            f"toolbar_mode={getattr(getattr(self.fig.canvas, 'toolbar', None), 'mode', None)!r}"
        )

    def _toolbar_busy(self):
        """True if the pan/zoom tool of the toolbar is active."""
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        return bool(getattr(toolbar, "mode", ""))

    def _nearest_sample(self, xdata):
        """Nearest sample index to a time value (seconds)."""
        return int(np.clip(np.rint(xdata * self.sfreq), 0, self.n_samples - 1))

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
            f"keys {keys}: select type  ·  Ctrl+click or 'a': add  ·  "
            f"Alt+click or 'd': remove  ·  drag: move",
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
            if (
                event.inaxes != self.ax
                or event.xdata is None
                or self._toolbar_busy()
            ):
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

    def on_click(self, event):
        """
        Handle mouse click events.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse click event object.

        Notes
        -----
        - Ctrl + left click adds a marker of the active type.
        - Alt + left click removes the nearest marker of the active type.
        """
        if (
            event.button != 1
            or event.inaxes != self.ax
            or event.xdata is None
            or self._toolbar_busy()
        ):
            return

        mods = self._modifiers(event)
        if "ctrl" in mods:
            self.add_point(event)
        elif "alt" in mods:
            self.delete_point(event)

    def on_pick(self, event):
        """
        Handle pick events when a marker is selected.

        Parameters
        ----------
        event : matplotlib.backend_bases.PickEvent
            The pick event triggered by clicking on a scatter point.

        Notes
        -----
        - Plain left click (no modifier) on a marker of any type starts dragging it.
        """
        mouse = event.mouseevent
        if (
            mouse.button != 1
            or self.dragging
            or self._modifiers(mouse)
            or self._toolbar_busy()
        ):
            return

        for col, sc in self.scatters.items():
            if event.artist is sc:
                self.dragging = True
                self.drag_column = col
                self.selected_indx = event.ind[0]
                break

    def on_motion(self, event):
        """
        Handle mouse movement while dragging a marker.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse motion event object.

        Notes
        -----
        - The dragged marker follows the mouse along the time axis and snaps to
          the nearest sample on the signal.
        """
        if not self.dragging or event.inaxes != self.ax or event.xdata is None:
            return

        self.markers[self.drag_column][self.selected_indx] = self._nearest_sample(
            event.xdata
        )
        self._redraw_markers(self.drag_column)

    def on_release(self, event):
        """
        Handle mouse button release events to finish dragging a marker.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse release event object.

        Notes
        -----
        - Sorts the markers of the dragged type and merges duplicates (if a marker
          was dropped on another one of the same type).
        """
        if event.button != 1 or not self.dragging:
            return

        col = self.drag_column
        new_indx = self.markers[col][self.selected_indx]
        self.markers[col] = np.unique(self.markers[col])

        self.dragging = False
        self.drag_column = None
        self.selected_indx = None
        self._redraw_markers(col)
        print(
            f"Moved {col} marker to sample {new_indx} "
            f"({self.timepoints[new_indx]:.3f} s)"
        )

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------
    def add_point(self, event):
        """
        Add a marker of the active type at the nearest sample to the click.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse click (or key press) event indicating where to add the marker.
        """
        col = self.active
        new_indx = self._nearest_sample(event.xdata)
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
        Remove the marker of the active type closest to the click, if close enough.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse click (or key press) event indicating where to attempt deletion.
        dist_thresh : float, optional
            Maximum on-screen distance in pixels between click and marker.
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
            print(f"Click closer to a {col} marker")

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
