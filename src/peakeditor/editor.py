# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Paradeisios Boulakis
"""
Interactive peak editor for physiological signals processed with NeuroKit2.

`PeakEditor` opens a matplotlib figure of a cleaned signal and its detected
peaks (or troughs, onsets, ...) and lets you add and remove them from the
keyboard. The corrected markers are returned in NeuroKit2 format: binary
columns with one row per sample.

See the `PeakEditor` docstring and the README for usage.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backend_bases import key_press_handler
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle


class PeakEditor:
    """
    Interactive editor for peaks detected by NeuroKit2.

    Parameters
    ----------
    signals : pandas.DataFrame
        One row per sample, e.g. the ``signals`` output of ``nk.ecg_process``
        or ``nk.rsp_process``. Must contain `signal_column` and every column
        of `peaks_column`.
    signal_column : str
        Column with the signal to display, e.g. ``"ECG_Clean"``.
    peaks_column : str or list of str
        Binary marker column(s) (1 = marker, 0 = none), e.g.
        ``"ECG_R_Peaks"`` or ``["RSP_Peaks", "RSP_Troughs"]``. Each column is a
        marker type, selected with the number keys 1, 2, ... in list order
        (at most 9). Columns may be empty, to annotate from scratch.
    sampling_rate : float
        Sampling frequency (Hz).
    figsize : tuple, default=(14, 8)
        Figure size (inches).
    snap : {"auto", "max", "min", None} or dict, default="auto"
        Where a marker added with ``a`` lands: ``"max"`` on the highest point
        near the cursor, ``"min"`` on the lowest, ``None`` on the nearest
        sample. ``"auto"`` chooses from the column name: ``None`` for onsets
        and offsets, ``"min"`` for troughs and ECG Q / S peaks, ``"max"``
        otherwise. A dict ``{column: mode}`` sets it per column.
    snap_window : {"auto", None}, float or dict, default="auto"
        Maximum half-width (s) of the search for that point. ``"auto"``
        chooses from the column name (see `SNAP_WINDOWS_S`); ``None`` means no
        limit beyond `SNAP_RADIUS_PX`. Also the minimum distance between two
        markers of the same type. A dict ``{column: value}`` sets it per
        column.
    window : "auto" or float, default="auto"
        Length (s) of the visible window when the editor opens: 60 s for
        respiration (``RSP``) columns, 10 s otherwise.
    overview : bool, default=True
        Show a heatmap of the instantaneous rate below the signal.
    debug : bool, default=False
        Print every key event (key, position, toolbar mode).

    Attributes
    ----------
    markers : dict of {str: numpy.ndarray}
        Current marker sample indices per column (sorted, unique). The single
        source of truth for all outputs.
    active : str
        Column of the marker type being edited.
    fig, ax, ax_overview : matplotlib objects
        Figure, signal axes and heatmap axes (``None`` without overview).

    Notes
    -----
    **Controls** (keys need the figure to have keyboard focus; they also work
    while the toolbar zoom/pan tool is on):

    ==================  ===================================================
    ``1`` .. ``9``      select the active marker type
    ``a``               add a marker of the active type at the peak nearest
                        the cursor
    ``d``               remove the marker of the active type nearest the
                        cursor (within `PICK_RADIUS_PX` pixels)
    left / right        previous / next window
    up / down           shorter / longer window
    click in heatmap    centre the window on that time
    ==================  ===================================================

    **Snapping.** ``a`` searches `SNAP_RADIUS_PX` pixels on each side of the
    cursor, so the search follows the zoom level, but never more than the
    column's snap window in seconds. The marker goes on the most extreme
    sample of that range. Nothing is added if that sample is on the edge of
    the range (the cursor is on a slope and the peak lies further away), or
    if a marker of the same type already lies within the snap window.

    **Overview heatmap.** For the active type, the instantaneous rate
    ``60 / interval`` between consecutive markers (bpm or breaths/min) minus
    its mean. Red is faster than average, blue slower: a missed peak shows
    as a blue patch, an extra peak as a red one. The colour scale is fixed
    while editing and reset when the active type changes. The black box is
    the visible window.

    **Speed.** Only one window of the signal is drawn at a time. Markers and
    heatmap are redrawn over a cached image of the figure (blitting), so an
    edit costs milliseconds whatever the recording length.

    In IPython the figure does not block: read the outputs after editing.

    Examples
    --------
    >>> signals, info = nk.ecg_process(ecg, sampling_rate=1000)
    >>> editor = PeakEditor(signals, "ECG_Clean", "ECG_R_Peaks", sampling_rate=1000)
    >>> editor.show()
    >>> # ... edit, then:
    >>> new_signals = editor.get_new_signals()
    >>> editor.save_signals("sub-01_ecg_edited.tsv.gz")
    """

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
    """Marker colour per type, in `peaks_column` order."""

    PICK_RADIUS_PX = 10
    """Maximum distance (pixels) between cursor and marker for ``d``."""

    SNAP_RADIUS_PX = 25
    """Half-width (pixels) of the peak search around the cursor for ``a``."""

    SNAP_WINDOWS_S = [
        ("ecg_q_", 0.04),
        ("ecg_s_", 0.04),
        ("ecg_p_", 0.08),
        ("ecg_t_", 0.08),
        ("ecg", 0.10),
        ("ppg", 0.15),
        ("rsp", 1.0),
    ]
    """
    Default snap window (s) by column name: case-insensitive substring, first
    match wins; other columns get no limit. Each value is below half of the
    shortest physiological interval between two events of the same type:

    - ECG Q / S: within ~40 ms of the R peak.
    - ECG P / T: waves ~80-160 ms wide.
    - ECG R: beats >= 0.3 s apart even at 200 bpm; the T wave peaks
      200-400 ms after R.
    - PPG: the diastolic peak follows the systolic one by 250-400 ms.
    - RSP: 6-30 breaths/min, so peaks (or troughs) are >= 2 s apart.
    """

    DEFAULT_WINDOWS_S = [("rsp", 60.0)]
    """Initial window (s) by column name, about 10-15 breaths or beats."""

    DEFAULT_WINDOW_S = 10.0
    """Initial window (s) when no `DEFAULT_WINDOWS_S` entry matches."""

    PAGE_STEP = 0.9
    """Fraction of a window moved by left / right (keeps some overlap)."""

    NAV_KEYS = ("left", "right", "up", "down")
    """Navigation keys; matplotlib's own bindings for them are disabled."""

    def __init__(
        self,
        signals,
        signal_column,
        peaks_column,
        sampling_rate,
        figsize=(14, 8),
        snap="auto",
        snap_window="auto",
        window="auto",
        overview=True,
        debug=False,
    ):
        self.peaks_columns = self._validate_columns(
            signals, signal_column, peaks_column
        )
        if not sampling_rate > 0:
            raise ValueError(f"`sampling_rate` must be > 0 Hz, got {sampling_rate!r}.")
        self.signals = signals
        self.signal_column = signal_column
        self.signal = signals[signal_column].values
        self.sampling_rate = sampling_rate
        self.n_samples = len(signals)
        self.duration = self.n_samples / self.sampling_rate
        self.timepoints = np.arange(self.n_samples) / self.sampling_rate
        self.figsize = figsize
        self.debug = debug

        self.original = {
            col: signals[col].astype(bool).values for col in self.peaks_columns
        }
        self.markers = {
            col: np.flatnonzero(self.original[col]) for col in self.peaks_columns
        }
        self.active = self.peaks_columns[0]

        self.snap = self._per_column_option(
            snap,
            "snap",
            self._auto_snap_mode,
            lambda v: v in ("max", "min", None),
            "'max', 'min' or None",
        )
        self.snap_window = self._per_column_option(
            snap_window,
            "snap_window",
            self._auto_snap_window,
            lambda v: v is None or v > 0,
            "None or > 0 s",
        )
        if window == "auto":
            window = self._auto_window()
        if not window > 0:
            raise ValueError(f"`window` must be 'auto' or > 0 s, got {window!r}.")

        self._background = None
        self._overview_mesh = None
        self._overview_cbar = None
        self._overview_title = None
        self._overview_norm = None
        self._overview_norm_col = None
        self._view_box = None

        self._build_figure(overview)
        self._update_active_display()
        self._set_view(0.0, window)
        self._connect_events()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_columns(signals, signal_column, peaks_column):
        """Check the inputs and return the marker columns as a list."""
        if not isinstance(signals, pd.DataFrame):
            raise ValueError("`signals` must be a pandas DataFrame.")
        if signal_column not in signals.columns:
            raise ValueError(
                f"`signal_column='{signal_column}'` not found in signals DataFrame."
            )
        columns = (
            [peaks_column] if isinstance(peaks_column, str) else list(peaks_column)
        )
        if not 1 <= len(columns) <= 9:
            raise ValueError("`peaks_column` must contain between 1 and 9 columns.")
        if len(set(columns)) != len(columns):
            raise ValueError("`peaks_column` contains duplicate column names.")
        for col in columns:
            if col not in signals.columns:
                raise ValueError(
                    f"`peaks_column='{col}'` not found in signals DataFrame."
                )
        return columns

    def _per_column_option(self, value, name, auto, is_valid, allowed):
        """Expand a scalar / dict option to ``{column: value}``, resolving "auto"."""
        if not isinstance(value, dict):
            value = {col: value for col in self.peaks_columns}
        unknown = set(value) - set(self.peaks_columns)
        if unknown:
            raise ValueError(f"`{name}` names unknown marker columns: {sorted(unknown)}.")
        resolved = {}
        for col in self.peaks_columns:
            v = value.get(col, "auto")
            if isinstance(v, str) and v == "auto":
                v = auto(col)
            if not is_valid(v):
                raise ValueError(
                    f"`{name}` for '{col}' must be 'auto', {allowed}; got {v!r}."
                )
            resolved[col] = v
        return resolved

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
        """Default snap window (s) from a column name, or None."""
        name = col.lower()
        return next((w for key, w in cls.SNAP_WINDOWS_S if key in name), None)

    def _auto_window(self):
        """Default initial window (s) from the column names."""
        name = " ".join([self.signal_column, *self.peaks_columns]).lower()
        return next(
            (w for key, w in self.DEFAULT_WINDOWS_S if key in name),
            self.DEFAULT_WINDOW_S,
        )

    def _build_figure(self, overview):
        """Create the figure: signal axes, marker scatters, optional heatmap."""
        if overview:
            self.fig, (self.ax, self.ax_overview) = plt.subplots(
                2,
                1,
                figsize=self.figsize,
                gridspec_kw={"height_ratios": [6, 1], "hspace": 0.35},
            )
        else:
            self.fig, self.ax = plt.subplots(figsize=self.figsize)
            self.ax_overview = None

        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Amplitude")
        self.ax.grid(True)
        (self.line,) = self.ax.plot(
            self.timepoints, self.signal, color="grey", linewidth=1, alpha=0.8
        )

        self.scatters = {}
        for color, col in zip(self.COLORS, self.peaks_columns):
            idx = self.markers[col]
            self.scatters[col] = self.ax.scatter(
                self.timepoints[idx],
                self.signal[idx],
                color=color,
                s=50,
                zorder=3,
                animated=True,
            )

        if self.ax_overview is not None:
            ax = self.ax_overview
            ax.set_xlim(0, self.duration)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel("Time (s)")
            self._overview_title = ax.set_title("", fontsize=9, loc="left")
            self._overview_title.set_animated(True)
            self._view_box = Rectangle(
                (0, 0),
                0,
                1,
                fill=False,
                edgecolor="black",
                linewidth=1.5,
                transform=ax.get_xaxis_transform(),
                zorder=5,
            )
            ax.add_patch(self._view_box)

    def _connect_events(self):
        """Connect callbacks and adapt matplotlib's default key bindings."""
        canvas = self.fig.canvas
        canvas.mpl_connect("draw_event", self._on_draw)
        canvas.mpl_connect("key_press_event", self.on_key)
        canvas.mpl_connect("button_press_event", self.on_click)
        self.ax.callbacks.connect("xlim_changed", self._on_xlim_changed)
        if self.debug:
            canvas.mpl_connect("key_press_event", self._debug_event)

        manager = canvas.manager
        if manager is not None and getattr(manager, "key_press_handler_id", None):
            canvas.mpl_disconnect(manager.key_press_handler_id)
            manager.key_press_handler_id = canvas.mpl_connect(
                "key_press_event", self._default_key_handler
            )

        self._savefig = self.fig.savefig
        self.fig.savefig = self._savefig_with_markers

    def _default_key_handler(self, event):
        """matplotlib's default key bindings, except the navigation keys."""
        if event.key not in self.NAV_KEYS:
            key_press_handler(event, self.fig.canvas, self.fig.canvas.toolbar)

    def _savefig_with_markers(self, *args, **kwargs):
        """``Figure.savefig`` that also draws the blitted artists."""
        artists = self._animated_artists()
        for artist in artists:
            artist.set_animated(False)
        try:
            return self._savefig(*args, **kwargs)
        finally:
            for artist in artists:
                artist.set_animated(True)

    def _debug_event(self, event):
        """Print a key event (``debug=True``)."""
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        print(
            f"[debug] {event.name}: key={event.key!r} "
            f"inaxes={event.inaxes is self.ax} xdata={event.xdata} "
            f"toolbar_mode={getattr(toolbar, 'mode', None)!r}"
        )

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _animated_artists(self):
        """Artists redrawn on every edit: markers and heatmap."""
        artists = list(self.scatters.values())
        if self._overview_mesh is not None:
            artists.append(self._overview_mesh)
        if self._overview_title is not None:
            artists.append(self._overview_title)
        return artists

    def _on_draw(self, event):
        """After a full redraw, cache the background and draw the markers."""
        self._background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        for artist in self._animated_artists():
            self.fig.draw_artist(artist)

    def _blit(self):
        """Redraw markers and heatmap over the cached background."""
        canvas = self.fig.canvas
        if self._background is None:
            canvas.draw_idle()
            return
        canvas.restore_region(self._background)
        for artist in self._animated_artists():
            self.fig.draw_artist(artist)
        canvas.blit(self.fig.bbox)

    def _redraw_markers(self, col):
        """Show the current markers of `col` (and its heatmap if active)."""
        idx = self.markers[col]
        self.scatters[col].set_offsets(np.c_[self.timepoints[idx], self.signal[idx]])
        if col == self.active:
            self._update_overview()
        self._blit()

    def _update_active_display(self):
        """Refresh title, legend, marker emphasis and heatmap for the active type."""
        for i, col in enumerate(self.peaks_columns):
            is_active = col == self.active
            self.scatters[col].set_alpha(1.0 if is_active else 0.35)
            self.scatters[col].set_label(
                f"[{i + 1}] {col}" + ("  (active)" if is_active else "")
            )

        n = len(self.peaks_columns)
        keys = "1" if n == 1 else f"1-{n}"
        number = self.peaks_columns.index(self.active) + 1
        self.ax.set_title(
            f"Active: [{number}] {self.active}    |    "
            f"keys {keys}: type  ·  'a': add  ·  'd': remove  ·  "
            f"left/right: page  ·  up/down: zoom",
            fontsize=10,
        )
        self.ax.legend(loc="upper right")
        self._update_overview(rescale=True)
        self.fig.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def _set_view(self, t0, t1):
        """Show [t0, t1] s, clamped to the recording, with y fitted to the data."""
        width = min(t1 - t0, self.duration)
        t0 = float(np.clip(t0, 0.0, self.duration - width))
        t1 = t0 + width
        self.ax.set_xlim(t0, t1)

        segment = self.signal[self._nearest_sample(t0) : self._nearest_sample(t1) + 1]
        segment = segment[np.isfinite(segment)]
        if segment.size:
            lo, hi = segment.min(), segment.max()
            pad = 0.08 * (hi - lo) if hi > lo else 1.0
            self.ax.set_ylim(lo - pad, hi + pad)

        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None:
            toolbar.push_current()
        self.fig.canvas.draw_idle()

    def _page(self, direction):
        """Move the view by `PAGE_STEP` windows forward (+1) or back (-1)."""
        t0, t1 = self.ax.get_xlim()
        step = direction * self.PAGE_STEP * (t1 - t0)
        self._set_view(t0 + step, t1 + step)

    def _zoom(self, factor):
        """Scale the window length by `factor` around its centre."""
        t0, t1 = self.ax.get_xlim()
        centre = (t0 + t1) / 2
        half = max((t1 - t0) * factor / 2, 5 / self.sampling_rate)
        self._set_view(centre - half, centre + half)

    def _on_xlim_changed(self, ax):
        """Keep the heatmap's window box on the visible time range."""
        if self._view_box is not None:
            t0, t1 = ax.get_xlim()
            self._view_box.set_x(t0)
            self._view_box.set_width(t1 - t0)

    # ------------------------------------------------------------------
    # Overview heatmap
    # ------------------------------------------------------------------
    @staticmethod
    def _rate_unit(col):
        name = col.lower()
        return "bpm" if ("ecg" in name or "ppg" in name) else "/min"

    def _rates(self, col):
        """Marker times and instantaneous rate (per minute) between them."""
        t = self.timepoints[self.markers[col]]
        if t.size < 2:
            return t, np.array([])
        return t, 60.0 / np.diff(t)

    def _update_overview(self, rescale=False):
        """
        Rebuild the heatmap for the active type.

        The symmetric colour limit is 4 robust SDs (MAD-based) of the rate, so
        a few wrong peaks saturate instead of washing out the colours. It is
        kept while editing and recomputed when ``rescale`` is True.
        """
        ax = self.ax_overview
        if ax is None:
            return
        col = self.active
        t, rate = self._rates(col)

        if self._overview_mesh is not None:
            self._overview_mesh.remove()
            self._overview_mesh = None
        if rate.size == 0:
            self._overview_title.set_text(
                f"{col}: fewer than 2 markers, no rate to show"
            )
            return

        if rescale or self._overview_norm_col != col:
            spread = 1.4826 * np.median(np.abs(rate - np.median(rate)))
            limit = max(4 * spread, 0.05 * rate.mean(), 1.0)
            self._overview_norm = Normalize(-limit, limit)
            self._overview_norm_col = col

        self._overview_mesh = ax.pcolormesh(
            t,
            [0, 1],
            (rate - rate.mean())[np.newaxis, :],
            cmap="RdBu_r",
            norm=self._overview_norm,
            shading="flat",
            animated=True,
        )
        unit = self._rate_unit(col)
        self._overview_title.set_text(
            f"{col}: instantaneous rate minus mean ({rate.mean():.1f} {unit}) "
            "- red faster, blue slower - click to jump"
        )
        if rescale:
            if self._overview_cbar is None:
                self._overview_cbar = self.fig.colorbar(
                    self._overview_mesh, ax=ax, pad=0.01, fraction=0.03
                )
            else:
                self._overview_cbar.update_normal(self._overview_mesh)
            self._overview_cbar.set_label(unit)

    # ------------------------------------------------------------------
    # Event callbacks
    # ------------------------------------------------------------------
    def on_key(self, event):
        """
        Handle a key press: ``a`` / ``d`` edit, arrows navigate, digits select.

        Parameters
        ----------
        event : matplotlib.backend_bases.KeyEvent
        """
        key = event.key
        if key in ("a", "d"):
            if event.inaxes is self.ax and event.xdata is not None:
                (self.add_point if key == "a" else self.delete_point)(event)
        elif key == "right":
            self._page(+1)
        elif key == "left":
            self._page(-1)
        elif key == "up":
            self._zoom(0.5)
        elif key == "down":
            self._zoom(2.0)
        elif (
            key is not None
            and key.isdigit()
            and 1 <= int(key) <= len(self.peaks_columns)
        ):
            self.active = self.peaks_columns[int(key) - 1]
            self._update_active_display()
            print(f"Active marker type: [{key}] {self.active}")

    def on_click(self, event):
        """
        Handle a mouse click: a left click in the heatmap centres the view there.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
        """
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if (
            event.button != 1
            or self.ax_overview is None
            or event.inaxes is not self.ax_overview
            or event.xdata is None
            or getattr(toolbar, "mode", "")
        ):
            return
        t0, t1 = self.ax.get_xlim()
        half = (t1 - t0) / 2
        self._set_view(event.xdata - half, event.xdata + half)

    # ------------------------------------------------------------------
    # Editing
    # ------------------------------------------------------------------
    def _nearest_sample(self, time):
        """Index of the sample nearest to `time` (s)."""
        return int(np.clip(np.rint(time * self.sampling_rate), 0, self.n_samples - 1))

    def _snap_sample(self, event, mode, max_window=None):
        """
        Sample where ``a`` adds a marker, or None if there is no peak there.

        Parameters
        ----------
        event : matplotlib.backend_bases.KeyEvent
            Key event with the cursor position.
        mode : {"max", "min", None}
            Most extreme sample of the search range, or (None) the nearest.
        max_window : float or None
            Limit (s) of the search range on each side of the cursor.

        Returns
        -------
        int or None
            None if the extreme lies on the edge of the range (the peak is
            further away). The first and last samples of the recording are
            accepted.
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
            half = int(round(max_window * self.sampling_rate))
            lo, hi = max(lo, center - half), min(hi, center + half)

        sign = 1 if mode == "max" else -1
        best = lo + int(np.argmax(sign * self.signal[lo : hi + 1]))
        on_edge = (best == lo and lo > 0) or (best == hi and hi < self.n_samples - 1)
        return None if on_edge and hi > lo else best

    def add_point(self, event):
        """
        Add a marker of the active type at the peak nearest the cursor.

        Nothing is added if there is no peak within the snap window, or if a
        marker of the same type already lies within the snap window.

        Parameters
        ----------
        event : matplotlib.backend_bases.KeyEvent
            Key event with the cursor position.
        """
        col = self.active
        window = self.snap_window[col]
        sample = self._snap_sample(event, self.snap[col], window)
        if sample is None:
            print(
                f"No {col} peak within the snap window: move the cursor closer to the peak"
            )
            return

        idx = self.markers[col]
        min_gap = 0 if window is None else int(round(window * self.sampling_rate))
        near = idx[np.abs(idx - sample) <= min_gap]
        if near.size:
            print(
                f"{col} already has a marker at sample {near[0]} "
                f"({self.timepoints[near[0]]:.3f} s); not adding a duplicate"
            )
            return

        self.markers[col] = np.sort(np.append(idx, sample))
        self._redraw_markers(col)
        print(
            f"Added {col} marker at sample {sample} ({self.timepoints[sample]:.3f} s)"
        )

    def delete_point(self, event, dist_thresh=None):
        """
        Remove the marker of the active type nearest the cursor, if close enough.

        Parameters
        ----------
        event : matplotlib.backend_bases.KeyEvent
            Key event with the cursor position.
        dist_thresh : float, optional
            Maximum distance (pixels) between cursor and marker. Defaults to
            `PICK_RADIUS_PX`.
        """
        if dist_thresh is None:
            dist_thresh = self.PICK_RADIUS_PX
        col = self.active
        idx = self.markers[col]
        if idx.size == 0:
            print(f"No {col} markers to remove")
            return

        xy = self.ax.transData.transform(np.c_[self.timepoints[idx], self.signal[idx]])
        distances = np.hypot(xy[:, 0] - event.x, xy[:, 1] - event.y)
        closest = int(np.argmin(distances))
        if distances[closest] > dist_thresh:
            print(f"Move the cursor closer to a {col} marker")
            return

        sample = idx[closest]
        self.markers[col] = np.delete(idx, closest)
        self._redraw_markers(col)
        print(
            f"Removed {col} marker at sample {sample} ({self.timepoints[sample]:.3f} s)"
        )

    def show(self):
        """Show the figure (blocks until it is closed, except in IPython)."""
        plt.show()

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------
    def _per_column(self, func, column):
        """`func(column)`; for ``column=None``, a dict if there are several."""
        if column is not None:
            if column not in self.markers:
                raise ValueError(f"Unknown marker column '{column}'.")
            return func(column)
        if len(self.peaks_columns) == 1:
            return func(self.peaks_columns[0])
        return {col: func(col) for col in self.peaks_columns}

    def get_new_peaks(self, column=None):
        """
        Edited markers as a binary mask (NeuroKit2 format).

        Parameters
        ----------
        column : str, optional
            Marker column. If None: the only column, or a dict
            ``{column: mask}`` when there are several.

        Returns
        -------
        numpy.ndarray
            One int (0 / 1) per sample, 1 at each marker.
        """

        def mask(col):
            out = np.zeros(self.n_samples, dtype=int)
            out[self.markers[col]] = 1
            return out

        return self._per_column(mask, column)

    def get_peak_indices(self, column=None):
        """
        Edited markers as sorted sample indices.

        Parameters
        ----------
        column : str, optional
            Marker column. If None: the only column, or a dict
            ``{column: indices}`` when there are several.

        Returns
        -------
        numpy.ndarray
        """
        return self._per_column(lambda col: self.markers[col].copy(), column)

    def get_modified_peaks(self, column=None):
        """
        Time and amplitude of the edited markers.

        Parameters
        ----------
        column : str, optional
            Marker column. If None: the only column, or a dict
            ``{column: (times, amplitudes)}`` when there are several.

        Returns
        -------
        times : numpy.ndarray
            Marker times (s).
        amplitudes : numpy.ndarray
            Signal value at each marker.
        """
        return self._per_column(
            lambda col: (
                self.timepoints[self.markers[col]],
                self.signal[self.markers[col]],
            ),
            column,
        )

    def get_new_signals(self):
        """
        Copy of `signals` with the edited markers.

        Returns
        -------
        pandas.DataFrame
            For every marker column, ``<column>`` holds the edited markers and
            ``<column>_OLD`` the original ones (both 0 / 1 int). The input
            DataFrame is not modified.
        """
        out = self.signals.copy()
        for col in self.peaks_columns:
            out[f"{col}_OLD"] = self.original[col].astype(int)
            out[col] = self.get_new_peaks(col)
        return out

    def save_signals(self, path, overwrite=False):
        """
        Save all signals with the original and edited markers to a file.

        Writes `get_new_signals`: every column of `signals`, each marker
        column with the edited markers and ``<column>_OLD`` with the original
        ones. One row per sample, no index column.

        Parameters
        ----------
        path : str or pathlib.Path
            Output file: ``.csv`` (comma-separated) or ``.tsv`` (tab-separated,
            as in BIDS physio files), optionally compressed with ``.gz``
            (e.g. ``sub-01_physio.tsv.gz``). The folder must exist.
        overwrite : bool, default=False
            Replace `path` if it already exists.

        Returns
        -------
        pathlib.Path
            The written file.

        Raises
        ------
        FileExistsError
            If `path` exists and `overwrite` is False.
        ValueError
            If the extension is not supported.
        """
        path = Path(path)
        suffixes = [s.lower() for s in path.suffixes]
        if suffixes[-1:] == [".gz"]:
            suffixes = suffixes[:-1]
        separators = {".csv": ",", ".tsv": "\t"}
        if not suffixes or suffixes[-1] not in separators:
            raise ValueError(
                f"Unsupported file type '{path.name}': use .csv, .tsv, .csv.gz or .tsv.gz."
            )
        if path.exists() and not overwrite:
            raise FileExistsError(
                f"'{path}' exists; pass overwrite=True to replace it."
            )

        self.get_new_signals().to_csv(path, sep=separators[suffixes[-1]], index=False)
        print(f"Saved signals with original and edited markers to {path}")
        return path

    def get_signal(self):
        """The displayed signal (`signal_column`) as a numpy array."""
        return self.signal
