# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# %%
class PeakEditor:

    def __init__(
        self,
        signals,
        signal_column,
        peaks_column,
        sfreq,
        figsize=(14, 8),
    ):
        """
        Initialize the PeakEditor object. It serves an extension to neurokit2
        and utilizes the output format of neurokit2 processing pipelines.

        Parameters
        ----------
        signals : pandas.DataFrame
            A dataframe containing the signal values and a peak indicator column.

        signal_column : str
            The column name in `signals` that contains the raw/clean signal values.

        peaks_column : str
            The column name in `signals` containing binary values (1 = peak, 0 = no peak).

        sfreq : int
            Sampling frequency of the signal (Hz).

        figsize : tuple, default=(14, 8)
            Figure size for the matplotlib plot.
        """

        if not isinstance(signals, pd.DataFrame):
            raise ValueError("`signals` must be a pandas DataFrame.")

        if signal_column not in signals.columns:
            raise ValueError(
                f"`signal_column='{signal_column}' not found in signals DataFrame."
            )

        if peaks_column not in signals.columns:
            raise ValueError(
                f"`peaks_column='{peaks_column}' not found in signals DataFrame."
            )

        self.signals = signals
        self.signal = self.signals[signal_column].values

        self.signal_column = signal_column
        self.peaks_column = peaks_column

        self.sfreq = sfreq

        self.n_samples = self.signals.shape[0]
        self.timepoints = np.arange(self.n_samples) / self.sfreq

        self.peaks = self.signals[peaks_column].astype(bool).values
        self.peak_indx = np.where(self.peaks)[0]

        if self.peak_indx.size == 0:
            raise ValueError("No peaks found in the provided `peaks_column`.")

        self.peak_x = self.timepoints[self.peak_indx]
        self.peak_y = self.signal[self.peak_indx]

        self.dragging = False
        self.selected_indx = None

        self.figsize = figsize

        # Create a figure to store everything and control axis
        self.fig, self.ax = plt.subplots(figsize=self.figsize)
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Amplitude")
        self.ax.set_title(
            "Left-hold to select/move, Right-click to add, Middle-click to delete"
        )
        self.ax.grid(True)

        # Plot physiology signal
        self.line = self.ax.plot(
            self.timepoints,
            self.signal,
            color="grey",
            linestyle="--",
            alpha=0.7,
        )

        # Plot peaks
        self.scatter = self.ax.scatter(
            self.peak_x,
            self.peak_y,
            color="red",
            s=50,
            picker=True,
            pickradius=5,
        )

        # Define all possible events. Current button presses are:
        # 1. Middle mouse button -> Delete annotation
        # 2. Right mouse button -> Add new annotation
        # 3. Left mouse button drag and drop -> Move annotation to new location
        self.fig.canvas.mpl_connect("pick_event", self.on_pick)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.fig.canvas.mpl_connect("motion_notify_event", self.on_motion)

    def on_click(self, event):
        """
        Handle mouse click events.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse click event object.

        Notes
        -----
        - Middle-click (button=2) on the axes deletes the nearest peak.
        - Right-click (button=3) on the axes adds a new peak at the clicked location.
        """

        if event.button == 2 and event.inaxes == self.ax:
            self.delete_point(event)
        elif event.button == 3 and event.inaxes == self.ax:
            self.add_point(event)

    def on_pick(self, event):
        """
        Handle pick events when a peak is selected.

        Parameters
        ----------
        event : matplotlib.backend_bases.PickEvent
            The pick event triggered by clicking on a scatter point.

        Notes
        -----
        - Left-click (button=1) on a peak starts the drag operation.
        - Stores the index of the selected peak for movement.
        """
        if event.mouseevent.button == 1:
            self.dragging = True
            self.selected_indx = event.ind[0]

    def on_motion(self, event):
        """
        Handle mouse movement events for continuously dragging a selected peak.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse motion event object.

        Notes
        -----
        - If a peak is currently selected (`self.dragging` is True), its x and y
          coordinates are updated to follow the mouse.
        - The plot is updated in real-time to reflect the new peak position.
        """

        if self.dragging and self.selected_indx is not None:
            self.peak_x[self.selected_indx] = event.xdata
            self.peak_y[self.selected_indx] = event.ydata
            self.update_plot()

    def on_release(self, event):
        """
        Handle mouse button release events to finish dragging a peak.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse release event object.

        Notes
        -----
        - Left mouse button release (button=1) ends the drag operation.
        - Resets the selected peak index and redraws the plot.
        - Prints the final coordinates of the dragged peak.
        """

        if event.button == 1 and self.dragging:
            self.dragging = False
            self.selected_indx = None
            self.fig.canvas.draw_idle()
            print(f"Stopped dragging at ({event.xdata:.2f},{event.ydata:.2f})")

    def add_point(self, event):
        """
        Add a new peak at the clicked location.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse click event object indicating where to add the new peak.

        Notes
        -----
        - Right-click (button=3) triggers this method.
        - Computes the nearest sample index on the time axis and updates
          the peak arrays (`peak_x`, `peak_y`, `peak_indx`).
        - Updates the scatter plot to show the new peak.
        - Prints the coordinates of the newly added peak.
        """

        new_peak_x, new_peak_y = event.xdata, event.ydata
        new_indx = np.argmin(np.abs(self.timepoints - new_peak_x))
        self.peak_x = np.append(self.peak_x, new_peak_x)
        self.peak_y = np.append(self.peak_y, new_peak_y)
        self.peak_indx = np.append(self.peak_indx, new_indx)
        self.update_plot()
        print(f"Added new peak at ({new_peak_x:.2f}, {new_peak_y:.2f})")

    def delete_point(self, event, dist_thresh=0.05):
        """
        Delete the peak closest to the clicked location if within a threshold.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            The mouse click event object indicating where to attempt deletion.
        dist_thresh : float, default=0.05
            Maximum allowed distance from the click to the peak for deletion.

        Notes
        -----
        - Middle-click (button=2) triggers this method.
        - Computes distances from the click to all peaks and deletes the nearest
          peak if it is within `dist_thresh`.
        - Updates the peak arrays (`peak_x`, `peak_y`, `peak_indx`) and redraws the plot.
        - Prints the coordinates of the deleted peak, or a message if no peak is close enough.
        """
        distances = np.sqrt(
            (self.peak_x - event.xdata) ** 2 + (self.peak_y - event.ydata) ** 2
        )
        closest_indx = np.argmin(distances)

        if distances[closest_indx] < dist_thresh:

            bad_x = self.peak_x[closest_indx]
            bad_y = self.peak_y[closest_indx]

            self.peak_x = np.delete(self.peak_x, closest_indx)
            self.peak_y = np.delete(self.peak_y, closest_indx)
            self.peak_indx = np.delete(self.peak_indx, closest_indx)

            if self.selected_indx == closest_indx:
                self.selected_indx = None

            self.update_plot()
            print(f"Deleted peak at ({bad_x:.2f},{bad_y:.2f})")
        else:
            print("Click closer to the peak")

    def update_plot(self):
        """
        Refresh the scatter plot with the current peak positions.

        Notes
        -----
        - Updates the offsets of the scatter plot to match `peak_x` and `peak_y`.
        - Redraws the figure canvas to reflect any changes in real-time.
        - Called internally after adding, deleting, or moving peaks.
        """
        self.scatter.set_offsets(np.c_[self.peak_x, self.peak_y])
        self.fig.canvas.draw_idle()

    def show(self):
        """
        Display the interactive plot.

        Notes
        -----
        - Calls matplotlib's `plt.show()` to render the figure.
        - Blocks execution until the figure is closed.
        """
        plt.show()

    def get_modified_peaks(self):
        """
        Return the x and y coordinates of the current peaks.

        Returns
        -------
        peak_x : np.ndarray
            X coordinates (time) of peaks.
        peak_y : np.ndarray
            Y coordinates (signal amplitude) of peaks.
        """
        return self.peak_x, self.peak_y

    def get_signal(self):
        """
        Return the original signal used for plotting.

        Returns
        -------
        signal : np.ndarray
            The 1D signal array.
        """
        return self.signal

    def get_new_peaks(self):
        """
        Return a binary mask of peaks after manual editing.

        Returns
        -------
        peaks_mask : np.ndarray
            Array of 0s and 1s where 1 indicates a peak.
        """
        peaks_mask = np.zeros_like(self.peaks, dtype=int)
        peaks_mask[self.peak_indx] = 1
        return peaks_mask

    def get_peak_indices(self):
        """
        Return the sample indices of the current peaks.

        Returns
        -------
        peak_indx : np.ndarray
            Indices in the original signal corresponding to peaks.
        """
        return self.peak_indx

    def get_new_signals(self):
        """
        Return a copy of the original signals DataFrame with updated peaks.

        Returns
        -------
        pandas.DataFrame
            Copy of the input signals with:
            - `<peaks_column>_OLD`: original peaks (before editing).
            - `<peaks_column>`: peaks after manual editing.
        """

        out_signals = self.signals.copy()
        out_signals[f"{self.peaks_column}_OLD"] = self.peaks
        out_signals[self.peaks_column] = self.get_new_peaks()

        return out_signals
