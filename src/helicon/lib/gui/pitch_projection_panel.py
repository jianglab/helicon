"""The Pitch Projection panel of the file browser.

For a map of a helical Class3D or Refine3D job of RELION: the projection of the
map, symmetrized with the job's twist, rise and point group, along a whole pitch
(:mod:`helicon.lib.pitch_projection`). The panel is filled from the job and each
parameter can be changed before the projection is made; the result is saved as
an MRC image and shown in the image viewer.
"""

from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from helicon.lib import pitch_projection as pp


class _Cancelled(Exception):
    pass


class _ProjectionWorker(QThread):
    """Read the map, make the projection and save it, off the UI thread."""

    progressed = Signal(int, int)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, map_path: str, params: dict, output: str, parent=None):
        super().__init__(parent)
        self._map_path = map_path
        self._params = dict(params)
        self._output = output

    def _progress(self, done: int, total: int) -> None:
        if self.isInterruptionRequested():
            raise _Cancelled()
        self.progressed.emit(done, total)

    def run(self) -> None:
        import mrcfile
        import numpy as np

        import helicon

        try:
            with mrcfile.open(self._map_path, permissive=True) as mrc:
                data = np.array(mrc.data, dtype=np.float32)
                apix = float(mrc.voxel_size.x) or 1.0
            params = dict(self._params)
            new_apix = params.pop("new_apix", apix)
            image = pp.pitch_projection(
                data,
                apix,
                new_apix=new_apix,
                cpu=helicon.available_cpu(),
                progress=self._progress,
                **params,
            )
            path = pp.save_projection(image, self._output, new_apix)
        except _Cancelled:
            return
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        self.done.emit(str(path))


def _map_header(path: str) -> tuple[tuple[int, int, int], float]:
    """The shape (nz, ny, nx) and pixel size (1.0 when not recorded) of a map."""
    import mrcfile

    with mrcfile.open(path, permissive=True, header_only=True) as mrc:
        h = mrc.header
        shape = (int(h.nz), int(h.ny), int(h.nx))
        apix = float(mrc.voxel_size.x)
    return shape, (apix if apix > 0 else 1.0)


class PitchProjectionDialog(QDialog):
    """Parameters of the projection of a helical map along a whole pitch.

    Parameters
    ----------
    map_path : str
        A map of a helical Class3D/Refine3D job.
    open_result : callable, optional
        Called with the path of the saved projection, on the UI thread.
    parent : QWidget, optional
        The window the panel belongs to.
    """

    def __init__(self, map_path: str, open_result=None, parent=None):
        super().__init__(parent)
        from helicon.lib.gui.theme import _display_theme_stylesheet

        self.setStyleSheet(_display_theme_stylesheet())
        self.setWindowTitle(f"Pitch Projection - {Path(map_path).name}")
        self.setModal(False)
        self._map_path = str(map_path)
        self._open_result = open_result
        self._worker: _ProjectionWorker | None = None
        self._updating = False
        self._width_auto = True
        self.result_path: str | None = None

        self._shape, self._apix = _map_header(self._map_path)
        job = pp.relion_helical_parameters(self._map_path)
        self.job_parameters = job

        layout = QVBoxLayout(self)
        source = job["source"] or "nothing found in the job: enter the symmetry"
        head = QLabel(
            f"<b>{Path(map_path).name}</b>: {self._shape[2]} × {self._shape[1]} × "
            f"{self._shape[0]} voxels of {self._apix:.4g} Å<br>"
            f"Symmetry from {source}"
            + (f"<br><i>{job['note']}</i>" if job["note"] else "")
        )
        head.setWordWrap(True)
        layout.addWidget(head)

        form = QFormLayout()
        layout.addLayout(form)

        self.twist = QDoubleSpinBox()
        self.twist.setRange(-180.0, 180.0)
        self.twist.setDecimals(4)
        self.twist.setSuffix(" °")
        self.twist.setValue(job["twist"] if job["twist"] is not None else 0.0)
        form.addRow("Twist", self.twist)

        self.rise = QDoubleSpinBox()
        self.rise.setRange(0.0, 10000.0)
        self.rise.setDecimals(4)
        self.rise.setSuffix(" Å")
        self.rise.setValue(job["rise"] if job["rise"] is not None else 0.0)
        form.addRow("Rise", self.rise)

        self.csym = QSpinBox()
        self.csym.setRange(1, 100)
        self.csym.setPrefix("C")
        self.csym.setValue(job["csym"])
        self.csym.setToolTip("Cyclic symmetry around the helical axis")
        form.addRow("Point group", self.csym)

        self.z_percent = QDoubleSpinBox()
        self.z_percent.setRange(0.1, 100.0)
        self.z_percent.setDecimals(1)
        self.z_percent.setSuffix(" %")
        self.z_percent.setValue(job["z_fraction"] * 100)
        self.z_percent.setToolTip(
            "The central part of the map, as a percentage of its length, that the "
            "symmetry copies are taken from (RELION's helical_z_percentage)"
        )
        form.addRow("Central Z length", self.z_percent)

        self.apix_out = QDoubleSpinBox()
        self.apix_out.setRange(0.01, 100.0)
        self.apix_out.setDecimals(3)
        self.apix_out.setSingleStep(0.1)
        self.apix_out.setSuffix(" Å")
        self.apix_out.setValue(self._apix)
        self.apix_out.setToolTip(
            "Pixel size of the projection; the map is low-pass filtered to its "
            "Nyquist when it is larger than that of the map"
        )
        form.addRow("Target pixel size", self.apix_out)

        self.n_pitch = QDoubleSpinBox()
        self.n_pitch.setRange(0.01, 20.0)
        self.n_pitch.setDecimals(2)
        self.n_pitch.setSingleStep(0.5)
        self.n_pitch.setValue(1.0)
        self.n_pitch.setToolTip("How many pitches the projection covers")
        form.addRow("Pitches", self.n_pitch)

        self.length = QSpinBox()
        self.length.setRange(2, pp.MAX_LENGTH)
        self.length.setSingleStep(2)
        self.length.setSuffix(" px")
        self.length.setToolTip("Box size along the helical axis")
        form.addRow("Box length", self.length)

        self.width = QSpinBox()
        self.width.setRange(2, 100_000)
        self.width.setSingleStep(2)
        self.width.setSuffix(" px")
        self.width.setToolTip(
            "Box size across the helical axis; the whole filament is projected and "
            "the image cut or padded to this width. It follows the target pixel size "
            "until it is changed here."
        )
        form.addRow("Box width", self.width)

        self.rotation = QDoubleSpinBox()
        self.rotation.setRange(-180.0, 180.0)
        self.rotation.setDecimals(2)
        self.rotation.setSuffix(" °")
        self.rotation.setToolTip(
            "Rotation of the map around the helical axis before it is projected"
        )
        form.addRow("Axial rotation", self.rotation)

        self.axis = QComboBox()
        self.axis.addItems(["Horizontal", "Vertical"])
        self.axis.setToolTip("Direction of the helical axis in the image")
        form.addRow("Helical axis", self.axis)

        out_row = QWidget()
        out_box = QHBoxLayout(out_row)
        out_box.setContentsMargins(0, 0, 0, 0)
        self.output = QLineEdit(str(pp.default_output_path(self._map_path)))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_output)
        out_box.addWidget(self.output, 1)
        out_box.addWidget(browse)
        form.addRow("Save as", out_row)

        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.compute_btn = QPushButton("Compute")
        self.compute_btn.setDefault(True)
        self.compute_btn.clicked.connect(self.compute)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.close)
        buttons.addWidget(self.compute_btn)
        buttons.addWidget(self.close_btn)
        layout.addLayout(buttons)

        for spin in (self.twist, self.rise, self.n_pitch):
            spin.valueChanged.connect(self._update_length)
        self.apix_out.valueChanged.connect(self._on_apix_changed)
        self.length.valueChanged.connect(self._on_length_edited)
        self.width.valueChanged.connect(self._on_width_edited)
        self._on_apix_changed()
        self.setMinimumWidth(480)

    # ---- the linked fields -------------------------------------------------

    def pitch(self) -> float:
        """The pitch (Å) of the twist and rise entered."""
        return pp.helical_pitch(self.twist.value(), self.rise.value())

    def _default_width(self) -> int:
        nz, ny, nx = self._shape
        n = int(math.ceil(max(ny, nx) * self._apix / self.apix_out.value()))
        return max(2, n + n % 2)

    def _set(self, spin, value) -> None:
        self._updating = True
        try:
            spin.setValue(value)
        finally:
            self._updating = False

    def _on_apix_changed(self, *_) -> None:
        if self._width_auto:
            self._set(self.width, self._default_width())
        self._update_length()

    def _update_length(self, *_) -> None:
        if self._updating:
            return  # the number of pitches follows a length that was entered
        n = pp.length_pixels(self.pitch(), self.apix_out.value(), self.n_pitch.value())
        if n:
            self._set(self.length, min(n, pp.MAX_LENGTH))
        self._update_info()

    def _on_length_edited(self, *_) -> None:
        if self._updating:
            return
        pitch = self.pitch()
        if math.isfinite(pitch) and pitch > 0:
            self._updating = True
            try:
                self.n_pitch.setValue(
                    self.length.value() * self.apix_out.value() / pitch
                )
            finally:
                self._updating = False
        self._update_info()

    def _on_width_edited(self, *_) -> None:
        if not self._updating:
            self._width_auto = False
        self._update_info()

    def _update_info(self) -> None:
        pitch = self.pitch()
        if self.rise.value() <= 0:
            text = "Enter the rise of the helix."
        elif not math.isfinite(pitch):
            text = (
                "This twist has no pitch: the box length is used as it is "
                "(set it above)."
            )
        else:
            text = (
                f"Pitch: {pitch:.1f} Å = {pitch / self.apix_out.value():.1f} pixels. "
                f"Projection: {self.length.value()} × {self.width.value()} pixels."
            )
        self.info.setText(text)

    def _browse_output(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the projection as", self.output.text(), "MRC (*.mrc)"
        )
        if path:
            self.output.setText(path)

    # ---- computing ---------------------------------------------------------

    def parameters(self) -> dict:
        """The arguments of :func:`helicon.lib.pitch_projection.pitch_projection`
        (with ``new_apix``) the panel holds."""
        return dict(
            twist=self.twist.value(),
            rise=self.rise.value(),
            csym=self.csym.value(),
            z_fraction=self.z_percent.value() / 100,
            new_apix=self.apix_out.value(),
            length=self.length.value(),
            width=self.width.value(),
            axial_rotation=self.rotation.value(),
            vertical=self.axis.currentText() == "Vertical",
        )

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def compute(self) -> None:
        """Make the projection in the background, then save and show it."""
        if self.is_running():
            return
        if self.rise.value() <= 0:
            QMessageBox.warning(self, "Pitch Projection", "Enter a positive rise.")
            return
        output = self.output.text().strip()
        if not output:
            QMessageBox.warning(self, "Pitch Projection", "Enter where to save it.")
            return
        self.compute_btn.setEnabled(False)
        self.progress.setRange(0, self.length.value())
        self.progress.setValue(0)
        self.status.setText("Computing…")
        worker = _ProjectionWorker(self._map_path, self.parameters(), output, self)
        worker.progressed.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(lambda: self.compute_btn.setEnabled(True))
        self._worker = worker
        worker.start()

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def _on_done(self, path: str) -> None:
        self.progress.setValue(self.progress.maximum())
        self.status.setText(f"Saved to {path}")
        self.result_path = path
        if self._open_result is not None:
            try:
                self._open_result(path)
            except Exception as exc:
                self.status.setText(f"Saved to {path}, but not shown: {exc}")

    def _on_failed(self, message: str) -> None:
        self.status.setText(f"Failed: {message}")

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            from helicon.lib.gui.workers import release_threads

            release_threads([self._worker])
        super().closeEvent(event)


def _launch_pitch_projection(path: str, parent=None, open_result=None):
    """Open the Pitch Projection panel for a map of a helical RELION job.

    Parameters
    ----------
    path : str
        The map.
    parent : QWidget, optional
        The file browser; the panel is placed beside it.
    open_result : callable, optional
        Shows the saved projection (called with its path).

    Returns
    -------
    PitchProjectionDialog or None
        The open panel; None when the map could not be read.
    """
    try:
        dialog = PitchProjectionDialog(path, open_result=open_result, parent=parent)
    except Exception as exc:
        QMessageBox.critical(
            None, "Pitch Projection", f"Failed to open Pitch Projection:\n{exc}"
        )
        return None
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    if parent is not None:
        geo = parent.geometry()
        dialog.move(geo.x() + geo.width() // 2, geo.y() + 40)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog
