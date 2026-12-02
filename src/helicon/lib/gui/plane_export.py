"""Save one 2D image of ``helicon display`` at its own size, and draw scale bars.

The slice view ("Save Slice As…") and the galleries ("Save Image As…") save an
image with one pixel per map pixel: an MRC file keeps the values and the pixel
size, a PNG/TIFF the displayed contrast, with a scale bar when it is shown.
The scale bar setting is shared by the slice view and the galleries.
"""

from __future__ import annotations

import math
from pathlib import Path

#: QSettings key ("helicon", "display") of the scale bar setting.
SCALE_BAR_KEY = "scale_bar"

#: Suffixes of the formats a plane can be written to.
MRC_SUFFIXES = (".mrc", ".map", ".mrcs")
IMAGE_SUFFIXES = (".png", ".tif", ".tiff")

#: Name filter of the save dialog.
SAVE_FILTER = (
    "MRC, values and pixel size (*.mrc);;"
    "Image, displayed contrast (*.png *.tiff *.tif)"
)


def scale_bar_enabled() -> bool:
    """Whether scale bars are shown (and drawn on saved PNG/TIFF images)."""
    from helicon.lib.gui.viewer import _get_qsettings

    value = _get_qsettings().value(SCALE_BAR_KEY, False)
    if isinstance(value, str):
        return value.lower() in ("true", "1", "yes")
    return bool(value)


def set_scale_bar_enabled(on: bool) -> None:
    """Remember whether scale bars are shown."""
    from helicon.lib.gui.viewer import _get_qsettings

    _get_qsettings().setValue(SCALE_BAR_KEY, bool(on))


def nice_scale_bar_length(width_angstrom: float, fraction: float = 0.2) -> float:
    """A round scale bar length (1, 2 or 5 times a power of ten) in Å.

    Parameters
    ----------
    width_angstrom : float
        Width of the image in Å.
    fraction : float, optional
        The bar is the round length nearest below this fraction of the width.

    Returns
    -------
    float
        The length in Å; 0 for an image without width.
    """
    target = width_angstrom * fraction
    if not target > 0 or not math.isfinite(target):
        return 0.0
    power = 10.0 ** math.floor(math.log10(target))
    for step in (5.0, 2.0, 1.0):
        if step * power <= target:
            return step * power
    return power


def format_length(angstrom: float) -> str:
    """Label of a scale bar: ``"50 Å"``, ``"0.5 Å"``, ``"2 µm"``."""
    if angstrom >= 10000:
        value, unit = angstrom / 10000, "µm"
    elif angstrom >= 1000:
        value, unit = angstrom / 10, "nm"
    else:
        value, unit = angstrom, "Å"
    text = f"{value:.3g}"
    return f"{text} {unit}"


def paint_scale_bar(painter, rect, apix_on_screen: float, length: float) -> bool:
    """Draw a scale bar in the lower right corner of ``rect``.

    Parameters
    ----------
    painter : PySide6.QtGui.QPainter
        An active painter.
    rect : PySide6.QtCore.QRect
        The area of the image on the paint device.
    apix_on_screen : float
        Å per device pixel of the image as drawn.
    length : float
        Bar length in Å (see :func:`nice_scale_bar_length`).

    Returns
    -------
    bool
        False when nothing was drawn (no pixel size, or a bar too short).
    """
    from PySide6.QtCore import QRect, QRectF, Qt
    from PySide6.QtGui import QColor, QFont

    if not (apix_on_screen > 0 and length > 0):
        return False
    bar_px = length / apix_on_screen
    if bar_px < 4 or bar_px > rect.width():
        return False

    size = min(rect.width(), rect.height())
    margin = int(round(max(3.0, size * 0.04)))
    thickness = int(round(max(3.0, size * 0.02)))
    width = int(round(bar_px))
    x1 = rect.x() + rect.width() - margin
    x0 = x1 - width
    y1 = rect.y() + rect.height() - margin
    y0 = y1 - thickness

    painter.save()
    # pixel-aligned: a solid white bar on a 1-pixel dark border, so it reads
    # on bright and dark images alike
    painter.fillRect(
        QRect(x0 - 1, y0 - 1, width + 2, thickness + 2), QColor(0, 0, 0, 200)
    )
    painter.fillRect(QRect(x0, y0, width, thickness), QColor(255, 255, 255))
    painter.setRenderHint(painter.RenderHint.Antialiasing, True)

    # A label only where it is readable.
    font_px = int(round(size * 0.05))
    if font_px >= 8:
        font = QFont(painter.font())
        font.setPixelSize(font_px)
        font.setBold(True)
        painter.setFont(font)
        text = format_length(length)
        metrics = painter.fontMetrics()
        text_w = metrics.horizontalAdvance(text)
        text_h = metrics.height()
        cx = (x0 + x1) / 2
        box = QRectF(cx - text_w / 2, y0 - text_h - 2, text_w, text_h)
        # a label wider than the bar stays inside the image
        right = rect.x() + rect.width() - 2
        if box.right() > right:
            box.moveRight(right)
        # A dark halo keeps white text readable on a bright image.
        painter.setPen(QColor(0, 0, 0, 200))
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            painter.drawText(box.translated(dx, dy), Qt.AlignCenter, text)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(box, Qt.AlignCenter, text)
    painter.restore()
    return True


def draw_scale_bar(qimage, apix: float, length: float | None = None):
    """A copy of ``qimage`` with a scale bar burnt in.

    Parameters
    ----------
    qimage : PySide6.QtGui.QImage
        The image, one pixel per map pixel.
    apix : float
        Pixel size in Å.
    length : float, optional
        Bar length in Å; by default a round length near a fifth of the width.

    Returns
    -------
    PySide6.QtGui.QImage
        An ARGB32 image (the input unchanged in content if no bar fits).
    """
    from PySide6.QtGui import QImage, QPainter

    out = qimage.convertToFormat(QImage.Format_ARGB32)
    if length is None:
        length = nice_scale_bar_length(out.width() * apix)
    painter = QPainter(out)
    try:
        paint_scale_bar(painter, out.rect(), apix, length)
    finally:
        painter.end()
    return out


def uint8_to_qimage(arr):
    """A QImage (owning its pixels) of an ``(h, w)`` or ``(h, w, 4)`` uint8 array."""
    import numpy as np
    from PySide6.QtGui import QImage

    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        qimg = QImage(arr.data, w, h, w, QImage.Format_Grayscale8)
    else:
        qimg = QImage(arr.data, w, h, w * 4, QImage.Format_RGBA8888)
    return qimg.copy()


def write_plane(path, plane, apix, render, scale_bar: bool = False) -> None:
    """Write a 2D image at its own size.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file; the suffix chooses the format.
    plane : numpy.ndarray
        2D data, rows and columns as shown.
    apix : tuple of float or float or None
        ``(column, row, third)`` pixel sizes in Å, or one size for all; the
        MRC header gets them, a scale bar uses the column size. ``None`` when
        unknown (no scale bar, voxel size left at 0).
    render : callable
        ``render(plane) -> QImage``: the displayed image, for PNG/TIFF.
    scale_bar : bool, optional
        Burn a scale bar into a PNG/TIFF image.

    Raises
    ------
    ValueError
        For an unsupported suffix.
    OSError
        If the image cannot be written.
    """
    import numpy as np

    path = Path(path)
    ext = path.suffix.lower()
    if apix is not None and not isinstance(apix, (tuple, list)):
        apix = (float(apix),) * 3
    if ext in MRC_SUFFIXES:
        import mrcfile
        from mrcfile.utils import mode_from_dtype

        try:
            mode_from_dtype(plane.dtype)
        except ValueError:
            plane = plane.astype(np.float32)
        with mrcfile.new(str(path), overwrite=True) as mrc:
            mrc.set_data(np.ascontiguousarray(plane))
            if apix is not None:
                mrc.voxel_size = tuple(float(a) for a in apix)
        return
    if ext in IMAGE_SUFFIXES:
        qimg = render(plane)
        if scale_bar and apix is not None and apix[0] > 0:
            qimg = draw_scale_bar(qimg, float(apix[0]))
        if not qimg.save(str(path)):
            raise OSError(f"could not write {path}")
        return
    raise ValueError(f"unsupported format: {ext or path.name}")


def safe_stem(text: str) -> str:
    """``text`` made into part of a file name ("Z projection" -> "Z_projection")."""
    import re

    stem = re.sub(r"[^\w.+-]+", "_", text.strip()).strip("_")
    return stem or "image"


def ask_save_path(parent, title: str, stem: str) -> str | None:
    """The file the user picks for a plane (``stem`` + ``.mrc`` suggested).

    Returns
    -------
    str or None
        None if the dialog was cancelled.
    """
    from PySide6.QtWidgets import QFileDialog

    dlg = QFileDialog(parent, title)
    dlg.setAcceptMode(QFileDialog.AcceptSave)
    dlg.setNameFilter(SAVE_FILTER)
    dlg.setDefaultSuffix("mrc")
    dlg.selectFile(stem + ".mrc")
    if not dlg.exec():
        return None
    selected = dlg.selectedFiles()
    return selected[0] if selected else None


def save_plane_interactively(
    parent, title, stem, plane, apix, render, scale_bar=None
) -> str | None:
    """Ask for a file and write the plane to it; warn if it cannot be written.

    Parameters
    ----------
    parent : QWidget or None
        Parent of the dialogs.
    title : str
        Title of the save dialog.
    stem : str
        Suggested file name, without suffix.
    plane, apix, render
        As for :func:`write_plane`.
    scale_bar : bool, optional
        Defaults to the saved scale bar setting.

    Returns
    -------
    str or None
        The file written, or None.
    """
    path = ask_save_path(parent, title, stem)
    if path is None:
        return None
    if scale_bar is None:
        scale_bar = scale_bar_enabled()
    try:
        write_plane(path, plane, apix, render, scale_bar=scale_bar)
    except (OSError, ValueError) as exc:
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.warning(parent, title, str(exc))
        return None
    return path
