"""Gallery classes for displaying image stacks with type-specific controls.

Each gallery type handles its own data parsing, read function, labels, and
panel UI configuration. The base class manages window creation, reuse, and
the common brightness/contrast/gamma panel.

Gallery Types
-------------
- ``StackGallery``: Plain .mrcs stacks, data.star files, or generic read_fn.
- ``Class3dGallery``: Class3D optimiser/model.star → XYZ slices + abundance.
- ``Refine3dGallery``: Refine3D optimiser/model.star → XYZ slices.
- ``Class2dGallery``: Class2D optimiser/model.star → class averages + sort.
- ``ProjectionGallery``: a 3D map → its projections along Z, Y and X.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _open_mrc(path):
    """Open an MRC file memory-mapped, or fully when it cannot be mapped.

    Memory mapping reads just the slices used; a compressed file (``.gz``,
    ``.bz2``) cannot be mapped and is read whole instead.

    Parameters
    ----------
    path : str or Path
        The MRC file.

    Returns
    -------
    mrcfile.mrcfile.MrcFile
        An open file, to be used as a context manager.
    """
    import mrcfile

    try:
        return mrcfile.mmap(path, mode="r", permissive=True)
    except ValueError:
        return mrcfile.open(path, mode="r", permissive=True)


class BaseGallery:
    """Base class for all gallery types.

    Manages window creation, reuse, and common panel infrastructure.
    Subclasses must implement ``_parse()``, ``_read_image()``, and
    ``_setup_panel()``.

    Parameters
    ----------
    star_path : str
        Path to the star file (or mrcs for StackGallery).
    """

    def __init__(self, star_path: str) -> None:
        self.star_path = star_path
        self._parsed = False
        self._n = 0
        self._img_w = 0
        self._img_h = 0
        self._apix = 1.0
        self._labels: list[str] = []
        # text shown when the mouse rests on an image, one per image (optional)
        self._tooltips: list[str] | None = None
        self._read_fn: Callable[[int], np.ndarray] | None = None
        # the images at their own size, when the tiles are padded (optional)
        self._native_fn: Callable[[int], np.ndarray] | None = None

    def open(self, reuse_window: Any | None = None, tracker=None) -> Any | None:
        """Open the gallery window, optionally reusing an existing one.

        Parameters
        ----------
        reuse_window : QMainWindow, optional
            Window to reuse instead of creating a new one.
        tracker : _DisplayTracker, optional
            Tracker to register new windows with for lifecycle management.

        Returns
        -------
        QMainWindow or None
            The gallery window, or None if parsing failed.
        """
        if not self._parsed:
            self._parse()
        if self._n == 0:
            return None

        from PySide6.QtWidgets import QMainWindow
        from helicon.lib.gui.gallery_widget import ImageGalleryWidget
        from helicon.commands.display import (
            _display_theme_palette,
            _display_theme_stylesheet,
        )

        read_fn = self._read_fn if self._read_fn is not None else self._read_image
        widget = ImageGalleryWidget()
        widget.set_data(
            read_fn,
            self._n,
            self._img_w,
            self._img_h,
            None,
            labels=self._labels,
            source_name=Path(self.star_path).name,
        )
        widget.set_tooltips(self._tooltips)
        widget.set_pixel_size(self._apix, native_fn=self._native_fn)

        from helicon.commands.display import _wrap_gallery_with_panel

        container = _wrap_gallery_with_panel(widget)
        self._setup_panel(container, widget)

        if reuse_window is not None:
            reuse_window.setProperty("helicon_theme_window", True)
            reuse_window.setStyleSheet(_display_theme_stylesheet())
            reuse_window.setPalette(_display_theme_palette())
            from helicon.lib.gui.gallery_widget import _apply_gallery_theme

            _apply_gallery_theme(reuse_window)
            reuse_window.setWindowTitle(f"Helicon - {Path(self.star_path).name}")
            reuse_window.setCentralWidget(container)
            reuse_window.show()
            reuse_window.raise_()
            return reuse_window

        class _GalleryWindow(QMainWindow):
            def closeEvent(self, event):
                if tracker is not None:
                    tracker.on_close(self)
                super().closeEvent(event)

            def changeEvent(self, event):
                from PySide6.QtCore import QEvent

                if (
                    tracker is not None
                    and event.type() == QEvent.Type.ActivationChange
                    and self.isActiveWindow()
                ):
                    tracker.on_activate(self)
                super().changeEvent(event)

        window = _GalleryWindow()
        window.setProperty("helicon_theme_window", True)
        window.setStyleSheet(_display_theme_stylesheet())
        window.setPalette(_display_theme_palette())
        from helicon.lib.gui.gallery_widget import _apply_gallery_theme

        _apply_gallery_theme(window)
        window.setWindowTitle(f"Helicon - {Path(self.star_path).name}")
        window.setCentralWidget(container)
        tile = 128 + widget._panel.min_sep
        window.resize(5 * tile + widget._sb_width, 5 * tile)
        if tracker is not None:
            tracker.register(window)
        from helicon.commands.display import _install_window_shortcuts

        _install_window_shortcuts(window)
        window.show()
        return window

    def _parse(self) -> None:
        """Parse the input file and populate _n, _img_w, _img_h, _apix, _labels, _read_fn."""
        raise NotImplementedError

    def _setup_panel(self, container: Any, widget: Any) -> None:
        """Configure type-specific panel controls. Override in subclasses."""


class OrthogonalGallery:
    """Gallery for 3D MRC volumes — opens the interactive orthogonal viewer.

    Unlike ``BaseGallery`` subclasses, this does not use ``ImageGalleryWidget``.
    It loads the full volume into memory and opens an ``OrthogonalViewerWidget``.

    Parameters
    ----------
    mrc_path : str
        Path to a 3D MRC/MAP file.
    """

    def __init__(self, mrc_path: str) -> None:
        self.mrc_path = mrc_path
        self._volume: np.ndarray | None = None
        self._apix = 1.0
        self._name = Path(mrc_path).name
        self._parsed = False

    def _parse(self) -> None:
        import mrcfile

        with mrcfile.open(self.mrc_path, permissive=True) as mrc:
            data = mrc.data
            if data is None or data.ndim != 3:
                return
            self._volume = data.astype(np.float32)
            self._apix = float(mrc.voxel_size.x) if mrc.voxel_size.x > 0 else 1.0
        self._parsed = True

    def open(self, reuse_window=None, tracker=None):
        if not self._parsed:
            self._parse()
        if self._volume is None:
            return None

        from PySide6.QtWidgets import QMainWindow
        from helicon.lib.gui.gallery_widget import OrthogonalViewerWidget
        from helicon.commands.display import (
            _display_theme_palette,
            _display_theme_stylesheet,
            _wrap_gallery_with_panel,
        )

        widget = OrthogonalViewerWidget(self._volume, apix=self._apix, name=self._name)
        container = _wrap_gallery_with_panel(widget)

        if reuse_window is not None:
            reuse_window.setProperty("helicon_theme_window", True)
            reuse_window.setStyleSheet(_display_theme_stylesheet())
            reuse_window.setPalette(_display_theme_palette())
            from helicon.lib.gui.gallery_widget import _apply_gallery_theme

            _apply_gallery_theme(reuse_window)
            reuse_window.setWindowTitle(f"Helicon - {self._name}")
            reuse_window.setCentralWidget(container)
            reuse_window.show()
            reuse_window.raise_()
            return reuse_window

        class _OrthWindow(QMainWindow):
            def closeEvent(self, event):
                if tracker is not None:
                    tracker.on_close(self)
                super().closeEvent(event)

            def changeEvent(self, event):
                from PySide6.QtCore import QEvent

                if (
                    tracker is not None
                    and event.type() == QEvent.Type.ActivationChange
                    and self.isActiveWindow()
                ):
                    tracker.on_activate(self)
                super().changeEvent(event)

        window = _OrthWindow()
        window.setProperty("helicon_theme_window", True)
        window.setStyleSheet(_display_theme_stylesheet())
        window.setPalette(_display_theme_palette())
        from helicon.lib.gui.gallery_widget import _apply_gallery_theme

        _apply_gallery_theme(window)
        window.setWindowTitle(f"Helicon - {self._name}")
        window.setCentralWidget(container)
        window.resize(800, 600)
        if tracker is not None:
            tracker.register(window)
        from helicon.commands.display import _install_window_shortcuts

        _install_window_shortcuts(window)
        window.show()
        return window


def volume_projections(
    mrc_path: str, slab: int = 64
) -> tuple[list[np.ndarray], float] | None:
    """Project a 3D map along Z, Y and X.

    The map is read memory-mapped, ``slab`` Z sections at a time, so a large
    map is never held whole in memory.

    Parameters
    ----------
    mrc_path : str
        Path to a 3D MRC/MAP file.
    slab : int, optional
        Number of Z sections read at a time.

    Returns
    -------
    tuple of (list of numpy.ndarray, float) or None
        The projections along Z (shape ``(ny, nx)``), Y (``(nz, nx)``) and
        X (``(nz, ny)``), as float32, and the pixel size in Å; ``None`` when
        the file is not a 3D map.
    """
    with _open_mrc(mrc_path) as mrc:
        data = mrc.data
        if data is None or data.ndim != 3 or data.shape[0] < 2:
            return None
        apix = float(mrc.voxel_size.x) if mrc.voxel_size.x > 0 else 1.0
        nz, ny, nx = data.shape
        proj_z = np.zeros((ny, nx), dtype=np.float64)
        proj_y = np.empty((nz, nx), dtype=np.float32)
        proj_x = np.empty((nz, ny), dtype=np.float32)
        for z0 in range(0, nz, slab):
            block = np.asarray(data[z0 : z0 + slab], dtype=np.float32)
            proj_z += block.sum(axis=0, dtype=np.float64)
            proj_y[z0 : z0 + len(block)] = block.sum(axis=1)
            proj_x[z0 : z0 + len(block)] = block.sum(axis=2)
    return [proj_z.astype(np.float32), proj_y, proj_x], apix


def _pad_to_shape(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Centre ``image`` in an array of ``shape``, filled with its border median.

    The gallery draws every tile at one size: the projections of a map that
    is not a cube are padded rather than stretched to it.
    """
    h, w = image.shape
    if (h, w) == tuple(shape):
        return image
    border = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    out = np.full(shape, np.median(border), dtype=image.dtype)
    y0 = (shape[0] - h) // 2
    x0 = (shape[1] - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = image
    return out


class ProjectionGallery(BaseGallery):
    """Gallery of the projections of a 3D map along Z, Y and X.

    Parameters
    ----------
    mrc_path : str
        Path to a 3D MRC/MAP file.
    projections : list of numpy.ndarray, optional
        The projections along Z, Y and X, as ``volume_projections`` returns
        them; computed from the file when not given.
    apix : float, optional
        Pixel size in Å of ``projections``.
    """

    _AXES = ("Z", "Y", "X")

    def __init__(
        self,
        mrc_path: str,
        projections: list[np.ndarray] | None = None,
        apix: float = 1.0,
    ) -> None:
        super().__init__(mrc_path)
        self._frames: list[np.ndarray] = []
        if projections is not None:
            self._set_projections(projections, apix)

    def _parse(self) -> None:
        result = volume_projections(self.star_path)
        if result is not None:
            self._set_projections(*result)
        self._parsed = True

    def _set_projections(self, projections: list[np.ndarray], apix: float) -> None:
        size = max(max(p.shape) for p in projections)
        self._frames = [_pad_to_shape(p, (size, size)) for p in projections]
        # "Save Image As…" saves a projection without the padding
        self._native_fn = list(projections).__getitem__
        self._n = len(self._frames)
        self._img_h = self._img_w = size
        self._apix = apix
        self._labels = [f"{axis} projection" for axis in self._AXES]
        self._read_fn = self._frames.__getitem__
        self._parsed = True


class StackGallery(BaseGallery):
    """Gallery for plain .mrcs stacks, data.star files, or generic read_fn.

    Parameters
    ----------
    star_path : str
        Path to .mrcs file, .star file, or any image source.
    read_fn : callable, optional
        Custom ``read_fn(i) -> ndarray``. If None, auto-detect from file extension.
    n : int, optional
        Number of images. Required if read_fn is provided.
    img_w : int, optional
        Image width. Required if read_fn is provided.
    img_h : int, optional
        Image height. Required if read_fn is provided.
    apix : float, optional
        Pixel size in Angstroms. Defaults to 1.0.
    labels : list of str, optional
        Custom labels for each image.
    """

    def __init__(
        self,
        star_path: str,
        read_fn: Callable[[int], np.ndarray] | None = None,
        n: int = 0,
        img_w: int = 0,
        img_h: int = 0,
        apix: float = 1.0,
        labels: list[str] | None = None,
    ) -> None:
        super().__init__(star_path)
        self._external_read_fn = read_fn
        self._external_n = n
        self._external_img_w = img_w
        self._external_img_h = img_h
        self._external_apix = apix
        self._external_labels = labels

    def _parse(self) -> None:
        if self._external_read_fn is not None:
            self._read_fn = self._external_read_fn
            self._n = self._external_n
            self._img_w = self._external_img_w
            self._img_h = self._external_img_h
            self._apix = self._external_apix
            self._labels = self._external_labels or []
            self._parsed = True
            return

        ext = Path(self.star_path).suffix.lower()
        if ext == ".mrcs":
            self._parse_mrcs()
        elif ext == ".star":
            self._parse_star()
        self._parsed = True

    def _parse_mrcs(self) -> None:
        import mrcfile

        with mrcfile.open(self.star_path, permissive=True) as mrc:
            data = mrc.data
            self._apix = float(mrc.voxel_size.x) if mrc.voxel_size.x > 0 else 1.0
            if data.ndim == 2:
                self._n = 1
                self._img_h, self._img_w = data.shape
            else:
                self._n = data.shape[0]
                self._img_h, self._img_w = data.shape[1], data.shape[2]

        def _read(i: int) -> np.ndarray:
            with mrcfile.open(self.star_path, permissive=True) as mrc:
                d = np.asarray(mrc.data)
                if d.ndim == 2:
                    return d.astype(np.float32)
                return d[i].astype(np.float32)

        self._read_fn = _read
        self._labels = [str(i + 1) for i in range(self._n)]

    def _parse_star(self) -> None:
        from helicon.commands.display import (
            _parse_star_image_refs,
            _LazyStarStack,
        )

        result = _parse_star_image_refs(self.star_path)
        if result is None:
            return
        # four values, not three: the count of unresolvable references comes
        # back too. Unpacking three raised ValueError for every star file
        # opened this way.
        entries, first_shape, first_apix, _n_skipped = result
        self._n = len(entries)
        self._img_w, self._img_h = first_shape[0], first_shape[1]
        self._apix = first_apix

        # first_shape is (nx, ny[, nz]); frames are numpy (ny, nx).
        stack_shape = (self._n, first_shape[1], first_shape[0])
        lazy = _LazyStarStack(entries, stack_shape, None)
        self._read_fn = lazy.__getitem__
        self._labels = [str(i + 1) for i in range(self._n)]


class Class3dGallery(BaseGallery):
    """Gallery for Class3D optimiser/model.star files.

    Displays Z/Y/X center slices of referenced 3D MRC maps with
    abundance labels (_rlnClassDistribution). Z Thickness control
    allows averaging over a specified thickness in Angstroms.
    """

    def __init__(self, star_path: str) -> None:
        super().__init__(star_path)
        self._mrc_paths: list[str] = []
        self._dists: list[float] | None = None
        self._nz_first = 0
        self._z_thickness_a = [0.0]

    def _parse(self) -> None:
        from helicon.commands.display import (
            _parse_optimiser_star,
            _parse_model_star,
            _parse_class2d_model_star,
        )
        import mrcfile

        name = Path(self.star_path).name
        if name.endswith("model.star"):
            self._mrc_paths = _parse_model_star(self.star_path) or []
        else:
            self._mrc_paths = _parse_optimiser_star(self.star_path) or []

        if not self._mrc_paths:
            return

        # Distributions live in the model.star, not the optimiser.star.
        dist_source = self.star_path
        if not Path(self.star_path).name.endswith("model.star"):
            from helicon.commands.display import _find_model_star_from_optimiser

            resolved = _find_model_star_from_optimiser(self.star_path)
            if resolved is not None:
                dist_source = resolved
        parsed = _parse_class2d_model_star(dist_source)
        if parsed is not None:
            _, self._dists = parsed

        with mrcfile.open(self._mrc_paths[0], permissive=True, header_only=True) as mrc:
            self._apix = float(mrc.voxel_size.x) if mrc.voxel_size.x > 0 else 1.0
            self._nz_first = int(mrc.header.nz)

        slices_per_mrc = 3
        self._n = len(self._mrc_paths) * slices_per_mrc

        sample = self._read_image(0)
        self._img_h, self._img_w = sample.shape

        self._labels = self._make_labels(0.0)
        self._parsed = True

    def _read_image(self, i: int) -> np.ndarray:

        mrc_idx = i // 3
        slice_idx = i % 3

        # Memory-map the map so only the requested slice(s) are read.
        with _open_mrc(self._mrc_paths[mrc_idx]) as mrc:
            data = mrc.data
            nz, ny, nx = data.shape
            z_center = nz // 2
            y_center = ny // 2
            x_center = nx // 2

            if slice_idx == 0:
                t_a = self._z_thickness_a[0]
                if t_a > 0.0 and self._apix > 0.0:
                    n_sl = max(1, round(t_a / self._apix))
                    lo = max(0, z_center - n_sl // 2)
                    hi = min(nz, lo + n_sl)
                    sl = np.mean(data[lo:hi, :, :], axis=0).astype(np.float32)
                else:
                    sl = data[z_center, :, :].astype(np.float32)
            elif slice_idx == 1:
                sl = data[:, y_center, :].astype(np.float32)
            else:
                sl = data[:, :, x_center].astype(np.float32)

            return sl

    def _make_labels(self, thickness_a: float) -> list[str]:
        suffix = f" ({thickness_a:.1f} Å)" if thickness_a > 0 else ""
        axis_labels = ["Z", "Y", "X"]
        labels = []
        for mrc_idx in range(len(self._mrc_paths)):
            dist_str = ""
            if self._dists is not None and mrc_idx < len(self._dists):
                dist_str = f" {self._dists[mrc_idx]:.1%}"
            for si in range(3):
                labels.append(
                    f"{mrc_idx + 1}{dist_str}-{axis_labels[si]}"
                    f"{suffix if si == 0 else ''}"
                )
        return labels

    def _setup_panel(self, container: Any, widget: Any) -> None:
        from helicon.lib.gui.gallery_widget import _ControlPanel

        panel = container.findChild(_ControlPanel)
        if panel is not None and self._nz_first > 1:
            max_thickness = self._nz_first * self._apix
            panel.show_z_thickness(True, max_thickness)

            def _on_z_thickness(val):
                self._z_thickness_a[0] = val
                widget._labels = self._make_labels(val)
                widget.invalidate_frames()
                widget.update()

            panel.z_thickness_changed.connect(_on_z_thickness)


class Refine3dGallery(BaseGallery):
    """Gallery for Refine3D optimiser/model.star files.

    Displays Z/Y/X center slices of referenced 3D MRC maps.
    Z Thickness control allows averaging over a specified thickness.
    Does NOT show abundance labels.
    """

    def __init__(self, star_path: str) -> None:
        super().__init__(star_path)
        self._mrc_paths: list[str] = []
        self._nz_first = 0
        self._z_thickness_a = [0.0]

    def _parse(self) -> None:
        from helicon.commands.display import _parse_optimiser_star, _parse_model_star
        import mrcfile

        name = Path(self.star_path).name
        if name.endswith("model.star"):
            self._mrc_paths = _parse_model_star(self.star_path) or []
        else:
            self._mrc_paths = _parse_optimiser_star(self.star_path) or []

        if not self._mrc_paths:
            return

        with mrcfile.open(self._mrc_paths[0], permissive=True, header_only=True) as mrc:
            self._apix = float(mrc.voxel_size.x) if mrc.voxel_size.x > 0 else 1.0
            self._nz_first = int(mrc.header.nz)

        slices_per_mrc = 3
        self._n = len(self._mrc_paths) * slices_per_mrc

        sample = self._read_image(0)
        self._img_h, self._img_w = sample.shape

        self._labels = self._make_labels(0.0)
        self._parsed = True

    def _read_image(self, i: int) -> np.ndarray:

        mrc_idx = i // 3
        slice_idx = i % 3

        # Memory-map the map so only the requested slice(s) are read.
        with _open_mrc(self._mrc_paths[mrc_idx]) as mrc:
            data = mrc.data
            nz, ny, nx = data.shape
            z_center = nz // 2
            y_center = ny // 2
            x_center = nx // 2

            if slice_idx == 0:
                t_a = self._z_thickness_a[0]
                if t_a > 0.0 and self._apix > 0.0:
                    n_sl = max(1, round(t_a / self._apix))
                    lo = max(0, z_center - n_sl // 2)
                    hi = min(nz, lo + n_sl)
                    sl = np.mean(data[lo:hi, :, :], axis=0).astype(np.float32)
                else:
                    sl = data[z_center, :, :].astype(np.float32)
            elif slice_idx == 1:
                sl = data[:, y_center, :].astype(np.float32)
            else:
                sl = data[:, :, x_center].astype(np.float32)

            return sl

    def _make_labels(self, thickness_a: float) -> list[str]:
        suffix = f" ({thickness_a:.1f} Å)" if thickness_a > 0 else ""
        axis_labels = ["Z", "Y", "X"]
        labels = []
        for mrc_idx in range(len(self._mrc_paths)):
            for si in range(3):
                labels.append(
                    f"{mrc_idx + 1}-{axis_labels[si]}" f"{suffix if si == 0 else ''}"
                )
        return labels

    def _setup_panel(self, container: Any, widget: Any) -> None:
        from helicon.lib.gui.gallery_widget import _ControlPanel

        panel = container.findChild(_ControlPanel)
        if panel is not None and self._nz_first > 1:
            max_thickness = self._nz_first * self._apix
            panel.show_z_thickness(True, max_thickness)

            def _on_z_thickness(val):
                self._z_thickness_a[0] = val
                widget._labels = self._make_labels(val)
                widget.invalidate_frames()
                widget.update()

            panel.z_thickness_changed.connect(_on_z_thickness)


class Class2dGallery(BaseGallery):
    """Gallery for Class2D optimiser/model.star files.

    Displays 2D class averages with sort controls and a choice of the
    model.star columns shown as labels.

    Sort modes: ``Helical Type`` (only when the classes table has
    ``rlnHelicalType``; the default then), ``Abundance``, ``Name`` and
    ``None`` (the order of the star file). Each mode remembers its own
    reverse setting.
    """

    #: Pseudo-column of the label menu: the class number (row of the table).
    CLASS_LABEL = "Class"
    #: The column holding each class's share of the particles.
    _dist_column = "rlnClassDistribution"

    def __init__(self, star_path: str) -> None:
        super().__init__(star_path)
        self._entries: list[tuple[str, int]] = []
        self._dists: list[float] = []
        self._table: dict[str, list[str]] = {}
        self._order: list[int] = []
        self._sort_column = "Abundance"
        self._sort_reverse = True
        self._sort_columns = ["Abundance", "Name", "None"]
        self._label_columns: list[str] = [self.CLASS_LABEL, self._dist_column]

    # ---- parsing ----------------------------------------------------------

    def _parse(self) -> None:
        from helicon.lib.gui.star_parsers import (
            _class_distributions,
            _find_model_star_from_optimiser,
            _parse_class2d_model_classes,
        )

        name = Path(self.star_path).name
        if name.endswith("model.star"):
            result = _parse_class2d_model_classes(self.star_path)
        else:
            model_path = _find_model_star_from_optimiser(self.star_path)
            if model_path is None:
                return
            result = _parse_class2d_model_classes(model_path)

        if result is None:
            return
        self._entries, self._table = result
        self._dists = _class_distributions(self._table, len(self._entries))
        self._finish_parse(self._entries[0][0])

    def _finish_parse(self, first_mrc: str) -> None:
        """Set the image geometry, the sort and the labels once the table is read."""
        self._n = len(self._entries)
        if self._n == 0:
            return
        with _open_mrc(first_mrc) as mrc:
            self._apix = float(mrc.voxel_size.x) if mrc.voxel_size.x > 0 else 1.0
            self._img_h, self._img_w = mrc.data.shape[-2:]

        self._load_settings()
        self._apply_sort()
        self._labels = self._make_labels()
        self._tooltips = self._make_tooltips()
        self._parsed = True

    @property
    def has_helical_type(self) -> bool:
        """Whether the classes table carries ``rlnHelicalType``."""
        return "rlnHelicalType" in self._table

    # ---- settings ---------------------------------------------------------

    @staticmethod
    def _get_settings():
        from PySide6.QtCore import QSettings

        return QSettings("helicon", "display")

    def _settings_prefix(self) -> str:
        # helical-type files keep their own choices: their default sort and
        # labels differ, and one kind should not overwrite the other's
        return "class2d_helical/" if self.has_helical_type else ""

    @staticmethod
    def _default_reverse(column: str) -> bool:
        return column == "Abundance"

    def _available_label_columns(self) -> list[str]:
        """The entries of the label menu, in the order the label lines take.

        The class number, the helical type columns, then the other columns of
        the table in file order.
        """
        helical = ["rlnHelicalType", "rlnHelicalTypeProbability"]
        first = [c for c in helical if c in self._table]
        rest = [c for c in self._table if c != "rlnReferenceImage" and c not in first]
        return [self.CLASS_LABEL] + first + rest

    def _in_menu_order(self, columns: list[str]) -> list[str]:
        """``columns`` that the menu offers, in the order of the menu."""
        wanted = set(columns)
        return [c for c in self._available_label_columns() if c in wanted]

    def _default_label_columns(self) -> list[str]:
        if self.has_helical_type:
            # sorted by type: the type and the abundance are what to compare
            return self._in_menu_order(["rlnHelicalType", self._dist_column])
        return self._in_menu_order([self.CLASS_LABEL, self._dist_column])

    def _load_settings(self) -> None:
        self._sort_columns = ["Helical Type"] if self.has_helical_type else []
        self._sort_columns += ["Abundance", "Name", "None"]
        settings = self._get_settings()
        prefix = self._settings_prefix()
        default_sort = "Helical Type" if self.has_helical_type else "Abundance"
        column = settings.value(f"{prefix}sort_column", default_sort, type=str)
        self._sort_column = column if column in self._sort_columns else default_sort
        self._sort_reverse = self._saved_reverse(self._sort_column)

        saved = settings.value(f"{prefix}label_columns", None)
        if isinstance(saved, str):
            # QSettings returns a one-item list as a plain string on some
            # back ends; an empty list may come back as ""
            saved = [saved] if saved else []
        if saved is None:
            self._label_columns = self._default_label_columns()
        else:
            self._label_columns = self._in_menu_order(saved)

    def _saved_reverse(self, column: str) -> bool:
        settings = self._get_settings()
        return settings.value(
            f"{self._settings_prefix()}sort_reverse/{column}",
            self._default_reverse(column),
            type=bool,
        )

    def _save_settings(self) -> None:
        settings = self._get_settings()
        prefix = self._settings_prefix()
        settings.setValue(f"{prefix}sort_column", self._sort_column)
        settings.setValue(
            f"{prefix}sort_reverse/{self._sort_column}", self._sort_reverse
        )
        settings.setValue(f"{prefix}label_columns", list(self._label_columns))

    # ---- sorting and labels -----------------------------------------------

    @staticmethod
    def _as_float(value: str) -> float | None:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _helical_type_order(self) -> list[int]:
        """Classes grouped by helical type, most probable first within a type.

        The types are compared as numbers when every value is one, else as
        text. ``Reverse Sort`` reverses the order of the types only; equal
        probabilities fall back to abundance.
        """
        types = self._table.get("rlnHelicalType", [""] * self._n)
        numeric = [self._as_float(t) for t in types]
        type_keys = numeric if all(v is not None for v in numeric) else list(types)
        probs = [
            self._as_float(v)
            for v in self._table.get("rlnHelicalTypeProbability", [""] * self._n)
        ]
        probs = [-math.inf if v is None else v for v in probs]

        # sort within a type first, then (stably) by type
        order = sorted(range(self._n), key=lambda i: (-probs[i], -self._dists[i]))
        order.sort(key=lambda i: type_keys[i], reverse=self._sort_reverse)
        return order

    def _apply_sort(self) -> None:
        if self._sort_column == "Helical Type" and self.has_helical_type:
            self._order = self._helical_type_order()
            return
        if self._sort_column == "Abundance":
            order = sorted(range(self._n), key=lambda i: self._dists[i])
        elif self._sort_column == "Name":
            order = sorted(range(self._n), key=lambda i: self._entries[i])
        else:  # "None": the order of the star file
            order = list(range(self._n))
        if self._sort_reverse:
            order.reverse()
        self._order = order

    def _format_label_value(self, column: str, value: str) -> str:
        v = self._as_float(value)
        if v is None:
            return value
        if column == self._dist_column:
            return f"{v:.1%}"
        if "." not in value and "e" not in value.lower():
            # an integer column (a class number, a count): as written
            return value
        return f"{v:.4g}"

    def _class_text(self, columns: list[str]) -> list[str]:
        """Per tile, in gallery order: a line per column of ``columns``."""
        texts = []
        for pos in range(self._n):
            orig_idx = self._order[pos]
            lines = []
            for col in columns:
                if col == self.CLASS_LABEL:
                    lines.append(f"Class {orig_idx + 1}")
                    continue
                values = self._table.get(col)
                if values is None:
                    continue
                short = col[3:] if col.startswith("rln") else col
                value = self._format_label_value(col, values[orig_idx])
                lines.append(f"{short}: {value}")
            texts.append("\n".join(lines))
        return texts

    def _make_labels(self) -> list[str]:
        """One label per tile: a line per chosen column, in the menu's order."""
        return self._class_text(self._label_columns)

    def _make_tooltips(self) -> list[str]:
        """One tooltip per tile: every column of the class, chosen or not."""
        return self._class_text(self._available_label_columns())

    def _read_image(self, i: int) -> np.ndarray:

        orig_idx = self._order[i]
        mrc_path, frame_idx = self._entries[orig_idx]
        # Memory-map the class stack so only this one class average is read.
        with _open_mrc(mrc_path) as mrc:
            d = mrc.data
            if d.ndim >= 3:
                d = d[frame_idx]
            return np.array(d, dtype=np.float32)

    # ---- panel ------------------------------------------------------------

    def _setup_panel(self, container: Any, widget: Any) -> None:
        from helicon.lib.gui.gallery_widget import _ControlPanel

        panel = container.findChild(_ControlPanel)
        if panel is None:
            return
        panel.show_sort_ui(True, columns=self._sort_columns)
        panel._sort_column_combo.blockSignals(True)
        panel._sort_column_combo.setCurrentText(self._sort_column)
        panel._sort_column_combo.blockSignals(False)
        panel._sort_reverse_chk.blockSignals(True)
        panel._sort_reverse_chk.setChecked(self._sort_reverse)
        panel._sort_reverse_chk.blockSignals(False)
        panel.show_label_columns_ui(
            True,
            columns=self._available_label_columns(),
            checked=self._label_columns,
        )

        def _refresh(resort: bool) -> None:
            self._save_settings()
            if resort:
                self._apply_sort()
            widget._labels = self._make_labels()
            if resort:
                self._tooltips = self._make_tooltips()
                widget.set_tooltips(self._tooltips)
                widget.invalidate_frames()
            widget.update()

        def _on_sort_column(column: str) -> None:
            if not column:
                return
            self._sort_column = column
            # each mode keeps its own direction
            self._sort_reverse = self._saved_reverse(column)
            panel._sort_reverse_chk.blockSignals(True)
            panel._sort_reverse_chk.setChecked(self._sort_reverse)
            panel._sort_reverse_chk.blockSignals(False)
            _refresh(True)

        def _on_sort_reverse(checked: bool) -> None:
            self._sort_reverse = bool(checked)
            _refresh(True)

        def _on_label_columns(columns: list) -> None:
            self._label_columns = list(columns)
            _refresh(False)

        panel.sort_column_changed.connect(_on_sort_column)
        panel.sort_reverse_changed.connect(_on_sort_reverse)
        panel.label_columns_changed.connect(_on_label_columns)


class CryosparcClass2dGallery(Class2dGallery):
    """Class averages from a CryoSPARC 2D job, sorted by abundance.

    RELION states each class's share directly in ``model.star``. CryoSPARC
    does not state it anywhere: it records one row per class in the averages
    ``.cs`` -- carrying the slice that class occupies in the MRC -- and the
    class each particle was assigned to in the particles ``.cs``. Counting
    those assignments is the abundance.

    Everything else, the sorting and the labels and the window, is the same
    as for RELION, so only the parsing differs: the abundance is the one
    column of its table.
    """

    _dist_column = "Abundance"

    def _parse(self) -> None:

        from helicon.lib import cryosparc_project

        result = cryosparc_project.class_abundance(self.star_path)
        if result is None:
            return
        frames, fractions = result

        self._entries = [(str(self.star_path), int(f)) for f in frames]
        self._dists = [float(v) for v in fractions]
        self._table = {self._dist_column: [repr(v) for v in self._dists]}
        if not self._entries:
            return
        self._finish_parse(str(self.star_path))


def gallery_for_star(star_path: str) -> BaseGallery | None:
    """Create the appropriate gallery class for a star file.

    Parameters
    ----------
    star_path : str
        Path to the star file.

    Returns
    -------
    BaseGallery or None
        The appropriate gallery instance, or None if the file type is not recognized.
    """
    from pathlib import Path

    name = Path(star_path).name
    parts = Path(star_path).parts

    is_class2d = any(p.startswith("Class2D") for p in parts)
    is_class3d = any(p.startswith("Class3D") for p in parts)
    is_refine3d = any(p.startswith("Refine3D") for p in parts)

    if is_class2d and (name.endswith("optimiser.star") or name.endswith("model.star")):
        return Class2dGallery(star_path)
    elif is_class3d and (
        name.endswith("optimiser.star") or name.endswith("model.star")
    ):
        return Class3dGallery(star_path)
    elif is_refine3d and (
        name.endswith("optimiser.star") or name.endswith("model.star")
    ):
        return Refine3dGallery(star_path)
    elif name.endswith("optimiser.star") or name.endswith("model.star"):
        return Class3dGallery(star_path)
    else:
        return None
