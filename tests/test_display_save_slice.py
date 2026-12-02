"""helicon display: "Save Slice As…" saves the shown plane at the map's own size."""

from types import SimpleNamespace
from unittest.mock import patch

import mrcfile
import numpy as np
import pytest
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QFileDialog

from helicon.lib.gui import viewer as gv

# napari's slider orders for the Z / Y / X directions of the slice view
# (_SliceDirectionWidget); the last two axes of an order are displayed,
# the first of them vertically.
ORDER_Z, ORDER_Y, ORDER_X = (0, 1, 2), (1, 2, 0), (2, 0, 1)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class FakeColormap:
    def __init__(self, name):
        self.name = name

    def map(self, values):
        # red ramp: (v, 0, 0, 1)
        values = np.asarray(values, dtype=float)
        out = np.zeros((values.size, 4))
        out[:, 0] = values
        out[:, 3] = 1.0
        return out


def make_layer(data, scale=None, *, rgb=False, colormap="gray", limits=None):
    scale = scale or (1.0,) * data.ndim
    return SimpleNamespace(
        data=data,
        scale=tuple(scale),
        translate=(0.0,) * data.ndim,
        rgb=rgb,
        visible=True,
        multiscale=False,
        contrast_limits=limits or (float(data.min()), float(data.max())),
        gamma=1.0,
        colormap=FakeColormap(colormap),
    )


def make_viewer(layers, *, order=ORDER_Z, step=None, ndisplay=2, active=None):
    """A napari-like viewer showing ``layers`` at index ``step`` of each axis."""
    first = layers[0]
    ndim = first.data.ndim
    step = step if step is not None else [0] * ndim
    point = [s * sc for s, sc in zip(step, first.scale)]
    dims = SimpleNamespace(
        ndisplay=ndisplay,
        displayed=tuple(order[-ndisplay:]),
        point=tuple(point),
    )
    layer_list = Layers(layers)
    layer_list.selection = SimpleNamespace(active=active)
    return SimpleNamespace(dims=dims, layers=layer_list, _source_name="map.mrc")


class Layers(list):
    """napari's layer list: iterable, with a selection."""


@pytest.fixture
def volume():
    nz, ny, nx = 6, 7, 8
    return np.arange(nz * ny * nx, dtype=np.float32).reshape(nz, ny, nx)


class TestCurrentSlice:
    def test_z_view_saves_the_shown_z_plane_with_the_pixel_size(self, volume):
        viewer = make_viewer([make_layer(volume, (2.0, 2.0, 2.0))], step=[3, 0, 0])
        info = gv._current_slice(viewer)
        assert np.array_equal(info["plane"], volume[3])
        assert info["plane"].shape == (7, 8)
        assert info["apix"] == (2.0, 2.0, 2.0)
        assert info["label"] == "z3"

    def test_y_view_keeps_the_on_screen_rows_and_columns(self, volume):
        # Y order displays X vertically and Z horizontally.
        viewer = make_viewer([make_layer(volume)], order=ORDER_Y, step=[0, 4, 0])
        info = gv._current_slice(viewer)
        assert np.array_equal(info["plane"], volume[:, 4, :].T)
        assert info["plane"].shape == (8, 6)
        assert info["label"] == "y4"

    def test_x_view(self, volume):
        # X order displays Z vertically and Y horizontally.
        viewer = make_viewer([make_layer(volume)], order=ORDER_X, step=[0, 0, 5])
        info = gv._current_slice(viewer)
        assert np.array_equal(info["plane"], volume[:, :, 5])
        assert info["label"] == "x5"

    def test_pixel_sizes_follow_the_displayed_axes(self, volume):
        layer = make_layer(volume, (3.0, 2.0, 1.0))
        viewer = make_viewer([layer], order=ORDER_Y, step=[0, 1, 0])
        # columns are Z (3 Å), rows X (1 Å), the sliced axis Y (2 Å)
        assert gv._current_slice(viewer)["apix"] == (3.0, 1.0, 2.0)

    def test_point_outside_the_map_is_clamped(self, volume):
        viewer = make_viewer([make_layer(volume)], step=[99, 0, 0])
        assert gv._current_slice(viewer)["label"] == "z5"

    def test_a_3d_view_has_no_slice(self, volume):
        viewer = make_viewer([make_layer(volume)], ndisplay=3)
        assert gv._current_slice(viewer) is None

    def test_a_2d_image_is_saved_whole(self):
        image = np.arange(20, dtype=np.float32).reshape(4, 5)
        viewer = make_viewer([make_layer(image, (1.5, 1.5))], order=(0, 1))
        info = gv._current_slice(viewer)
        assert np.array_equal(info["plane"], image)
        assert info["label"] is None
        assert info["apix"] == (1.5, 1.5, 1.5)

    def test_rgb_layers_are_skipped(self, volume):
        rgb = make_layer(np.zeros((6, 7, 8), dtype=np.uint8), rgb=True)
        gray = make_layer(volume)
        viewer = make_viewer([gray, rgb], step=[2, 0, 0], active=rgb)
        assert np.array_equal(gv._current_slice(viewer)["plane"], volume[2])

    def test_no_image_layer(self):
        viewer = make_viewer([make_layer(np.zeros((2, 2)))], order=(0, 1))
        viewer.layers.clear()
        assert gv._current_slice(viewer) is None


class TestWriteSlice:
    def test_mrc_keeps_values_and_pixel_size(self, volume, tmp_path):
        layer = make_layer(volume, (3.0, 2.0, 1.0))
        viewer = make_viewer([layer], step=[2, 0, 0])
        out = tmp_path / "slice.mrc"
        gv._write_slice(out, gv._current_slice(viewer))
        with mrcfile.open(out) as mrc:
            assert np.array_equal(mrc.data, volume[2])
            assert mrc.data.dtype == np.float32
            assert float(mrc.voxel_size.x) == pytest.approx(1.0)
            assert float(mrc.voxel_size.y) == pytest.approx(2.0)
            assert float(mrc.voxel_size.z) == pytest.approx(3.0)

    def test_mrc_converts_unsupported_dtypes_to_float32(self, tmp_path):
        image = np.arange(12, dtype=np.float64).reshape(3, 4)
        viewer = make_viewer([make_layer(image)], order=(0, 1))
        out = tmp_path / "slice.mrc"
        gv._write_slice(out, gv._current_slice(viewer))
        with mrcfile.open(out) as mrc:
            assert mrc.data.dtype == np.float32
            assert np.array_equal(mrc.data, image)

    def test_png_has_one_pixel_per_map_pixel_and_the_contrast(
        self, qapp, volume, tmp_path
    ):
        image = np.array([[0.0, 5.0, 10.0, 20.0]] * 3, dtype=np.float32)
        layer = make_layer(image, limits=(0.0, 10.0))
        viewer = make_viewer([layer], order=(0, 1))
        out = tmp_path / "slice.png"
        gv._write_slice(out, gv._current_slice(viewer))
        saved = QImage(str(out))
        assert (saved.width(), saved.height()) == (4, 3)
        grays = [saved.pixelColor(x, 0).red() for x in range(4)]
        assert grays == [0, 128, 255, 255]

    def test_tiff_with_a_colormap_is_rgba(self, qapp, tmp_path):
        image = np.array([[0.0, 1.0]], dtype=np.float32)
        layer = make_layer(image, colormap="red", limits=(0.0, 1.0))
        viewer = make_viewer([layer], order=(0, 1))
        out = tmp_path / "slice.tif"
        gv._write_slice(out, gv._current_slice(viewer))
        saved = QImage(str(out))
        assert (saved.width(), saved.height()) == (2, 1)
        assert saved.pixelColor(1, 0).red() == 255
        assert saved.pixelColor(1, 0).green() == 0

    def test_unknown_suffix_is_refused(self, tmp_path):
        image = np.zeros((2, 2), dtype=np.float32)
        viewer = make_viewer([make_layer(image)], order=(0, 1))
        with pytest.raises(ValueError):
            gv._write_slice(tmp_path / "slice.jpg2", gv._current_slice(viewer))


class TestSaveSlice:
    def test_dialog_suggests_the_map_name_and_plane_and_writes_it(
        self, qapp, volume, tmp_path
    ):
        viewer = make_viewer([make_layer(volume, (2.0, 2.0, 2.0))], step=[3, 0, 0])
        out = tmp_path / "chosen.mrc"
        captured = {}

        with (
            patch.object(QFileDialog, "exec", lambda self: QFileDialog.Accepted),
            patch.object(QFileDialog, "selectedFiles", lambda self: [str(out)]),
            patch.object(
                QFileDialog, "selectFile", lambda self, n: captured.update(name=n)
            ),
        ):
            gv._save_slice(viewer)
        assert captured["name"] == "map_z3.mrc"
        with mrcfile.open(out) as mrc:
            assert np.array_equal(mrc.data, volume[3])

    def test_cancel_writes_nothing(self, qapp, volume, tmp_path):
        viewer = make_viewer([make_layer(volume)])
        with patch.object(QFileDialog, "exec", lambda self: 0):
            gv._save_slice(viewer)
        assert list(tmp_path.iterdir()) == []

    def test_3d_view_opens_no_dialog(self, qapp, volume):
        viewer = make_viewer([make_layer(volume)], ndisplay=3)
        with patch.object(QFileDialog, "exec") as exec_:
            gv._save_slice(viewer)
        exec_.assert_not_called()
