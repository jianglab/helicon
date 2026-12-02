"""helicon display: scale bars, and saving a gallery image at its own size."""

from types import SimpleNamespace
from unittest.mock import patch

import mrcfile
import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication, QFileDialog

from helicon.lib.gui import plane_export as pe
from helicon.lib.gui import viewer as gv
from helicon.lib.gui.gallery_backends import ProjectionGallery
from helicon.lib.gui.gallery_widget import ImageGalleryWidget


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def scale_bar_off():
    """Each test starts, and leaves, with scale bars hidden."""
    pe.set_scale_bar_enabled(False)
    yield
    pe.set_scale_bar_enabled(False)


def white_columns(qimg: QImage) -> int:
    """Number of columns holding a pure white pixel."""
    cols = 0
    for x in range(qimg.width()):
        if any(
            qimg.pixelColor(x, y) == QColor(255, 255, 255) for y in range(qimg.height())
        ):
            cols += 1
    return cols


def save_with_dialog(action, out):
    """Run ``action`` with the save dialog answering ``out``; return its name."""
    captured = {}
    with (
        patch.object(QFileDialog, "exec", lambda self: QFileDialog.Accepted),
        patch.object(QFileDialog, "selectedFiles", lambda self: [str(out)]),
        patch.object(
            QFileDialog, "selectFile", lambda self, n: captured.update(name=n)
        ),
    ):
        action()
    return captured.get("name")


class TestScaleBarLength:
    @pytest.mark.parametrize(
        "width, length",
        [(200, 20), (256, 50), (1000, 200), (4000, 500), (5, 1), (3, 0.5)],
    )
    def test_round_length_below_a_fifth_of_the_width(self, width, length):
        assert pe.nice_scale_bar_length(width) == pytest.approx(length)

    def test_no_width_no_bar(self):
        assert pe.nice_scale_bar_length(0) == 0

    @pytest.mark.parametrize(
        "angstrom, text",
        [(50, "50 Å"), (0.5, "0.5 Å"), (2000, "200 nm"), (20000, "2 µm")],
    )
    def test_label(self, angstrom, text):
        assert pe.format_length(angstrom) == text


class TestDrawScaleBar:
    def test_bar_is_as_long_as_its_length_in_pixels(self, qapp):
        image = QImage(200, 100, QImage.Format_Grayscale8)
        image.fill(0)
        # 2 Å/px: the image is 400 Å wide, the bar 50 Å = 25 px
        out = pe.draw_scale_bar(image, 2.0)
        assert (out.width(), out.height()) == (200, 100)
        assert white_columns(out) == pytest.approx(25, abs=2)

    def test_the_bar_is_in_the_lower_right_corner(self, qapp):
        image = QImage(200, 100, QImage.Format_Grayscale8)
        image.fill(0)
        out = pe.draw_scale_bar(image, 1.0)
        white = [
            (x, y)
            for x in range(200)
            for y in range(100)
            if out.pixelColor(x, y) == QColor(255, 255, 255)
        ]
        assert min(x for x, _ in white) > 100
        assert min(y for _, y in white) > 50

    def test_no_pixel_size_draws_nothing(self, qapp):
        image = QImage(50, 50, QImage.Format_Grayscale8)
        image.fill(0)
        assert white_columns(pe.draw_scale_bar(image, 0.0)) == 0


class TestScaleBarSetting:
    def test_is_remembered(self):
        assert pe.scale_bar_enabled() is False
        pe.set_scale_bar_enabled(True)
        assert pe.scale_bar_enabled() is True

    def test_slice_view_toggle_shows_napari_bar_in_angstrom(self):
        viewer = SimpleNamespace(scale_bar=SimpleNamespace(visible=False, unit=None))
        gv._toggle_scale_bar(viewer, True)
        assert viewer.scale_bar.visible is True
        assert viewer.scale_bar.unit == "angstrom"
        assert pe.scale_bar_enabled() is True
        gv._toggle_scale_bar(viewer, False)
        assert viewer.scale_bar.visible is False
        assert pe.scale_bar_enabled() is False


def slice_info(plane, apix=2.0):
    layer = SimpleNamespace(
        contrast_limits=(0.0, 1.0),
        gamma=1.0,
        colormap=SimpleNamespace(name="gray"),
    )
    return {"plane": plane, "apix": (apix,) * 3, "label": None, "layer": layer}


class TestSliceScaleBar:
    def test_png_gets_the_bar_only_when_asked(self, qapp, tmp_path):
        info = slice_info(np.zeros((100, 200), dtype=np.float32))
        plain, barred = tmp_path / "plain.png", tmp_path / "bar.png"
        gv._write_slice(plain, info)
        gv._write_slice(barred, info, scale_bar=True)
        assert white_columns(QImage(str(plain))) == 0
        assert white_columns(QImage(str(barred))) == pytest.approx(25, abs=2)
        assert QImage(str(barred)).size() == QImage(str(plain)).size()

    def test_mrc_never_gets_a_bar(self, tmp_path):
        info = slice_info(np.zeros((100, 200), dtype=np.float32))
        out = tmp_path / "slice.mrc"
        gv._write_slice(out, info, scale_bar=True)
        with mrcfile.open(out) as mrc:
            assert not mrc.data.any()


def make_gallery(qapp, frames, apix=None, native=None, labels=None):
    widget = ImageGalleryWidget()
    h, w = frames[0].shape
    widget.set_data(
        frames.__getitem__,
        len(frames),
        w,
        h,
        None,
        labels=labels,
        source_name="map.mrc",
    )
    widget.set_pixel_size(apix, native_fn=native)
    return widget


class TestGallerySaveImage:
    def test_mrc_has_the_unpadded_image_and_pixel_size(self, qapp, tmp_path):
        native = [np.arange(12, dtype=np.float32).reshape(3, 4)]
        padded = [np.zeros((4, 4), dtype=np.float32)]
        widget = make_gallery(
            qapp, padded, apix=1.5, native=native.__getitem__, labels=["Y projection"]
        )
        out = tmp_path / "out.mrc"
        name = save_with_dialog(lambda: widget.save_image(0), out)
        assert name == "map_Y_projection.mrc"
        with mrcfile.open(out) as mrc:
            assert np.array_equal(mrc.data, native[0])
            assert float(mrc.voxel_size.x) == pytest.approx(1.5)

    def test_without_native_images_the_tile_image_is_saved(self, qapp, tmp_path):
        frames = [np.full((5, 6), k, dtype=np.float32) for k in range(3)]
        widget = make_gallery(qapp, frames, apix=1.0)
        out = tmp_path / "out.mrc"
        name = save_with_dialog(lambda: widget.save_image(2), out)
        assert name == "map_2.mrc"
        with mrcfile.open(out) as mrc:
            assert np.array_equal(mrc.data, frames[2])

    def test_png_has_one_pixel_per_image_pixel_and_the_bar(self, qapp, tmp_path):
        frame = np.zeros((100, 200), dtype=np.float32)
        frame[0, 0] = 1.0  # some contrast
        widget = make_gallery(qapp, [frame], apix=2.0)
        widget.set_show_scale_bar(True)
        out = tmp_path / "out.png"
        save_with_dialog(lambda: widget.save_image(0), out)
        saved = QImage(str(out))
        assert (saved.width(), saved.height()) == (200, 100)
        assert white_columns(saved) >= 20

    def test_unknown_pixel_size_saves_without_a_bar(self, qapp, tmp_path):
        widget = make_gallery(qapp, [np.zeros((100, 200), dtype=np.float32)])
        widget.set_show_scale_bar(True)
        out = tmp_path / "out.png"
        save_with_dialog(lambda: widget.save_image(0), out)
        assert white_columns(QImage(str(out))) == 0


def changed_pixels(a: QImage, b: QImage, rect) -> list:
    """Pixels inside ``rect`` that differ between two renders."""
    return [
        (x, y)
        for x in range(rect.left(), rect.right() + 1)
        for y in range(rect.top(), rect.bottom() + 1)
        if a.pixelColor(x, y) != b.pixelColor(x, y)
    ]


class TestGalleryScaleBarOnScreen:
    def render(self, widget):
        widget.resize(300, 300)
        return widget.grab().toImage()

    def test_tiles_show_the_bar_only_when_turned_on(self, qapp):
        frame = np.zeros((128, 128), dtype=np.float32)
        widget = make_gallery(qapp, [frame], apix=2.0)
        widget.set_show_labels(False)
        before = self.render(widget)
        widget.set_show_scale_bar(True)
        after = self.render(widget)
        tile = widget._coords[0]
        changed = changed_pixels(before, after, tile)
        assert changed
        # in the lower right of the tile, and white
        assert min(x for x, _ in changed) > tile.center().x()
        assert min(y for _, y in changed) > tile.center().y()
        assert any(after.pixelColor(x, y) == QColor(255, 255, 255) for x, y in changed)
        assert pe.scale_bar_enabled() is True

    def test_no_bar_without_a_pixel_size(self, qapp):
        widget = make_gallery(qapp, [np.zeros((128, 128), dtype=np.float32)])
        widget.set_show_labels(False)
        before = self.render(widget)
        widget.set_show_scale_bar(True)
        after = self.render(widget)
        assert changed_pixels(before, after, widget._coords[0]) == []

    def test_new_data_forgets_the_pixel_size(self, qapp):
        widget = make_gallery(qapp, [np.zeros((8, 8), dtype=np.float32)], apix=2.0)
        frames = [np.zeros((8, 8), dtype=np.float32)]
        widget.set_data(frames.__getitem__, 1, 8, 8, None)
        assert widget._apix is None


class TestProjectionGallery:
    def test_projections_save_without_their_padding(self):
        proj = [
            np.ones((6, 8), dtype=np.float32),
            np.ones((4, 8), dtype=np.float32),
            np.ones((4, 6), dtype=np.float32),
        ]
        gallery = ProjectionGallery("map.mrc", proj, apix=2.0)
        # the tiles are padded to one size, the saved images are not
        assert gallery._read_fn(1).shape == (8, 8)
        assert gallery._native_fn(1).shape == (4, 8)
        assert gallery._native_fn(2).shape == (4, 6)
