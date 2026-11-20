"""A URL download without a target name can be reopened by name, on Windows too.

``download_file_from_url`` returns a ``NamedTemporaryFile`` and every web app
loader reads it by name (``mrcfile.open(fileobj.name)``). Opened with the
default ``delete_on_close=True``, Windows forbade that second open while the
object was alive, so loading any image from a URL failed there with
``PermissionError``.
"""

import gc
import io
import tempfile
from pathlib import Path

import mrcfile
import numpy as np
import pytest
import requests

from helicon.lib import path_utils

URL = "https://example.org/data/classes.mrc"


def _mrc_bytes(data, apix):
    """Return the bytes of an MRC file holding ``data``.

    Parameters
    ----------
    data : numpy.ndarray
        Image stack, (n, y, x).
    apix : float
        Pixel size in Angstroms.

    Returns
    -------
    bytes
        The whole file, header and data.
    """
    buf = io.BytesIO()
    mrc = mrcfile.mrcinterpreter.MrcInterpreter()
    mrc._create_default_attributes()
    mrc._iostream = buf
    mrc.set_data(data)
    mrc.voxel_size = apix
    mrc.flush()
    return buf.getvalue()


class _FakeResponse:
    """A streamed HTTP response serving ``content`` in small chunks."""

    def __init__(self, content, fail_after=None):
        self.content, self.fail_after = content, fail_after

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size=None):
        for i, start in enumerate(range(0, len(self.content), 100)):
            if self.fail_after is not None and i == self.fail_after:
                raise requests.exceptions.ChunkedEncodingError("connection dropped")
            yield self.content[start : start + 100]


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    """Put this test's temporary files in a folder of its own."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.fixture
def stack():
    """A small image stack with a known pixel size."""
    rng = np.random.default_rng(0)
    return rng.random((3, 8, 10)).astype(np.float32), 2.5


def _serve(monkeypatch, content, fail_after=None):
    monkeypatch.setattr(
        path_utils,
        "_get",
        lambda url, **kwargs: _FakeResponse(content, fail_after=fail_after),
    )


class TestDownloadToTemporaryFile:
    def test_the_download_can_be_opened_again_by_name(
        self, temp_dir, stack, monkeypatch
    ):
        data, apix = stack
        _serve(monkeypatch, _mrc_bytes(data, apix))
        fileobj = path_utils.download_file_from_url(URL)
        assert Path(fileobj.name).parent == temp_dir
        assert fileobj.name.endswith(".classes.mrc")
        with mrcfile.open(fileobj.name) as mrc:
            np.testing.assert_array_equal(mrc.data, data)
            assert float(mrc.voxel_size.x) == pytest.approx(apix)
        # the returned object reads the same bytes
        assert fileobj.read() == Path(fileobj.name).read_bytes()

    def test_the_web_app_loader_reads_it(self, temp_dir, stack, monkeypatch):
        from helicon.webApps.lib import image_loader

        data, apix = stack
        _serve(monkeypatch, _mrc_bytes(data, apix))
        fileobj = path_utils.download_file_from_url(URL)
        got, got_apix = image_loader.get_images_from_file(fileobj.name)
        np.testing.assert_array_equal(got, data)
        assert got_apix == pytest.approx(apix)

    def test_it_is_removed_once_dropped(self, temp_dir, stack, monkeypatch):
        _serve(monkeypatch, _mrc_bytes(*stack))
        fileobj = path_utils.download_file_from_url(URL)
        name = Path(fileobj.name)
        with mrcfile.open(name) as mrc:
            mrc.data.copy()
        assert name.exists()
        del fileobj
        gc.collect()
        assert not name.exists()

    def test_it_is_removed_at_the_end_of_a_with_block(
        self, temp_dir, stack, monkeypatch
    ):
        _serve(monkeypatch, _mrc_bytes(*stack))
        with path_utils.download_file_from_url(URL) as fileobj:
            name = Path(fileobj.name)
            assert name.exists()
        assert not name.exists()

    def test_a_failed_download_leaves_nothing_behind(
        self, temp_dir, stack, monkeypatch
    ):
        _serve(monkeypatch, _mrc_bytes(*stack), fail_after=1)
        with pytest.raises(IOError, match="failed to download"):
            path_utils.download_file_from_url(URL)
        assert list(temp_dir.iterdir()) == []
