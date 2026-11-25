"""The projection of a helical Class3D/Refine3D map along a whole pitch."""

import math

import numpy as np
import pytest

from helicon.lib import pitch_projection as pp
from helicon.lib import transforms


def blob_helix(shape, apix, twist, rise, radius=8.0, sigma=2.0, phase=0.0):
    """A helix of gaussian blobs (one each rise) filling a box, with the axis along z.

    ``phase`` (°) turns the whole helix around the axis: a second strand of a C2
    helix is the first turned by 180°.
    """
    nz, ny, nx = shape
    z, y, x = np.mgrid[:nz, :ny, :nx].astype(np.float32)
    z = (z - nz // 2) * apix
    y = (y - ny // 2) * apix
    x = (x - nx // 2) * apix
    d = np.zeros(shape, np.float32)
    half = nz * apix / 2 + 3 * sigma
    for k in range(
        int(math.floor(-half / rise)),
        int(math.ceil(half / rise)) + 1,
    ):
        a = np.deg2rad(twist * k + phase)
        d += np.exp(
            -(
                (x - radius * np.cos(a)) ** 2
                + (y - radius * np.sin(a)) ** 2
                + (z - k * rise) ** 2
            )
            / (2 * sigma**2)
        )
    return d


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


class TestPitch:
    def test_pitch_of_twist_and_rise(self):
        assert pp.helical_pitch(30, 10) == pytest.approx(120)
        assert pp.helical_pitch(-1.2, 4.75) == pytest.approx(1425)

    def test_near_180_counts_from_180(self):
        assert pp.helical_pitch(179.4, 2.4) == pytest.approx(1440)
        assert pp.helical_pitch(-179.4, 2.4) == pytest.approx(1440)

    def test_no_twist_has_no_pitch(self):
        assert pp.helical_pitch(0, 4.75) == math.inf
        assert pp.helical_pitch(180, 4.75) == math.inf
        assert pp.length_pixels(math.inf, 1.0) == 0

    def test_length_is_even_and_covers_the_pitch(self):
        assert pp.length_pixels(120, 3.0) == 40
        assert pp.length_pixels(121, 3.0) == 42
        assert pp.length_pixels(120, 3.0, n_pitch=2) == 80


class TestPointGroup:
    def test_cyclic(self):
        assert pp.parse_point_group("C1") == (1, "")
        assert pp.parse_point_group("c3") == (3, "")
        assert pp.parse_point_group(None) == (1, "")

    def test_dihedral_keeps_the_cyclic_part_and_says_so(self):
        n, note = pp.parse_point_group("D2")
        assert n == 2
        assert "D2" in note

    def test_other_groups_fall_back_to_c1(self):
        n, note = pp.parse_point_group("O")
        assert n == 1 and note


def _model_star(path, rows):
    lines = [
        "data_model_general",
        "",
        "_rlnIsHelix 1",
        "",
        "data_model_classes",
        "",
        "loop_",
        "_rlnReferenceImage #1",
        "_rlnClassDistribution #2",
        "_rlnHelicalRise #3",
        "_rlnHelicalTwist #4",
    ]
    for i, (rise, twist) in enumerate(rows, 1):
        lines.append(f"run_it025_class{i:03d}.mrc 0.5 {rise} {twist}")
    path.write_text("\n".join(lines) + "\n\n")


def _job_star(path, **options):
    lines = [
        "data_job",
        "",
        "_rlnJobTypeLabel relion.class3d",
        "",
        "data_joboptions_values",
        "",
        "loop_",
        "_rlnJobOptionVariable #1",
        "_rlnJobOptionValue #2",
    ]
    for k, v in options.items():
        lines.append(f"{k} {v}")
    path.write_text("\n".join(lines) + "\n")


class TestRelionParameters:
    def test_twist_and_rise_of_the_class_and_the_options_of_the_job(self, tmp_path):
        job = tmp_path / "Class3D" / "job012"
        job.mkdir(parents=True)
        _model_star(job / "run_it025_model.star", [(4.75, -1.2), (4.8, -1.35)])
        _job_star(job / "job.star", sym_name="C3", helical_z_percentage=25)
        p = pp.relion_helical_parameters(job / "run_it025_class002.mrc")
        assert p["twist"] == pytest.approx(-1.35)
        assert p["rise"] == pytest.approx(4.8)
        assert p["csym"] == 3
        assert p["z_fraction"] == pytest.approx(0.25)
        assert p["class_number"] == 2
        assert "class 2" in p["source"]
        assert p["note"] == ""

    def test_half_map_of_a_refinement_reads_run_model(self, tmp_path):
        job = tmp_path / "Refine3D" / "job020"
        job.mkdir(parents=True)
        _model_star(job / "run_model.star", [(2.4, 179.4)])
        model, cls = pp.find_model_star(job / "run_half1_class001_unfil.mrc")
        assert model == job / "run_model.star" and cls == 1
        p = pp.relion_helical_parameters(job / "run_class001.mrc")
        assert p["twist"] == pytest.approx(179.4)
        # nothing says otherwise: C1 and RELION's 30 %
        assert p["csym"] == 1
        assert p["z_fraction"] == pytest.approx(pp.DEFAULT_Z_FRACTION)

    def test_initial_values_of_the_job_when_the_model_has_none(self, tmp_path):
        job = tmp_path / "Class3D" / "job003"
        job.mkdir(parents=True)
        (job / "run_it010_model.star").write_text(
            "data_model_general\n\n_rlnIsHelix 1\n"
        )
        _job_star(
            job / "job.star", helical_twist_initial=-0.8, helical_rise_initial=4.7
        )
        p = pp.relion_helical_parameters(job / "run_it010_class001.mrc")
        assert (p["twist"], p["rise"]) == (pytest.approx(-0.8), pytest.approx(4.7))
        assert "initial" in p["source"]

    def test_command_in_note_txt_when_there_is_no_job_star(self, tmp_path):
        job = tmp_path / "Refine3D" / "job004"
        job.mkdir(parents=True)
        (job / "note.txt").write_text(
            " ++++ with the following command(s):\n"
            "`which relion_refine` --o Refine3D/job004/run --sym C2 --helix "
            "--helical_twist_initial 22.0 --helical_rise_initial 3.1 "
            "--helical_z_percentage 0.4\n"
        )
        p = pp.relion_helical_parameters(job / "run_class001.mrc")
        assert (p["twist"], p["rise"]) == (pytest.approx(22.0), pytest.approx(3.1))
        assert p["csym"] == 2
        assert p["z_fraction"] == pytest.approx(0.4)

    def test_nothing_found(self, tmp_path):
        p = pp.relion_helical_parameters(tmp_path / "run_class001.mrc")
        assert p["twist"] is None and p["rise"] is None
        assert p["source"] == ""


class TestSymmetryOffset:
    """apply_helical_symmetry with z_offset makes the helix a piece at a time."""

    def _map(self):
        rng = np.random.default_rng(0)
        d = np.zeros((40, 24, 24), np.float32)
        d[8:32, 6:18, 6:18] = rng.random((24, 12, 12))
        return d

    @pytest.mark.parametrize("kernel", ["np", "public"])
    def test_pieces_are_the_slices_of_the_long_helix(self, kernel):
        d = self._map()
        args = dict(
            apix=1.3, twist_degree=-17.0, rise_angstrom=4.1, csym=2, fraction=0.5
        )

        def sym(n, offset):
            if kernel == "np":
                return transforms._apply_helical_symmetry_np(
                    d, new_size=(n, 20, 20), new_apix=1.7, z_offset=offset, **args
                )
            return transforms.apply_helical_symmetry(
                d, new_size=(n, 20, 20), new_apix=1.7, z_offset=offset, **args
            )

        full = sym(60, 0.0)
        pieces = []
        for start in range(0, 60, 16):
            n = min(16, 60 - start)
            pieces.append(sym(n, (start + n // 2 - 30) * 1.7))
        np.testing.assert_allclose(np.concatenate(pieces), full, atol=1e-6)

    def test_no_offset_is_what_it_was(self):
        d = self._map()
        args = dict(apix=1.3, twist_degree=-17.0, rise_angstrom=4.1, new_apix=1.7)
        np.testing.assert_array_equal(
            transforms.apply_helical_symmetry(d, new_size=(30, 20, 20), **args),
            transforms.apply_helical_symmetry(
                d, new_size=(30, 20, 20), z_offset=0.0, **args
            ),
        )


class TestPitchProjection:
    apix, twist, rise = 2.0, 30.0, 10.0  # a pitch of 120 Å

    def _map(self):
        return blob_helix((48, 40, 40), self.apix, self.twist, self.rise)

    def test_whole_pitch_by_default(self):
        img = pp.pitch_projection(self._map(), self.apix, self.twist, self.rise)
        # 120 Å at 2 Å, across the whole width of the map, axis horizontal
        assert img.shape == (40, 60)
        assert img.dtype == np.float32

    def test_matches_the_projection_of_the_true_long_helix(self):
        new_apix = 3.0
        img = pp.pitch_projection(
            self._map(), self.apix, self.twist, self.rise, new_apix=new_apix
        )
        length = img.shape[1]
        truth = blob_helix(
            (length, img.shape[0], img.shape[0]), new_apix, self.twist, self.rise
        ).sum(axis=2)
        assert ncc(img, truth.T) > 0.98

    def test_repeats_after_a_pitch(self):
        img = pp.pitch_projection(
            self._map(), self.apix, self.twist, self.rise, new_apix=3.0, length=80
        )
        # 120 Å is 40 pixels of 3 Å
        np.testing.assert_allclose(img[:, :40], img[:, 40:], atol=1e-3 * img.max())

    def test_pieces_do_not_change_it(self):
        d = self._map()
        whole = pp.pitch_projection(d, self.apix, self.twist, self.rise, length=90)
        small = pp.pitch_projection(
            d, self.apix, self.twist, self.rise, length=90, chunk_voxels=1
        )
        np.testing.assert_allclose(small, whole, atol=1e-5)

    def test_progress_reaches_the_length(self):
        seen = []
        pp.pitch_projection(
            self._map(),
            self.apix,
            self.twist,
            self.rise,
            chunk_voxels=1,
            progress=lambda done, total: seen.append((done, total)),
        )
        assert len(seen) > 1
        assert seen[-1] == (60, 60)

    def test_width_cuts_or_pads_about_the_centre(self):
        d = self._map()
        full = pp.pitch_projection(d, self.apix, self.twist, self.rise)
        narrow = pp.pitch_projection(d, self.apix, self.twist, self.rise, width=20)
        wide = pp.pitch_projection(d, self.apix, self.twist, self.rise, width=50)
        assert narrow.shape == (20, 60) and wide.shape == (50, 60)
        np.testing.assert_allclose(narrow, full[10:30])
        np.testing.assert_allclose(wide[5:45], full)
        assert not wide[:5].any() and not wide[45:].any()

    def test_vertical_axis(self):
        d = self._map()
        h = pp.pitch_projection(d, self.apix, self.twist, self.rise)
        v = pp.pitch_projection(d, self.apix, self.twist, self.rise, vertical=True)
        np.testing.assert_array_equal(v, h.T)

    def test_axial_rotation_moves_along_the_helix(self):
        d = self._map()
        img = pp.pitch_projection(d, self.apix, self.twist, self.rise, length=60)
        # turned by one twist is the helix one rise (5 pixels) further along
        turned = pp.pitch_projection(
            d, self.apix, self.twist, self.rise, length=60, axial_rotation=self.twist
        )
        assert ncc(turned, img) < 0.9
        assert max(
            ncc(np.roll(turned, s, axis=1), img) for s in (-5, 5)
        ) == pytest.approx(1, abs=0.03)

    def test_csym_projection(self):
        d = blob_helix((48, 40, 40), self.apix, self.twist, self.rise)
        # a second strand: C2
        d += blob_helix((48, 40, 40), self.apix, self.twist, self.rise, phase=180)
        img = pp.pitch_projection(d, self.apix, self.twist, self.rise, csym=2)
        truth = (
            blob_helix((60, 40, 40), self.apix, self.twist, self.rise)
            + blob_helix((60, 40, 40), self.apix, self.twist, self.rise, phase=180)
        ).sum(axis=2)
        assert ncc(img, truth.T) > 0.98

    def test_no_twist_needs_a_length(self):
        with pytest.raises(ValueError, match="no pitch"):
            pp.pitch_projection(self._map(), self.apix, 0.0, self.rise)
        img = pp.pitch_projection(self._map(), self.apix, 0.0, self.rise, length=30)
        assert img.shape == (40, 30)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(rise=0.0), "rise"),
            (dict(length=pp.MAX_LENGTH + 2), "too long"),
            (dict(width=1), "at least 2"),
            (dict(new_apix=-1.0), "target pixel size"),
        ],
    )
    def test_bad_parameters(self, kwargs, match):
        args = dict(twist=self.twist, rise=self.rise)
        args.update(kwargs)
        with pytest.raises(ValueError, match=match):
            pp.pitch_projection(self._map(), self.apix, **args)

    def test_save(self, tmp_path):
        import mrcfile

        img = np.arange(12, dtype=np.float32).reshape(3, 4)
        path = pp.save_projection(img, tmp_path / "sub" / "p.mrc", 2.5)
        with mrcfile.open(path) as m:
            np.testing.assert_array_equal(m.data, img)
            assert float(m.voxel_size.x) == pytest.approx(2.5)

    def test_default_output_beside_the_map(self, tmp_path):
        out = pp.default_output_path(tmp_path / "run_class001.mrc")
        assert out == tmp_path / "run_class001_pitch_projection.mrc"


# ---- the file browser and the panel -----------------------------------------

qt = pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    import sys

    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(sys.argv)


def _helical_job(root, kind="Class3D", helical=True, twist=30.0, rise=10.0):
    import mrcfile

    job = root / kind / "job001"
    job.mkdir(parents=True)
    _model_star(job / "run_it025_model.star", [(rise, twist)])
    if not helical:
        text = (job / "run_it025_model.star").read_text()
        (job / "run_it025_model.star").write_text(
            text.replace("_rlnIsHelix 1", "_rlnIsHelix 0")
        )
    _job_star(job / "job.star", sym_name="C1", helical_z_percentage=30)
    path = job / "run_it025_class001.mrc"
    with mrcfile.new(str(path), overwrite=True) as m:
        m.set_data(blob_helix((48, 40, 40), 2.0, twist, rise))
        m.voxel_size = 2.0
    return path


class TestBrowserButton:
    def test_offered_for_maps_of_helical_3d_jobs_only(self, tmp_path, qapp):
        from helicon.lib.gui.file_browser import FolderBrowserWidget

        class3d = _helical_job(tmp_path / "a")
        refine3d = _helical_job(tmp_path / "b", kind="Refine3D")
        plain = _helical_job(tmp_path / "c", helical=False)
        other = _helical_job(tmp_path / "d", kind="Class2D")
        widget = FolderBrowserWidget(start_dir=str(tmp_path))
        for path in (class3d, refine3d):
            assert "pitchProjection" in widget._display_modes_for(str(path))
        for path in (plain, other):
            assert "pitchProjection" not in widget._display_modes_for(str(path))
        # the model of the job is not a map
        model = class3d.parent / "run_it025_model.star"
        assert "pitchProjection" not in widget._display_modes_for(str(model))
        widget.close()

    def test_button_asks_for_the_panel(self, tmp_path, qapp):
        from PySide6.QtCore import QItemSelectionModel

        from helicon.lib.gui.file_browser import FolderBrowserWidget

        path = _helical_job(tmp_path)
        widget = FolderBrowserWidget(start_dir=str(path.parent))
        for r in range(widget._model.rowCount()):
            index = widget._model.index(r, 0)
            if widget._model.file_path(index) == str(path):
                widget._tree.selectionModel().select(
                    index, QItemSelectionModel.Select | QItemSelectionModel.Clear
                )
        widget.wait_for_selection()
        assert not widget._btn_pitchprojection.isHidden()
        assert widget._btn_pitchprojection.text() == "Pitch Projection"
        asked = []
        widget.display_requested.connect(lambda *a: asked.append(a))
        widget._btn_pitchprojection.click()
        assert asked == [(str(path), "pitchProjection", False)]
        widget.close()


class TestPanel:
    @pytest.fixture(autouse=True)
    def _close_dialogs(self, qapp):
        # closed and deleted here, on the main thread, even when a test fails: a
        # dialog left to the garbage collector may go while a worker runs Python
        self._made = []
        yield
        for dialog in self._made:
            if dialog._worker is not None:
                dialog._worker.wait(60_000)
            dialog.close()
            dialog.deleteLater()
        qapp.processEvents()

    def _dialog(self, path, **kwargs):
        from helicon.lib.gui.pitch_projection_panel import PitchProjectionDialog

        dialog = PitchProjectionDialog(str(path), **kwargs)
        self._made.append(dialog)
        return dialog

    def test_filled_from_the_job(self, tmp_path, qapp):
        path = _helical_job(tmp_path, twist=-12.0, rise=4.75)
        dialog = self._dialog(path)
        p = dialog.parameters()
        assert p["twist"] == pytest.approx(-12.0)
        assert p["rise"] == pytest.approx(4.75)
        assert p["csym"] == 1
        assert p["z_fraction"] == pytest.approx(0.3)
        assert p["new_apix"] == pytest.approx(2.0)
        # 142.5 Å at 2 Å, rounded up to even; the map is 40 pixels wide
        assert (p["length"], p["width"]) == (72, 40)
        assert p["axial_rotation"] == 0 and p["vertical"] is False
        assert dialog.output.text().endswith("run_it025_class001_pitch_projection.mrc")
        assert "142.5" in dialog.info.text()

    def test_box_follows_the_pixel_size_and_pitches(self, tmp_path, qapp):
        dialog = self._dialog(_helical_job(tmp_path))
        dialog.apix_out.setValue(4.0)
        assert (dialog.length.value(), dialog.width.value()) == (30, 20)
        dialog.n_pitch.setValue(2.0)
        assert dialog.length.value() == 60
        dialog.twist.setValue(60.0)  # a pitch of 60 Å, two of them
        assert dialog.length.value() == 30

    def test_entered_sizes_are_kept(self, tmp_path, qapp):
        dialog = self._dialog(_helical_job(tmp_path))
        dialog.width.setValue(64)
        dialog.apix_out.setValue(4.0)
        assert dialog.width.value() == 64
        dialog.length.setValue(90)
        assert dialog.length.value() == 90
        # 90 pixels of 4 Å are three pitches of 120 Å
        assert dialog.n_pitch.value() == pytest.approx(3.0)

    def test_compute_saves_and_shows_the_projection(self, tmp_path, qapp):
        import mrcfile

        path = _helical_job(tmp_path)
        shown = []
        dialog = self._dialog(path, open_result=shown.append)
        dialog.apix_out.setValue(3.0)
        dialog.axis.setCurrentText("Vertical")
        dialog.output.setText(str(tmp_path / "out.mrc"))
        dialog.compute()
        assert dialog._worker.wait(60_000)
        qapp.processEvents()
        assert shown == [str(tmp_path / "out.mrc")]
        assert "Saved" in dialog.status.text()
        with mrcfile.open(tmp_path / "out.mrc") as m:
            # 120 Å at 3 Å along, the 80 Å of the map across; vertical
            assert m.data.shape == (40, 28)
            assert float(m.voxel_size.x) == pytest.approx(3.0)

    def test_failure_is_reported(self, tmp_path, qapp):
        path = _helical_job(tmp_path)
        dialog = self._dialog(path)
        dialog.output.setText(str(tmp_path / "out.mrc"))
        dialog.twist.setValue(0.0)
        dialog.length.setValue(4)
        dialog.width.setValue(4)
        dialog._map_path = str(tmp_path / "missing.mrc")
        dialog.compute()
        assert dialog._worker.wait(60_000)
        qapp.processEvents()
        assert dialog.status.text().startswith("Failed")
        assert dialog.compute_btn.isEnabled()
