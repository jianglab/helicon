import numpy as np
import pytest
from unittest.mock import patch
from pathlib import Path
import pandas as pd
from helicon.lib import io
from helicon.lib.exceptions import HeliconValueError
from helicon.lib.euler import (
    euler_relion2eman,
    euler_eman2relion,
    relion_euler2quaternion,
    eman_euler2quaternion,
    quaternion2euler,
)
from helicon.lib.epu import (
    guess_data_collection_software,
    extract_data_collection_time,
    extract_beamshift,
)
from helicon.lib.util import set_angle_range


class TestIo(object):
    def test_euler_conversions(self):
        # Test RELION to EMAN and back
        rot, tilt, psi = 10, 20, 30
        az, alt, phi = euler_relion2eman(rot, tilt, psi)
        assert abs(az - 100) < 1e-7
        assert abs(alt - 20) < 1e-7
        assert abs(phi - (-60)) < 1e-7
        rot_new, tilt_new, psi_new = euler_eman2relion(az, alt, phi)
        assert abs(rot_new - rot) < 1e-7
        assert abs(tilt_new - tilt) < 1e-7
        assert abs(psi_new - psi) < 1e-7

    def test_quaternion_conversions(self):
        # Test RELION Euler to quaternion and back
        rot, tilt, psi = 10, 20, 30
        q = relion_euler2quaternion(rot, tilt, psi)
        assert q.shape == (1, 4)
        rot_new, tilt_new, psi_new = quaternion2euler(q, euler_convention="relion")
        assert abs(rot_new[0] - rot) < 1e-7
        assert abs(tilt_new[0] - tilt) < 1e-7
        assert abs(psi_new[0] - psi) < 1e-7

        # Test EMAN Euler to quaternion and back
        az, alt, phi = 100, 20, -60
        q_eman = eman_euler2quaternion(az, alt, phi)
        az_new, alt_new, phi_new = quaternion2euler(q_eman, euler_convention="eman")
        # Need to handle angle wrapping
        assert (
            abs(
                set_angle_range(az_new, [-180, 180])[0]
                - set_angle_range(az, [-180, 180])
            )
            < 1e-7
        )
        assert abs(alt_new[0] - alt) < 1e-7
        assert (
            abs(
                set_angle_range(phi_new, [-180, 180])[0]
                - set_angle_range(phi, [-180, 180])
            )
            < 1e-7
        )

    def test_filename_parsing(self):
        epu_old_filename = "FoilHole_1464933_Data_427288_427290_20250502_213110_Fractions_patch_aligned_doseweighted.mrc"
        epu_filename = "FoilHole_30593197_Data_30537205_30537207_20230430_084907_fractions_patch_aligned_doseweighted.mrc"
        serialem_pncc_filename = (
            "Grid_Screening_20240328_192116_001_X+1Y-1-1_fractions.tiff"
        )
        serialem_cuhksz_filename = "Grid_Screening_20240328_192116_00001_fractions.tiff"

        assert guess_data_collection_software(epu_old_filename) == "EPU_old"
        assert guess_data_collection_software(epu_filename) == "EPU_old"
        assert guess_data_collection_software(serialem_pncc_filename) == "serialEM_pncc"
        assert (
            guess_data_collection_software(serialem_cuhksz_filename)
            == "serialEM_cuhksz"
        )

        assert (
            extract_data_collection_time(epu_old_filename, software="EPU_old")
            == 1746221470.0
        )
        # Note: extract_beamshift with serialEM_pncc needs a serial number prefix
        # (e.g. "Grid_Screening_20240328_192116_001_X+1Y-1-1_fractions.tiff")
        # The test filename "Grid_Screening_20240328_192116_X+1Y-1-1_fractions.tiff"
        # does not match the current pattern.
        assert (
            extract_beamshift(serialem_cuhksz_filename, software="serialEM_cuhksz")
            == "00001"
        )

    def setup_method(self, method):
        import tempfile

        self._tmpdir = tempfile.mkdtemp(prefix="helicon_test_io_")
        # Create a dummy star file for testing
        self.star_file = str(Path(self._tmpdir) / "test.star")
        self.df = pd.DataFrame(
            {
                "rlnDefocusU": [10000, 11000],
                "rlnDefocusV": [10000, 11000],
                "rlnDefocusAngle": [0, 0],
                "rlnSphericalAberration": [2.7, 2.7],
                "rlnAmplitudeContrast": [0.1, 0.1],
                "rlnImageName": ["001@test.mrcs", "002@test.mrcs"],
                "rlnMicrographOriginalPixelSize": [1.0, 1.0],
                "rlnImageSize": [64, 64],
                "rlnImagePixelSize": [1.0, 1.0],
            }
        )
        import starfile

        starfile.write({"particles": self.df}, self.star_file, overwrite=True)

        # Create a dummy cs file for testing
        self.cs_file = str(Path(self._tmpdir) / "test.cs")
        import numpy as np

        self.cs_array = np.array(
            [
                (300.0, 10000, 10000, 0.0, 2.7, 0.1, b"/path/to/test.mrc", 0),
                (300.0, 11000, 11000, 0.0, 2.7, 0.1, b"/path/to/test.mrc", 1),
            ],
            dtype=[
                ("ctf/accel_kv", "<f8"),
                ("ctf/df1_A", "<i8"),
                ("ctf/df2_A", "<i8"),
                ("ctf/df_angle_rad", "<f8"),
                ("ctf/cs_mm", "<f8"),
                ("ctf/amp_contrast", "<f8"),
                ("blob/path", "S128"),
                ("blob/idx", "<i8"),
            ],
        )
        np.save(self.cs_file, self.cs_array)

    def teardown_method(self, method):
        import shutil

        if Path(self.star_file).exists():
            Path(self.star_file).unlink()
        if Path(self.cs_file).exists():
            Path(self.cs_file).unlink()
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    @patch.object(Path, "is_symlink", return_value=False)
    @patch.object(Path, "is_file", return_value=True)
    @patch.object(Path, "exists", return_value=True)
    def test_star2dataframe(self, mock_exists, mock_isfile, mock_islink):
        df = io.star2dataframe(self.star_file)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_dataframe2star(self, tmp_path):
        output_star_file = str(tmp_path / "output.star")
        # Mock the path normalization to avoid issues with file not found
        with patch("helicon.lib.io.dataframe_normalize_filename") as mock_normalize:
            mock_normalize.side_effect = lambda df, *args, **kwargs: df
            io.dataframe2star(self.df, output_star_file)

        import starfile

        df_read = starfile.read(output_star_file, always_dict=True)
        if "data_particles" in df_read:
            particles_df = df_read["data_particles"]
        else:
            particles_df = df_read["particles"]
        assert len(particles_df) == 2
        assert "rlnImageName" in particles_df.columns
        Path(output_star_file).unlink()

    @patch.object(Path, "is_symlink", return_value=False)
    @patch.object(Path, "is_file", return_value=True)
    @patch.object(Path, "exists", return_value=True)
    def test_cs2dataframe(self, mock_exists, mock_isfile, mock_islink):
        with patch("numpy.load") as mock_load:
            mock_load.return_value = self.cs_array
            df = io.cs2dataframe(
                self.cs_file, warn_missing_ctf=0, ignore_bad_particle_path=1
            )
            assert isinstance(df, pd.DataFrame)
            assert len(df) == 2
            assert "ctf/accel_kv" in df.columns

    def test_dataframe2cs(self, tmp_path):
        output_cs_file = str(tmp_path / "output.cs")
        df = pd.DataFrame(self.cs_array)
        io.dataframe2cs(df, output_cs_file)

        import numpy as np

        cs_read = np.load(output_cs_file, allow_pickle=True)
        assert len(cs_read) == 2
        assert "ctf/accel_kv" in cs_read.dtype.names
        Path(output_cs_file).unlink()

    def test_dataframe_convert(self):
        # Test CryoSPARC to RELION conversion
        cs_df = pd.DataFrame(
            {
                "ctf/accel_kv": [300.0],
                "blob/path": ["/path/to/test.mrcs"],
                "blob/idx": [0],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        relion_df = io.dataframe_convert(cs_df, target="relion")
        assert relion_df.attrs["convention"] == "relion"
        assert "rlnVoltage" in relion_df.columns
        assert "rlnImageName" in relion_df.columns
        assert relion_df["rlnImageName"][0] == "000001@/path/to/test.mrcs"

        # RELION to CryoSPARC conversion is not implemented: a clear error
        with pytest.raises(NotImplementedError):
            io.dataframe_convert(relion_df, target="cryosparc")

    def test_mrc2mrcs_preserves_extension(self, tmp_path):
        mrc_file = tmp_path / "particles.mrc"
        mrc_file.write_text("")
        df = pd.DataFrame(
            {
                "rlnImageName": [
                    f"000001@{mrc_file}",
                    f"000002@{mrc_file}",
                ]
            }
        )
        result = io.mrc2mrcs(df.copy())
        assert result["rlnImageName"][0].endswith(".mrcs")
        assert result["rlnImageName"][1].endswith(".mrcs")
        name = result["rlnImageName"][0].split("@")[1]
        assert name.endswith(".mrcs"), f"Expected .mrcs suffix, got: {name}"

    def test_dataframe_convert_coordinates(self):
        """Test coordinate conversion: both CS and RELION use top-left origin."""
        cs_df = pd.DataFrame(
            {
                "location/center_x_frac": [0.25, 0.5, 0.75],
                "location/center_y_frac": [0.25, 0.5, 0.75],
                "location/micrograph_shape": [[4096, 4096], [4096, 4096], [4096, 4096]],
                "blob/path": ["/a.mrc"] * 3,
                "blob/idx": [0, 1, 2],
                "blob/psize_A": [1.0, 1.0, 1.0],
                "alignments2D/shift": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"

        r = io.dataframe_cryosparc_to_relion(cs_df)
        # No Y inversion: center_y_frac * height
        assert r["rlnCoordinateY"].iloc[0] == 1024.0
        assert r["rlnCoordinateY"].iloc[1] == 2048.0
        assert r["rlnCoordinateY"].iloc[2] == 3072.0
        # X is also center_x_frac * width
        assert r["rlnCoordinateX"].iloc[0] == 1024.0
        assert r["rlnCoordinateX"].iloc[2] == 3072.0
        # Angstrom origins: pixel shift * blob/psize_A, (negated for 2D)
        assert r["rlnOriginXAngst"].iloc[0] == -1.0
        assert r["rlnOriginYAngst"].iloc[0] == -2.0
        assert "rlnOriginX" not in r.columns
        assert "rlnOriginY" not in r.columns

    def test_dataframe_convert_coordinates_via_dataframe_convert(self):
        """Test coordinate conversion flows through dataframe_convert."""
        cs_df = pd.DataFrame(
            {
                "location/center_x_frac": [0.25],
                "location/center_y_frac": [0.75],
                "location/micrograph_shape": [[4096, 4096]],
                "blob/path": ["/a.mrc"],
                "blob/idx": [0],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_convert(cs_df, target="relion")
        assert r["rlnCoordinateY"].iloc[0] == 3072.0  # 0.75 * 4096

    def test_dataframe_convert_angstrom_origins(self):
        """Test rlnOriginXAngst/YAngst are computed from pixel shifts * apix."""
        cs_df = pd.DataFrame(
            {
                "alignments2D/shift": [[2.0, 3.0]],
                "alignments3D/shift": [[4.0, 5.0]],
                "blob/psize_A": [0.5],
                "blob/path": ["/a.mrc"],
                "blob/idx": [0],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_cryosparc_to_relion(cs_df)
        # 3D shift overwrites 2D shift → Angstrom = 4.0 * 0.5 = 2.0
        assert r["rlnOriginXAngst"].iloc[0] == 2.0
        assert r["rlnOriginYAngst"].iloc[0] == 2.5
        assert "rlnOriginX" not in r.columns

    def test_dataframe_convert_coordinates_via_images2dataframe(self):
        """Test coordinate conversion flows through images2dataframe."""
        cs_df = pd.DataFrame(
            {
                "location/center_x_frac": [0.25],
                "location/center_y_frac": [0.75],
                "location/micrograph_shape": [[4096, 4096]],
                "blob/path": ["/a.mrc"],
                "blob/idx": [0],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        with patch("helicon.lib.io.image2dataframe", return_value=cs_df):
            r = io.images2dataframe("input.cs", target_convention="relion")
        assert r["rlnCoordinateY"].iloc[0] == 3072.0

    def test_dataframe_convert_beamtilt(self):
        """Test ctf/tilt_A (Å) → rlnBeamTiltX/Y (mrad) via pyem formula."""
        cs_df = pd.DataFrame(
            {
                "ctf/tilt_A": [np.array([1000.0, 500.0]), np.array([-1000.0, 500.0])],
                "ctf/cs_mm": [2.7, 2.7],
                "blob/path": ["/a.mrc", "/a.mrc"],
                "blob/idx": [0, 1],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_cryosparc_to_relion(cs_df)
        expected_x0 = np.arcsin(1000.0 / 2.7e7) * 1e3
        expected_y0 = np.arcsin(500.0 / 2.7e7) * 1e3
        expected_x1 = np.arcsin(-1000.0 / 2.7e7) * 1e3
        expected_y1 = np.arcsin(500.0 / 2.7e7) * 1e3
        assert abs(r["rlnBeamTiltX"].iloc[0] - expected_x0) < 1e-8
        assert abs(r["rlnBeamTiltY"].iloc[0] - expected_y0) < 1e-8
        assert abs(r["rlnBeamTiltX"].iloc[1] - expected_x1) < 1e-8
        assert abs(r["rlnBeamTiltY"].iloc[1] - expected_y1) < 1e-8
        assert "rlnBeamTiltX" in r.columns
        assert "rlnBeamTiltY" in r.columns

    def test_dataframe_convert_anisomag(self):
        """ctf/anisomag is the deviation from the identity; rlnMagMat the matrix."""
        cs_df = pd.DataFrame(
            {
                "ctf/anisomag": [
                    np.array([0.0, 0.0, 0.0, 0.0]),
                    np.array([0.05, 0.02, -0.01, -0.02]),
                ],
                "blob/path": ["/a.mrc", "/a.mrc"],
                "blob/idx": [0, 1],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_cryosparc_to_relion(cs_df)
        mags = "rlnMagMat00 rlnMagMat01 rlnMagMat10 rlnMagMat11".split()
        np.testing.assert_allclose(r[mags].iloc[0], [1.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(r[mags].iloc[1], [1.05, 0.02, -0.01, 0.98])

    def test_unrefined_anisomag_and_tilt_are_left_out(self):
        """cryoSPARC's zeros before a CTF refinement: RELION's defaults, no columns.

        Copied as they were, the zeros made an all-zero magnification matrix in the
        optics group, which maps every frequency to the origin.
        """
        cs_df = pd.DataFrame(
            {
                "ctf/anisomag": [np.zeros(4), np.zeros(4)],
                "ctf/tilt_A": [np.zeros(2), np.zeros(2)],
                "ctf/cs_mm": [2.7, 2.7],
                "blob/path": ["/a.mrc", "/a.mrc"],
                "blob/idx": [0, 1],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_cryosparc_to_relion(cs_df)
        assert not [c for c in r if c.startswith(("rlnMagMat", "rlnBeamTilt"))]

    def test_unrefined_anisomag_reaches_no_optics_group(self, tmp_path):
        """The star file written from an unrefined .cs table has no MagMat."""
        cs_df = pd.DataFrame(
            {
                "ctf/anisomag": [np.zeros(4), np.zeros(4)],
                "ctf/tilt_A": [np.zeros(2), np.zeros(2)],
                "ctf/accel_kv": [300.0, 300.0],
                "ctf/cs_mm": [2.7, 2.7],
                "ctf/amp_contrast": [0.1, 0.1],
                "blob/psize_A": [1.0, 1.0],
                "blob/path": ["/a.mrcs", "/a.mrcs"],
                "blob/idx": [0, 1],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        star = tmp_path / "out.star"
        io.dataframe2star(cs_df, str(star))
        text = star.read_text()
        assert "_rlnMagMat" not in text
        assert "_rlnBeamTilt" not in text
        assert "_rlnVoltage" in text

    def test_dataframe_convert_highorder_aberrations_preserve_other_cols(self):
        """Ensure tilt/anisomag conversion doesn't break other column conversions."""
        cs_df = pd.DataFrame(
            {
                "ctf/tilt_A": [np.array([500.0, 300.0])],
                "ctf/anisomag": [np.array([0.01, 0.0, 0.0, -0.01])],
                "ctf/df1_A": [10000.0],
                "ctf/df2_A": [9500.0],
                "ctf/df_angle_rad": [0.5],
                "ctf/cs_mm": [2.7],
                "blob/path": ["/a.mrc"],
                "blob/idx": [0],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_cryosparc_to_relion(cs_df)
        assert "rlnDefocusU" in r.columns
        assert "rlnBeamTiltX" in r.columns
        assert "rlnMagMat00" in r.columns

    def test_dataframe_convert_exposure_group_to_optics_group(self):
        """Test ctf/exp_group_id -> rlnOpticsGroup mapping."""
        cs_df = pd.DataFrame(
            {
                "ctf/exp_group_id": [1, 1, 2, 3],
                "ctf/accel_kv": [300.0, 300.0, 200.0, 300.0],
                "ctf/cs_mm": [2.7, 2.7, 2.7, 2.7],
                "blob/path": ["/a.mrc", "/a.mrc", "/b.mrc", "/c.mrc"],
                "blob/idx": [0, 1, 0, 0],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_cryosparc_to_relion(cs_df)
        assert "rlnOpticsGroup" in r.columns
        assert list(r["rlnOpticsGroup"]) == [1, 1, 2, 3]

    def test_dataframe_convert_exposure_group_location_fallback(self):
        """Test location/exp_group_id fallback when ctf/exp_group_id missing."""
        cs_df = pd.DataFrame(
            {
                "location/exp_group_id": [5, 5, 6],
                "blob/path": ["/a.mrc", "/a.mrc", "/b.mrc"],
                "blob/idx": [0, 1, 0],
            }
        )
        cs_df.attrs["convention"] = "cryosparc"
        r = io.dataframe_cryosparc_to_relion(cs_df)
        assert list(r["rlnOpticsGroup"]) == [5, 5, 6]

    def test_star_build_opticsgroup_uses_existing_opticsgroup(self):
        """star_build_opticsgroup preserves existing rlnOpticsGroup values."""
        data = pd.DataFrame(
            {
                "rlnOpticsGroup": [10, 10, 20],
                "rlnVoltage": [300.0, 300.0, 200.0],
                "rlnSphericalAberration": [2.7, 2.7, 2.7],
            }
        )
        data.attrs["convention"] = "relion"
        io.star_build_opticsgroup(data)
        optics = data.attrs["optics"]
        assert list(optics["rlnOpticsGroup"]) == [10, 20]
        assert list(optics["rlnVoltage"]) == [300.0, 200.0]

    def test_star_build_opticsgroup_fallback_when_no_existing_group(self):
        """star_build_opticsgroup creates sequential groups when no rlnOpticsGroup."""
        data = pd.DataFrame(
            {
                "rlnVoltage": [300.0, 300.0, 200.0],
                "rlnSphericalAberration": [2.7, 2.7, 2.7],
                "rlnAmplitudeContrast": [0.1, 0.1, 0.1],
            }
        )
        data.attrs["convention"] = "relion"
        io.star_build_opticsgroup(data)
        optics = data.attrs["optics"]
        assert list(optics["rlnOpticsGroup"]) == [1, 2]
        assert "rlnVoltage" not in data.columns

    def test_star_build_opticsgroup_with_only_opticsgroup_no_params(self):
        """star_build_opticsgroup returns early when only rlnOpticsGroup exists."""
        data = pd.DataFrame(
            {
                "rlnOpticsGroup": [1, 2, 3],
            }
        )
        data.attrs["convention"] = "relion"
        io.star_build_opticsgroup(data)
        assert (
            data.attrs.get("optics") is None
            or "rlnOpticsGroup" not in data.attrs["optics"].columns
        )

    def test_clean_cs_micrograph_path(self):
        """Test stripping cryoSPARC hash and _patch_aligned_doseweighted."""
        # CS path with hash + _patch_aligned_doseweighted
        assert (
            io.clean_cs_micrograph_path(
                "J298/motioncorrected/004163012191649015490_250123_SF0000_00004_1-4_patch_aligned_doseweighted.mrc"
            )
            == "250123_SF0000_00004_1-4.mrc"
        )
        # Absolute path
        assert (
            io.clean_cs_micrograph_path(
                "/data/P1/J298/motioncorrected/004163012191649015490_250123_SF0000_00004_1-4_patch_aligned_doseweighted.mrc"
            )
            == "250123_SF0000_00004_1-4.mrc"
        )
        # Only _patch_aligned_doseweighted (no hash)
        assert (
            io.clean_cs_micrograph_path(
                "250123_SF0000_00004_1-4_patch_aligned_doseweighted.mrc"
            )
            == "250123_SF0000_00004_1-4.mrc"
        )
        # Already clean (no hash, no _patch_aligned_doseweighted)
        assert (
            io.clean_cs_micrograph_path("250123_SF0000_00004_1-4.mrc")
            == "250123_SF0000_00004_1-4.mrc"
        )


class TestCsFromRelionImport:
    """cs2dataframe on particles that cryoSPARC imported from RELION stars."""

    @staticmethod
    def _project(tmp_path, jobs, chunked=True):
        from test_helical_pitch_cs_loader import make_import_project

        return make_import_project(tmp_path, jobs, chunked=chunked)

    def test_chunked_import_file_is_detected(self, tmp_path):
        cs_file = self._project(tmp_path, {"J1": [1, 1, 2]}, chunked=True)
        df = io.cs2dataframe(cs_file, warn_missing_ctf=0)
        assert df.attrs["convention"] == "relion"
        assert list(df["rlnHelicalTubeID"]) == [1, 1, 2]

    def test_unchunked_import_file_is_detected(self, tmp_path):
        cs_file = self._project(tmp_path, {"J1": [1, 1, 2]}, chunked=False)
        df = io.cs2dataframe(cs_file, warn_missing_ctf=0)
        assert df.attrs["convention"] == "relion"

    def test_overlay_follows_the_uid_not_the_row_order(self, tmp_path):
        # the .cs rows are in reverse; classes were assigned by .cs row
        cs_file = self._project(tmp_path, {"J1": [1, 1, 1, 1]})
        df = io.cs2dataframe(cs_file, warn_missing_ctf=0)
        cs = np.load(cs_file)
        expected = {
            int(u): int(c) + 1 for u, c in zip(cs["uid"], cs["alignments2D/class"])
        }
        star_uids = sorted(expected)  # import order = star order
        assert list(df["rlnClassNumber"]) == [expected[u] for u in star_uids]

    def test_shift_and_pose_use_the_library_conventions(self, tmp_path):
        cs_file = self._project(tmp_path, {"J1": [1, 1]})
        df = io.cs2dataframe(cs_file, warn_missing_ctf=0)
        # origin = -shift * psize, as dataframe_cryosparc_to_relion does
        assert np.allclose(df["rlnOriginXAngst"], -2.0 * 1.15, atol=1e-5)
        assert np.allclose(df["rlnOriginYAngst"], 1.0 * 1.15, atol=1e-5)
        assert "rlnMaxValueProbDistribution" in df

    def test_every_import_job_is_used(self, tmp_path):
        cs_file = self._project(tmp_path, {"J1": [1, 1, 1], "J2": [1, 1]})
        df = io.cs2dataframe(cs_file, warn_missing_ctf=0)
        assert len(df) == 5
        assert set(df["rlnImageName"].str.split("@").str[1]) == {
            "Extract/J1.mrcs",
            "Extract/J2.mrcs",
        }

    def test_imports_sharing_a_micrograph_keep_their_filaments_apart(self, tmp_path):
        cs_file = self._project(tmp_path, {"J1": [1, 1, 1], "J2": [1, 1]})
        df = io.cs2dataframe(cs_file, warn_missing_ctf=0)
        assert df.groupby(["rlnMicrographName", "rlnHelicalTubeID"]).ngroups == 2

    def test_not_an_import_when_a_job_lacks_its_star(self, tmp_path):
        cs_file = self._project(tmp_path, {"J1": [1, 1], "J2": [1]})
        (tmp_path / "CS-proj" / "J2" / "particles.star").unlink()
        assert io._detect_cs_import_origin(cs_file) == []


def _save_cs(path, uids, fields=None):
    """Write a .cs file with these *uids* and extra (name, dtype, values) fields."""
    fields = fields or []
    dtype = [("uid", "<u8")] + [(name, dt) for name, dt, _ in fields]
    table = np.zeros(len(uids), dtype=dtype)
    table["uid"] = uids
    for name, _, values in fields:
        table[name] = values
    with open(path, "wb") as f:
        np.save(f, table)
    return path


class TestFindCsPassthrough:
    """The passthrough file of a job is found by its name and the uids it holds."""

    def test_patch_ctf(self, tmp_path):
        _save_cs(tmp_path / "exposures_ctf_estimated.cs", range(5))
        _save_cs(tmp_path / "J6_passthrough_exposures.cs", range(5))
        _save_cs(tmp_path / "J6_passthrough_exposures_incomplete.cs", [5, 6])
        found = io.find_cs_passthrough(
            tmp_path / "exposures_ctf_estimated.cs", uids=np.arange(5)
        )
        assert found.name == "J6_passthrough_exposures.cs"

    @pytest.mark.parametrize("which", ["accepted", "rejected"])
    def test_curate_exposures(self, tmp_path, which):
        uids = {"accepted": [0, 1, 2, 3], "rejected": [4, 5]}
        for kind, u in uids.items():
            _save_cs(tmp_path / f"0_exposures_{kind}.cs", u)
            _save_cs(tmp_path / f"J8_passthrough_exposures_{kind}.cs", u)
        _save_cs(tmp_path / "J8_passthrough_exposures_manual_rejected.cs", [5])
        found = io.find_cs_passthrough(
            tmp_path / f"0_exposures_{which}.cs", uids=uids[which]
        )
        assert found.name == f"J8_passthrough_exposures_{which}.cs"

    def test_select2d(self, tmp_path):
        _save_cs(tmp_path / "particles_selected.cs", [1, 2])
        _save_cs(tmp_path / "particles_excluded.cs", [3])
        _save_cs(tmp_path / "J20_passthrough_particles_selected.cs", [1, 2])
        _save_cs(tmp_path / "J20_passthrough_particles_excluded.cs", [3])
        found = io.find_cs_passthrough(tmp_path / "particles_selected.cs", [1, 2])
        assert found.name == "J20_passthrough_particles_selected.cs"

    def test_class2d(self, tmp_path):
        _save_cs(tmp_path / "J5_020_particles.cs", [1, 2, 3])
        _save_cs(tmp_path / "J5_passthrough_particles.cs", [1, 2, 3])
        found = io.find_cs_passthrough(tmp_path / "J5_020_particles.cs", [1, 2, 3])
        assert found.name == "J5_passthrough_particles.cs"

    def test_an_unknown_name_is_found_by_its_uids(self, tmp_path):
        _save_cs(tmp_path / "exposures_ctf_estimated.cs", range(5))
        _save_cs(tmp_path / "J6_passthrough_exposures_incomplete.cs", [5, 6])
        _save_cs(tmp_path / "J6_passthrough_exposures_all.cs", range(7))
        found = io.find_cs_passthrough(
            tmp_path / "exposures_ctf_estimated.cs", uids=np.arange(5)
        )
        assert found.name == "J6_passthrough_exposures_all.cs"

    def test_a_file_without_the_uids_is_not_used(self, tmp_path):
        _save_cs(tmp_path / "exposures_ctf_estimated.cs", range(5))
        _save_cs(tmp_path / "J6_passthrough_exposures.cs", [10, 11])
        found = io.find_cs_passthrough(
            tmp_path / "exposures_ctf_estimated.cs", uids=np.arange(5)
        )
        assert found is None

    def test_a_passthrough_file_has_none(self, tmp_path):
        _save_cs(tmp_path / "exposures_ctf_estimated.cs", range(5))
        _save_cs(tmp_path / "J6_passthrough_exposures.cs", range(5))
        found = io.find_cs_passthrough(
            tmp_path / "J6_passthrough_exposures.cs", uids=np.arange(5)
        )
        assert found is None

    def test_without_uids_only_a_matching_name_is_used(self, tmp_path):
        _save_cs(tmp_path / "J6_passthrough_exposures_all.cs", range(5))
        assert io.find_cs_passthrough(tmp_path / "exposures_ctf_estimated.cs") is None
        _save_cs(tmp_path / "J6_passthrough_exposures.cs", range(5))
        found = io.find_cs_passthrough(tmp_path / "exposures_ctf_estimated.cs")
        assert found.name == "J6_passthrough_exposures.cs"


class TestCsExposuresPassthrough:
    """cs2dataframe merges the passthrough of a micrograph job on its own."""

    @staticmethod
    def _patch_ctf(tmp_path, n=4):
        project = tmp_path / "P1"
        mics = project / "J3" / "motioncorrected"
        mics.mkdir(parents=True)
        (project / "project.json").write_text("{}")
        for i in range(n):
            (mics / f"m{i}.mrc").write_bytes(b"x")
        job = project / "J6"
        job.mkdir()
        _save_cs(
            job / "exposures_ctf_estimated.cs",
            range(n),
            [
                ("ctf/accel_kv", "<f4", 300.0),
                ("ctf/cs_mm", "<f4", 2.7),
                ("ctf/amp_contrast", "<f4", 0.1),
                ("ctf/df1_A", "<f4", np.arange(n) * 1000.0 + 10000.0),
                ("ctf/df2_A", "<f4", 9000.0),
                ("ctf/df_angle_rad", "<f4", 0.0),
            ],
        )
        _save_cs(
            job / "J6_passthrough_exposures.cs",
            range(n),
            [
                (
                    "micrograph_blob/path",
                    "S40",
                    [f"J3/motioncorrected/m{i}.mrc".encode() for i in range(n)],
                ),
                ("micrograph_blob/psize_A", "<f4", 1.0),
            ],
        )
        _save_cs(job / "J6_passthrough_exposures_incomplete.cs", [n, n + 1])
        return job

    def test_the_micrographs_and_ctf_come_together(self, tmp_path, monkeypatch):
        job = self._patch_ctf(tmp_path)
        monkeypatch.chdir(tmp_path)
        df = io.cs2dataframe(str(job / "exposures_ctf_estimated.cs"))
        assert len(df) == 4
        assert list(df["ctf/df1_A"]) == [10000.0, 11000.0, 12000.0, 13000.0]
        assert [Path(p).name for p in df["micrograph_blob/path"]] == [
            f"m{i}.mrc" for i in range(4)
        ]

    def test_a_given_passthrough_file_is_used_instead(self, tmp_path, monkeypatch):
        job = self._patch_ctf(tmp_path)
        monkeypatch.chdir(tmp_path)
        with pytest.raises(io.HeliconIOError, match="path info"):
            io.cs2dataframe(
                str(job / "exposures_ctf_estimated.cs"),
                passthrough_files=[str(job / "J6_passthrough_exposures_incomplete.cs")],
            )


class TestMergeOpticsGroups:
    @staticmethod
    def _optics(numbers, voltages, names=None):
        return pd.DataFrame(
            {
                "rlnOpticsGroup": numbers,
                "rlnOpticsGroupName": names or [f"opticsGroup{n}" for n in numbers],
                "rlnVoltage": voltages,
                "rlnImagePixelSize": [1.0] * len(numbers),
            }
        )

    def test_shared_groups_are_kept_once(self):
        optics = io.merge_optics_groups(
            [
                self._optics([1, 2], [300.0, 200.0]),
                self._optics([2, 1], [200.0, 300.0]),
                self._optics([3], [120.0]),
            ]
        )
        assert optics["rlnOpticsGroup"].tolist() == [1, 2, 3]
        assert optics["rlnVoltage"].tolist() == [300.0, 200.0, 120.0]

    def test_same_number_with_different_parameters_is_an_error(self):
        with pytest.raises(HeliconValueError, match="rlnVoltage"):
            io.merge_optics_groups(
                [self._optics([1], [300.0]), self._optics([1], [200.0])],
                labels=["a.star", "b.star"],
            )

    def test_same_number_with_different_name_is_an_error(self):
        with pytest.raises(HeliconValueError, match="rlnOpticsGroupName"):
            io.merge_optics_groups(
                [
                    self._optics([1], [300.0], names=["krios"]),
                    self._optics([1], [300.0], names=["glacios"]),
                ]
            )

    def test_same_name_with_different_number_is_an_error(self):
        with pytest.raises(HeliconValueError, match="rlnOpticsGroup "):
            io.merge_optics_groups(
                [
                    self._optics([1], [300.0], names=["krios"]),
                    self._optics([2], [300.0], names=["krios"]),
                ]
            )

    def test_group_listed_twice_in_one_input_is_an_error(self):
        with pytest.raises(HeliconValueError, match="more than once"):
            io.merge_optics_groups([self._optics([1, 1], [300.0, 300.0])])

    def test_inputs_without_optics(self):
        assert io.merge_optics_groups([None, None]) is None
        optics = io.merge_optics_groups([None, self._optics([1], [300.0])])
        assert optics["rlnOpticsGroup"].tolist() == [1]


def _particles_df():
    return pd.DataFrame(
        {
            "rlnImageName": ["001@a.mrcs", "002@a.mrcs"],
            "rlnClassNumber": [1, 2],
            "rlnVoltage": [300.0, 300.0],
            "rlnSphericalAberration": [2.7, 2.7],
            "rlnMicrographOriginalPixelSize": [1.0, 1.0],
            "rlnImageSize": [64, 64],
            "rlnImagePixelSize": [1.0, 1.0],
        }
    )


class TestStarWriteSafety:
    def test_a_write_without_rln_columns_is_refused(self, tmp_path):
        out = tmp_path / "out.star"
        out.write_text("data_particles\n")
        df = pd.DataFrame({"foo": [1]})
        df.attrs["convention"] = "relion"
        with pytest.raises(HeliconValueError, match="no rln"):
            io.dataframe2star(df, str(out))
        assert out.read_text() == "data_particles\n"

    def test_a_failed_write_keeps_the_old_file(self, tmp_path):
        out = tmp_path / "out.star"
        io.dataframe2star(_particles_df(), str(out))
        before = out.read_text()

        def boom(fp, data, tag):
            fp.write("half a star file")
            raise OSError("disk full")

        with patch.object(io, "_write_star_blocks", side_effect=boom):
            with pytest.raises(OSError):
                io.dataframe2star(_particles_df(), str(out))
        assert out.read_text() == before
        assert list(tmp_path.glob("*.tmp")) == []

    def test_a_failed_cs_write_keeps_the_old_file(self, tmp_path):
        out = tmp_path / "out.cs"
        io.dataframe2cs(_particles_df(), str(out))
        before = out.read_bytes()
        with patch.object(io.np, "save", side_effect=OSError("disk full")):
            with pytest.raises(OSError):
                io.dataframe2cs(_particles_df(), str(out))
        assert out.read_bytes() == before
        assert list(tmp_path.glob("*.tmp")) == []

    def test_a_value_with_a_space_is_quoted(self, tmp_path):
        df = _particles_df()
        df["rlnImageName"] = ["001@my data/mic 1.mrcs", "002@a.mrcs"]
        out = tmp_path / "out.star"
        io.dataframe2star(df, str(out))
        text = out.read_text()
        assert "'001@my data/mic 1.mrcs'" in text
        assert "002@a.mrcs" in text
        assert "'002@a.mrcs'" not in text

    def test_a_quoted_value_round_trips(self, tmp_path):
        # an unquoted name with a space gains columns in every STAR reader
        df = _particles_df()
        df["rlnImageName"] = ["001@my data/mic 1.mrcs", "002@a.mrcs"]
        out = tmp_path / "out.star"
        io.dataframe2star(df, str(out))
        back = io.star2dataframe(str(out), ignore_bad_particle_path=2)
        assert list(back["rlnImageName"]) == list(df["rlnImageName"])


class TestEmptyStar:
    def test_an_empty_frame_is_returned_unchanged(self):
        # a header-only STAR (or every row corrupt) leaves no row to inspect
        data = pd.DataFrame({"rlnImageName": pd.Series([], dtype=str)})
        assert io.dataframe_normalize_filename(data) is data


class TestPixelSize:
    def test_the_columns_holding_the_pixel_size_are_updated(self):
        data = pd.DataFrame({"rlnImagePixelSize": [1.0]})
        data.attrs["optics"] = pd.DataFrame(
            {"rlnOpticsGroup": [1], "rlnImagePixelSize": [1.0]}
        )
        io.setPixelSize(data, 2.0)
        assert data["rlnImagePixelSize"].iloc[0] == 2.0
        assert data.attrs["optics"]["rlnImagePixelSize"].iloc[0] == 2.0

    def test_a_size_read_from_an_image_header_is_not_written_back(self):
        # getPixelSize falls back to the image header: the image name column is
        # not a pixel-size column and must not be overwritten
        data = pd.DataFrame(
            {
                "rlnImageName": ["1@a.mrcs"],
                "rlnDefocusU": [10000.0],
                "rlnDefocusV": [10000.0],
            }
        )
        data.attrs["optics"] = pd.DataFrame({"rlnOpticsGroup": [1]})
        with patch.object(io, "getPixelSize", return_value=(1.0, None)):
            io.setPixelSize(data, 2.0, update_defocus=True)
        assert data["rlnImageName"].iloc[0] == "1@a.mrcs"
        assert list(data.attrs["optics"].columns) == ["rlnOpticsGroup"]
        assert data["rlnDefocusU"].iloc[0] == 40000.0  # (2.0 / 1.0) ** 2

    def test_an_unknown_old_size_does_not_raise(self):
        data = pd.DataFrame({"foo": [0.0, 1.0]})
        io.setPixelSize(data, 2.0, update_defocus=True)
        assert list(data.columns) == ["foo"]


class TestDataTypeGuessing:
    def test_guess_data_type_reports_what_parses(self):
        assert io.guess_data_type("9") is int
        assert io.guess_data_type("0.5") is float
        assert io.guess_data_type("x") is str

    def test_an_int_column_of_an_all_nan_row_keeps_its_dtype(self, tmp_path):
        star = tmp_path / "bad.star"
        star.write_text(
            "data_particles\n\nloop_\n"
            "_rlnImageName #1\n_rlnClassNumber #2\n_rlnImageSize #3\n"
            "1@a.mrcs 1 64\n"
            "2@a.mrcs\n"
            "3@a.mrcs 3 64\n"
        )
        df = io.star2dataframe(str(star), ignore_bad_particle_path=2)
        assert len(df) == 2
        assert df["rlnClassNumber"].dtype == np.int64
        assert df["rlnImageSize"].dtype == np.int64


class TestMrc2Mrcs:
    def test_a_link_made_by_another_process_is_tolerated(self, tmp_path):
        mrc = tmp_path / "mic.mrc"
        mrc.touch()
        data = pd.DataFrame({"rlnImageName": [f"1@{mrc}"]})
        with patch.object(io.os, "symlink", side_effect=FileExistsError):
            out = io.mrc2mrcs(data)
        assert out["rlnImageName"].iloc[0] == f"1@{mrc.with_suffix('.mrcs')}"

    def test_a_read_only_folder_gets_links_beside_the_star(self, tmp_path):
        # the old fallback wrote to a relative "./mrc2mrcs", so the rewritten
        # STAR only resolved from the directory the converter ran in
        mrc_dir = tmp_path / "images"
        mrc_dir.mkdir()
        mrc = mrc_dir / "mic.mrc"
        mrc.touch()
        star_dir = tmp_path / "star"
        star_dir.mkdir()
        data = pd.DataFrame({"rlnImageName": [f"1@{mrc}"]})
        data.attrs["source_path"] = str(star_dir / "particles.star")

        mrc_dir.chmod(0o500)
        try:
            out = io.mrc2mrcs(data)
        finally:
            mrc_dir.chmod(0o700)

        link = Path(str(out["rlnImageName"].iloc[0]).split("@", 1)[1])
        assert link.is_absolute()
        assert link == star_dir / "mrc2mrcs" / "mic.mrcs"

    def test_a_list_of_sources_from_images2dataframe_is_accepted(self, tmp_path):
        # images2star passes its inputs as a list, so source_path is a list
        # even for one file; Path(list) raised a TypeError
        mrc_dir = tmp_path / "images"
        mrc_dir.mkdir()
        mrc = mrc_dir / "mic.mrc"
        mrc.touch()
        cs_dir = tmp_path / "J15"
        cs_dir.mkdir()
        data = pd.DataFrame({"rlnImageName": [f"1@{mrc}"]})
        data.attrs["source_path"] = [str(cs_dir / "J15_020_particles.cs")]

        real_access = io.os.access

        def access(path, mode):
            if Path(path) == mrc_dir and mode == io.os.W_OK:
                return False
            return real_access(path, mode)

        with (
            patch.object(io.os, "access", side_effect=access),
            patch.object(io.os, "symlink"),
        ):
            out = io.mrc2mrcs(data)

        link = Path(str(out["rlnImageName"].iloc[0]).split("@", 1)[1])
        assert link == cs_dir / "mrc2mrcs" / "mic.mrcs"
        assert link.parent.is_dir()
