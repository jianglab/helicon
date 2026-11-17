"""images2star writes the paths of a CryoSPARC .cs file through a link to the project.

The STAR file names each particle stack and micrograph as ``<link>/<path in the
project>``, relative to the working directory, where ``<link>`` is a link to the
CryoSPARC project folder made in the working directory. Moving the STAR file and
the link together keeps every path valid.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import starfile

from helicon.commands import images2star
from helicon.lib import io
from helicon.lib.exceptions import HeliconFileExistsError


def _can_symlink(folder: Path) -> bool:
    try:
        os.symlink(folder, folder / "_probe_link", target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    (folder / "_probe_link").unlink()
    return True


@pytest.fixture
def symlinks(tmp_path):
    if not _can_symlink(tmp_path):
        pytest.skip("symbolic links cannot be made here")


def _write_mrc(path: Path, shape) -> None:
    import mrcfile

    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(np.zeros(shape, dtype=np.float32))
        mrc.voxel_size = 1.0


def _make_project(parent: Path, name: str = "CS-proj", stack: str = "stack.mrcs"):
    """A CryoSPARC project with an extraction job; returns the .cs file of its particles."""
    project = parent / name
    (project / "J1" / "imported").mkdir(parents=True)
    (project / "J5" / "extract").mkdir(parents=True)
    (project / "project.json").write_text("{}")
    n = 3
    _write_mrc(project / "J1" / "imported" / "mic1.mrc", (16, 16))
    _write_mrc(project / "J5" / "extract" / stack, (n, 8, 8))
    table = np.zeros(
        n,
        dtype=[
            ("uid", "u8"),
            ("blob/path", "S64"),
            ("blob/idx", "u4"),
            ("blob/psize_A", "f4"),
            ("location/micrograph_path", "S64"),
            ("ctf/accel_kv", "f4"),
            ("ctf/cs_mm", "f4"),
            ("ctf/amp_contrast", "f4"),
        ],
    )
    table["uid"] = np.arange(n) + 100
    table["blob/path"] = f">J5/extract/{stack}".encode()
    table["blob/idx"] = np.arange(n)
    table["blob/psize_A"] = 1.0
    table["location/micrograph_path"] = b"J1/imported/mic1.mrc"
    table["ctf/accel_kv"] = 300
    table["ctf/cs_mm"] = 2.7
    table["ctf/amp_contrast"] = 0.1
    cs_file = project / "J5" / "J5_particles.cs"
    with open(cs_file, "wb") as f:
        np.save(f, table)
    return cs_file


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["helicon", "images2star", *argv])
    monkeypatch.setattr(images2star.helicon, "log_command_line", lambda: None)
    parser = images2star.add_args(argparse.ArgumentParser())
    args = images2star.check_args(parser.parse_args(argv), parser)
    images2star.main(args)


def _read(star):
    data = starfile.read(star)
    return data["particles"] if isinstance(data, dict) else data


def _files(column):
    return set(column.astype(str).str.split("@").str[-1])


class TestArguments:
    def test_the_link_is_made_by_default(self):
        parser = images2star.add_args(argparse.ArgumentParser())
        args = parser.parse_args(["in.cs", "out.star"])
        assert images2star.csparc_root_link_value(args.csparcRootLink) is True

    def test_zero_turns_it_off_and_a_name_names_the_link(self):
        parser = images2star.add_args(argparse.ArgumentParser())
        off = parser.parse_args(["in.cs", "out.star", "--csparcRootLink", "0"])
        named = parser.parse_args(["in.cs", "out.star", "--csparcRootLink", "P12"])
        assert images2star.csparc_root_link_value(off.csparcRootLink) is None
        assert images2star.csparc_root_link_value(named.csparcRootLink) == "P12"


class TestRootLink:
    def test_a_folder_that_is_not_a_project_gets_no_link(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path)
        (tmp_path / "CS-proj" / "project.json").unlink()
        monkeypatch.chdir(tmp_path)
        assert io.cryosparc_root_link(str(cs_file)) is None

    def test_the_project_folder_itself_is_used_as_it_is(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path)
        assert io.cryosparc_root_link(str(cs_file)) == "CS-proj"
        assert not (tmp_path / "CS-proj").is_symlink()

    def test_inside_the_project_no_link_is_needed(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path / "CS-proj")
        assert io.cryosparc_root_link(str(cs_file)) == ""
        monkeypatch.chdir(tmp_path / "CS-proj" / "J5")
        assert io.cryosparc_root_link(str(cs_file)) == ".."

    def test_a_name_taken_by_something_else_is_refused(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path / "data")
        work = tmp_path / "work"
        (work / "CS-proj").mkdir(parents=True)
        monkeypatch.chdir(work)
        with pytest.raises(HeliconFileExistsError, match="--csparcRootLink"):
            io.cryosparc_root_link(str(cs_file))

    def test_a_link_is_made_and_then_reused(self, tmp_path, monkeypatch, symlinks):
        cs_file = _make_project(tmp_path / "data")
        work = tmp_path / "work"
        work.mkdir()
        monkeypatch.chdir(work)
        assert io.cryosparc_root_link(str(cs_file), "P12") == "P12"
        assert (work / "P12").is_symlink()
        assert (work / "P12").resolve() == (tmp_path / "data" / "CS-proj").resolve()
        assert io.cryosparc_root_link(str(cs_file), "P12") == "P12"


class TestReadCs:
    def test_paths_are_read_as_before_and_mapped_through_the_project(
        self, tmp_path, monkeypatch
    ):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path)
        data = io.cs2dataframe(str(cs_file), csparc_root_link=True)
        stack = str((tmp_path / "CS-proj/J5/extract/stack.mrcs").resolve())
        mic = str((tmp_path / "CS-proj/J1/imported/mic1.mrc").resolve())
        assert set(data["blob/path"]) == {stack}
        # the ">" CryoSPARC puts before a path in the project is dropped
        assert data.attrs["csparc_root_paths"] == {
            stack: "CS-proj/J5/extract/stack.mrcs",
            mic: "CS-proj/J1/imported/mic1.mrc",
        }

    def test_without_the_option_nothing_is_mapped(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path)
        data = io.cs2dataframe(str(cs_file))
        assert "csparc_root_paths" not in data.attrs

    def test_images2dataframe_keeps_the_map_through_the_conversion(
        self, tmp_path, monkeypatch
    ):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path)
        data = io.images2dataframe(
            [str(cs_file)], target_convention="relion", csparc_root_link=True
        )
        assert (
            "CS-proj/J5/extract/stack.mrcs" in data.attrs["csparc_root_paths"].values()
        )


class TestPathsThroughRoot:
    def test_the_file_part_of_an_image_name_is_mapped(self):
        data = pd.DataFrame(
            {
                "rlnImageName": ["000001@/real/J5/s.mrcs", "000002@/other/s.mrcs"],
                "rlnMicrographName": ["/real/J1/m.mrc", "/other/m.mrc"],
            }
        )
        root_paths = {"/real/J5/s.mrcs": "P/J5/s.mrcs", "/real/J1/m.mrc": "P/J1/m.mrc"}
        out = images2star.csparc_paths_through_root(data, root_paths)
        assert list(out["rlnImageName"]) == [
            "000001@P/J5/s.mrcs",
            "000002@/other/s.mrcs",
        ]
        assert list(out["rlnMicrographName"]) == ["P/J1/m.mrc", "/other/m.mrc"]


class TestImages2star:
    def test_paths_are_relative_to_the_working_directory(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path)
        _run(monkeypatch, [str(cs_file), "out.star", "--verbose", "0"])
        data = _read(tmp_path / "out.star")
        assert _files(data["rlnImageName"]) == {"CS-proj/J5/extract/stack.mrcs"}
        assert _files(data["rlnMicrographName"]) == {"CS-proj/J1/imported/mic1.mrc"}

    def test_in_a_relion_project_the_paths_stay_through_the_link(
        self, tmp_path, monkeypatch
    ):
        cs_file = _make_project(tmp_path)
        (tmp_path / ".gui_projectdir").touch()
        (tmp_path / "Select").mkdir()
        monkeypatch.chdir(tmp_path)
        _run(monkeypatch, [str(cs_file), "Select/out.star", "--verbose", "0"])
        data = _read(tmp_path / "Select" / "out.star")
        assert _files(data["rlnImageName"]) == {"CS-proj/J5/extract/stack.mrcs"}

    def test_zero_writes_real_paths(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path)
        _run(
            monkeypatch,
            [str(cs_file), "out.star", "--verbose", "0", "--csparcRootLink", "0"],
        )
        data = _read(tmp_path / "out.star")
        stack = (tmp_path / "CS-proj/J5/extract/stack.mrcs").resolve()
        assert _files(data["rlnImageName"]) == {str(stack)}

    def test_path_other_than_current_does_not_use_the_link(self, tmp_path, monkeypatch):
        cs_file = _make_project(tmp_path)
        monkeypatch.chdir(tmp_path)
        _run(
            monkeypatch,
            [str(cs_file), "out.star", "--verbose", "0", "--path", "absolute"],
        )
        data = _read(tmp_path / "out.star")
        assert all(Path(f).is_absolute() for f in _files(data["rlnImageName"]))

    def test_the_star_and_the_link_can_be_moved_together(
        self, tmp_path, monkeypatch, symlinks
    ):
        # the imported micrograph is a link to the raw data, outside the project:
        # its path stays the one in the project
        raw = tmp_path / "raw"
        raw.mkdir()
        _write_mrc(raw / "mic1.mrc", (16, 16))
        cs_file = _make_project(tmp_path / "data", stack="stack.mrc")
        imported = tmp_path / "data" / "CS-proj" / "J1" / "imported" / "mic1.mrc"
        imported.unlink()
        os.symlink(raw / "mic1.mrc", imported)

        work = tmp_path / "work"
        work.mkdir()
        monkeypatch.chdir(work)
        _run(monkeypatch, [str(cs_file), "out.star", "--verbose", "0"])
        data = _read(work / "out.star")
        assert _files(data["rlnImageName"]) == {"CS-proj/J5/extract/stack.mrcs"}
        assert _files(data["rlnMicrographName"]) == {"CS-proj/J1/imported/mic1.mrc"}
        # the .mrcs link beside the .mrc points to it by name
        mrcs = tmp_path / "data/CS-proj/J5/extract/stack.mrcs"
        assert os.readlink(mrcs) == "stack.mrc"

        moved = tmp_path / "moved"
        moved.mkdir()
        shutil.move(str(work / "out.star"), str(moved / "out.star"))
        shutil.move(str(work / "CS-proj"), str(moved / "CS-proj"))
        monkeypatch.chdir(moved)
        data = _read(moved / "out.star")
        for f in _files(data["rlnImageName"]) | _files(data["rlnMicrographName"]):
            assert Path(f).is_file(), f


class TestMrc2mrcsRelative:
    def test_a_read_only_folder_gets_a_relative_link_in_the_working_directory(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "P" / "J5").mkdir(parents=True)
        (tmp_path / "P" / "J5" / "s.mrc").touch()
        monkeypatch.chdir(tmp_path)
        data = pd.DataFrame({"rlnImageName": ["1@P/J5/s.mrc"]})
        real_access = io.os.access

        def access(path, mode):
            if Path(path) == Path("P/J5") and mode == io.os.W_OK:
                return False
            return real_access(path, mode)

        with (
            patch.object(io.os, "access", side_effect=access),
            patch.object(io.os, "symlink") as symlink,
        ):
            out = io.mrc2mrcs(data)

        link = Path(out["rlnImageName"].iloc[0].split("@", 1)[1])
        assert link == Path("mrc2mrcs") / "s.mrcs"
        target, made = symlink.call_args.args
        assert Path(made) == link
        assert Path(target) == Path("..") / "P" / "J5" / "s.mrc"

    def test_a_writable_folder_gets_a_link_by_name(self, tmp_path, monkeypatch):
        (tmp_path / "P" / "J5").mkdir(parents=True)
        (tmp_path / "P" / "J5" / "s.mrc").touch()
        monkeypatch.chdir(tmp_path)
        data = pd.DataFrame({"rlnImageName": ["1@P/J5/s.mrc"]})
        with patch.object(io.os, "symlink") as symlink:
            out = io.mrc2mrcs(data)
        assert Path(out["rlnImageName"].iloc[0].split("@", 1)[1]) == Path("P/J5/s.mrcs")
        assert symlink.call_args.args[0] == "s.mrc"
