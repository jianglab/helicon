"""The projection of a helical map, symmetrized over a whole pitch.

A Class3D or Refine3D job of RELION reconstructs a short box of a helix and the
symmetry it imposed (twist, rise and point group). Extending that box with the
symmetry to a whole pitch and projecting it gives what the filament looks like
from the side: the picture that 2D class averages are compared with.

The helix of a whole pitch can be many times longer than the map (a twist of
0.5° and a rise of 4.75 Å is a pitch of 3420 Å), and the symmetrized volume of
it would take gigabytes. It is never built: the helix is made a piece at a time
(:func:`helicon.apply_helical_symmetry` with ``z_offset``) and each piece is
projected before the next is made.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

# RELION's default for the central part of the box the symmetry is imposed from
DEFAULT_Z_FRACTION = 0.3

# the largest box made at a time, in voxels (two float32 buffers of this size)
_CHUNK_VOXELS = 32 * 1024 * 1024

# the longest projection made, in pixels: beyond this the twist is almost zero
MAX_LENGTH = 100_000

_MAP_NAME = re.compile(
    r"^(?P<root>.+?)(?:_(?P<half>half[12]))?_class(?P<cls>\d+)(?:_unfil)?$"
)


def helical_pitch(twist: float, rise: float) -> float:
    """The length (Å) of a whole pitch of a helix.

    A twist near 180° (a pseudo-2₁ screw, as in many amyloids) is counted from
    the 180° it is close to, the way the HelicalProjection app counts it: the
    filament turns by ``180 - |twist|`` per pair of subunits.

    Parameters
    ----------
    twist : float
        Helical twist in degrees.
    rise : float
        Helical rise in Å.

    Returns
    -------
    float
        The pitch in Å; ``inf`` when the twist is (almost) zero or 180°.
    """
    from helicon.lib.angular import set_to_periodic_range

    t = abs(set_to_periodic_range(float(twist), min=-180, max=180))
    if t >= 90:
        t = 180 - t
    if t < 1e-6 or rise <= 0:
        return math.inf
    return 360.0 / t * abs(float(rise))


def length_pixels(pitch: float, apix: float, n_pitch: float = 1.0) -> int:
    """The length in pixels (even, at least 2) of ``n_pitch`` pitches of ``pitch`` Å."""
    if not math.isfinite(pitch) or apix <= 0:
        return 0
    n = math.ceil(pitch * n_pitch / apix - 1e-6)
    return max(2, n + n % 2)


def _job_option(folder: Path, name: str) -> str | None:
    """The value of an option in the ``job.star`` of a RELION job."""
    try:
        text = (folder / "job.star").read_text(errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == name:
            return " ".join(parts[1:]).strip("\"'")
    return None


def _note_option(folder: Path, name: str) -> str | None:
    """The value of ``--name`` in the last command of a RELION job's ``note.txt``."""
    try:
        text = (folder / "note.txt").read_text(errors="replace")
    except OSError:
        return None
    found = None
    for line in text.splitlines():
        parts = line.split()
        for i, part in enumerate(parts[:-1]):
            if part == f"--{name}":
                found = parts[i + 1]
    return found


def _float(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def parse_point_group(sym: str | None) -> tuple[int, str]:
    """The cyclic order of a point group: ``"C3"`` gives ``(3, "")``.

    Parameters
    ----------
    sym : str or None
        A RELION point group (``C1``, ``C3``, ``D2``...).

    Returns
    -------
    tuple of (int, str)
        The order around the helical axis (1 when it cannot be read), and a note
        when part of the group cannot be imposed here (the two-fold axes of a
        dihedral group), else ``""``.
    """
    if not sym:
        return 1, ""
    m = re.fullmatch(r"\s*([CcDd])(\d+)\s*", str(sym))
    if not m:
        return 1, f"point group {sym} is not cyclic: C1 is used"
    n = max(1, int(m.group(2)))
    if m.group(1).upper() == "D":
        return n, f"the two-fold axes of {sym.strip()} are not imposed (C{n} is)"
    return n, ""


def find_model_star(map_path: str | Path) -> tuple[Path | None, int]:
    """The ``model.star`` of a RELION map and the class of the map in it.

    ``run_it025_class002.mrc`` is class 2 of ``run_it025_model.star``;
    ``run_half1_class001_unfil.mrc`` is class 1 of ``run_half1_model.star`` or,
    failing that, ``run_model.star``.

    Parameters
    ----------
    map_path : str or Path
        A map written by a Class3D or Refine3D job.

    Returns
    -------
    tuple of (Path or None, int)
        The model file (None when there is none) and the class number (1 when
        the name does not say).
    """
    path = Path(map_path)
    folder = path.parent
    m = _MAP_NAME.match(path.stem)
    candidates = []
    cls = 1
    if m:
        root, half, cls = m.group("root"), m.group("half"), int(m.group("cls"))
        if half:
            candidates.append(folder / f"{root}_{half}_model.star")
        candidates += [
            folder / f"{root}_model.star",
            folder / f"{root}_half1_model.star",
        ]
    for c in candidates:
        if c.is_file():
            return c, cls
    # the newest model of the job
    models = sorted(folder.glob("*model.star"), key=lambda p: p.stat().st_mtime)
    return (models[-1] if models else None), cls


def relion_helical_parameters(map_path: str | Path) -> dict:
    """The helical symmetry a RELION Class3D/Refine3D job used for a map.

    The twist and rise are those refined for the map's class (``rlnHelicalTwist``
    and ``rlnHelicalRise`` of the ``model_classes`` table), else the initial
    ones of the job; the point group and the central Z percentage are the job's
    options (``job.star``, else the command in ``note.txt``).

    Parameters
    ----------
    map_path : str or Path
        A map of the job.

    Returns
    -------
    dict
        ``twist`` (°) and ``rise`` (Å), None when not found; ``csym`` (int);
        ``sym`` (str, the job's point group); ``z_fraction`` (0-1);
        ``class_number``; ``model_star`` (Path or None); ``source`` (what the
        values were read from, for the user); ``note`` (a warning, or ``""``).
    """
    from helicon.lib.gui.job_outcome import _star_loop

    folder = Path(map_path).parent
    model, cls = find_model_star(map_path)
    twist = rise = None
    sources = []
    if model is not None:
        table = _star_loop(model, "model_classes")
        twists = table.get("rlnHelicalTwist", [])
        rises = table.get("rlnHelicalRise", [])
        if 0 < cls <= min(len(twists), len(rises)):
            twist, rise = _float(twists[cls - 1]), _float(rises[cls - 1])
            if twist is not None and rise is not None:
                sources.append(f"{model.name} (class {cls})")
    if twist is None or rise is None:
        twist = _float(_job_option(folder, "helical_twist_initial"))
        rise = _float(_job_option(folder, "helical_rise_initial"))
        if twist is None or rise is None:
            twist = _float(_note_option(folder, "helical_twist_initial"))
            rise = _float(_note_option(folder, "helical_rise_initial"))
        if twist is not None and rise is not None:
            sources.append("the initial twist and rise of the job")

    sym = _job_option(folder, "sym_name") or _note_option(folder, "sym")
    csym, note = parse_point_group(sym)

    z_fraction = None
    percent = _float(_job_option(folder, "helical_z_percentage"))
    if percent is not None:
        z_fraction = percent / 100
    else:
        # the command line takes a fraction
        z_fraction = _float(_note_option(folder, "helical_z_percentage"))
    if z_fraction is None or not 0 < z_fraction <= 1:
        z_fraction = DEFAULT_Z_FRACTION
    if sym:
        sources.append("job.star" if _job_option(folder, "sym_name") else "note.txt")
    return dict(
        twist=twist,
        rise=rise,
        csym=csym,
        sym=sym or "",
        z_fraction=z_fraction,
        class_number=cls,
        model_star=model,
        source=", ".join(sources),
        note=note,
    )


def pitch_projection(
    data: np.ndarray,
    apix: float,
    twist: float,
    rise: float,
    csym: int = 1,
    z_fraction: float = DEFAULT_Z_FRACTION,
    new_apix: float | None = None,
    length: int | None = None,
    width: int | None = None,
    axial_rotation: float = 0.0,
    vertical: bool = False,
    cpu: int = 1,
    progress=None,
    chunk_voxels: int = _CHUNK_VOXELS,
) -> np.ndarray:
    """Project a helical map symmetrized along a whole pitch (or any length).

    Parameters
    ----------
    data : np.ndarray
        The map, (nz, ny, nx), with the helical axis along z through the centre.
    apix : float
        Pixel size of the map in Å.
    twist, rise : float
        Helical twist (°) and rise (Å).
    csym : int, optional
        Cyclic symmetry around the helical axis.
    z_fraction : float, optional
        The central part of the map (a fraction of its length) the symmetry
        copies are taken from, as RELION's ``--helical_z_percentage``.
    new_apix : float, optional
        Pixel size of the projection in Å; by default that of the map. The map
        is low-pass filtered to the new Nyquist first when it is larger.
    length : int, optional
        Length of the projection along the helical axis in pixels; by default
        a whole pitch (:func:`helical_pitch`).
    width : int, optional
        Width of the projection across the axis in pixels; by default the width
        of the map. The whole filament is projected whatever the width: the
        projection is cut or padded to it.
    axial_rotation : float, optional
        Rotation (°) of the map around the helical axis before it is projected.
    vertical : bool, optional
        Put the helical axis along the rows (vertical) instead of the columns.
    cpu : int, optional
        Threads for the symmetrization.
    progress : callable, optional
        Called as ``progress(done, total)`` in pixels of length after each piece.
    chunk_voxels : int, optional
        The largest piece of the helix made at once, in voxels.

    Returns
    -------
    np.ndarray
        The projection, float32: (width, length), or (length, width) when
        ``vertical``.

    Raises
    ------
    ValueError
        For a rise that is not positive, a pitch too long to project, or a
        length or width below 2 pixels.
    """
    import helicon

    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"a 3D map is needed, not one of shape {data.shape}")
    if rise <= 0:
        raise ValueError(f"the rise must be positive, not {rise}")
    if apix <= 0:
        raise ValueError(f"the pixel size must be positive, not {apix}")
    new_apix = float(new_apix or apix)
    if new_apix <= 0:
        raise ValueError(f"the target pixel size must be positive, not {new_apix}")
    csym = max(1, int(csym))
    z_fraction = min(1.0, max(float(z_fraction), 1e-3))
    nz0, ny0, nx0 = data.shape

    if length is None:
        length = length_pixels(helical_pitch(twist, rise), new_apix)
        if length == 0:
            raise ValueError(
                f"a twist of {twist}° has no pitch: give the length of the projection"
            )
    length = int(length)
    if length > MAX_LENGTH:
        raise ValueError(
            f"{length} pixels is too long a projection (the most is {MAX_LENGTH}): "
            "use a larger pixel size or a shorter length"
        )
    # the depth projected through: the whole width of the map
    depth = max(2, int(math.ceil(max(ny0, nx0) * apix / new_apix)))
    width = depth if width is None else int(width)
    if length < 2 or width < 2:
        raise ValueError("the projection must be at least 2 pixels long and wide")

    # zero is solvent, as the symmetrization finds the structure along z by it
    data = data - np.float32(helicon.helical_background(data).mean)
    if axial_rotation:
        data = helicon.transform_map(data, rot=float(axial_rotation)).astype(np.float32)
    if new_apix > apix:
        data = helicon.low_high_pass_filter(
            data, low_pass_fraction=apix / new_apix
        ).astype(np.float32)

    # pieces at least as long as the map, so the piece in the middle, which has
    # no offset, takes in every copy (see apply_helical_symmetry)
    min_rows = int(math.ceil(nz0 * apix / new_apix))
    rows = max(min_rows, chunk_voxels // (depth * depth), 1)
    rows = min(rows, length)

    out = np.zeros((length, depth), dtype=np.float32)
    start = 0
    while start < length:
        n = min(rows, length - start)
        offset = (start + n // 2 - length // 2) * new_apix
        piece = helicon.apply_helical_symmetry(
            data=data,
            apix=apix,
            twist_degree=float(twist),
            rise_angstrom=float(rise),
            csym=csym,
            fraction=z_fraction,
            new_size=(n, depth, depth),
            new_apix=new_apix,
            cpu=cpu,
            z_offset=offset,
        )
        out[start : start + n] = piece.sum(axis=2)
        start += n
        if progress is not None:
            progress(start, length)

    # cut or pad across the axis, about the centre
    if width != depth:
        fitted = np.zeros((length, width), dtype=np.float32)
        src0 = max(0, depth // 2 - width // 2)
        dst0 = max(0, width // 2 - depth // 2)
        n = min(depth - src0, width - dst0)
        fitted[:, dst0 : dst0 + n] = out[:, src0 : src0 + n]
        out = fitted
    return out if vertical else np.ascontiguousarray(out.T)


def default_output_path(map_path: str | Path) -> Path:
    """Where the projection of a map is saved: beside it, or in a temporary folder
    when the job folder cannot be written."""
    import os
    import tempfile

    path = Path(map_path)
    folder = path.parent
    if not os.access(folder, os.W_OK):
        folder = Path(tempfile.gettempdir())
    return folder / f"{path.stem}_pitch_projection.mrc"


def save_projection(image: np.ndarray, path: str | Path, apix: float) -> Path:
    """Write a projection as a 2D MRC image of pixel size ``apix``."""
    import mrcfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(np.asarray(image, dtype=np.float32))
        mrc.voxel_size = float(apix)
    return path
