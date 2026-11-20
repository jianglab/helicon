from __future__ import annotations

import logging, os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

# seconds to wait for a server to respond (connect or between bytes)
_REQUEST_TIMEOUT = 60
# In the browser this is not "between bytes": pyodide-http only ever sets
# XMLHttpRequest.timeout (never a per-read one, since Shinylive's Pyodide runs
# in a worker -- _IN_WORKER in pyodide_http's own _core.py), and that is the
# TOTAL time allowed for the whole request, start to finish. A multi-ten-MB
# map or star file -- ordinary for this app -- comfortably outlives 60 s on
# a slow or congested connection without ever truly stalling, and would be
# aborted by this same deadline that a native requests.get() would have let
# ride out. Generous rather than scaled to a guessed file size, since the
# size is not known until the response headers arrive.
_BROWSER_REQUEST_TIMEOUT = 600


def _request_timeout() -> int:
    from ..webApps import deployment

    return _BROWSER_REQUEST_TIMEOUT if deployment.is_browser() else _REQUEST_TIMEOUT


__all__ = [
    "which",
    "find_relion_project_folders",
    "get_direct_url",
    "download_file_from_url",
    "get_emdb_id",
    "is_file_readable",
    "is_file_writable",
    "convert_file_path",
    "convert_dataframe_file_path",
    "check_required_columns",
]


def which(program: str, use_current_dir: int = 0) -> str | None:
    """Locate an executable in the system PATH (``which`` equivalent).

    Parameters
    ----------
    program : str
        Name or path of the executable.
    use_current_dir : int, optional
        If non-zero, prepend ``.`` to the PATH. Defaults to 0.

    Returns
    -------
    str or None
        Absolute path to the executable, or None if not found.
    """
    location = None
    if program.find(os.sep) != -1:
        file = Path(program).resolve()
        if file.exists() and os.access(file, os.X_OK):
            location = str(file)
    else:
        path = os.environ["PATH"]
        if use_current_dir:
            path = ".:%s" % (path)
        dirs = path.split(":")
        for d in dirs:
            file = Path(d) / program
            if file.exists() and os.access(file, os.X_OK):
                location = str(file.resolve())
                break
    return location


def find_relion_project_folders(
    start_folder=None, target_filename: str = "default_pipeline.star", verbose: int = 0
) -> list[Path]:
    """Find all RELION project folders containing a target filename.

    Parameters
    ----------
    start_folder : str or Path, optional
        Root directory to start the search. Defaults to home directory.
    target_filename : str, optional
        Filename to look for. Defaults to ``"default_pipeline.star"``.
    verbose : int, optional
        If non-zero, print progress. Defaults to 0.

    Returns
    -------
    list of Path
        Matching project folders.
    """
    if not (
        start_folder is not None
        and Path(start_folder).exists()
        and Path(start_folder).is_dir()
    ):
        start_folder = Path.home()
    else:
        start_folder = Path(start_folder)
    if verbose:
        logger.info(f"Searching {str(start_folder)} ...")

    project_folders = []
    for root, dirs, files in os.walk(start_folder):
        if target_filename in files:
            project_folders.append(Path(root))
            dirs.clear()
            if verbose:
                logger.info(f"{len(project_folders)}: {str(project_folders[-1])}")

    return project_folders


def get_direct_url(url: str) -> str:
    """Convert cloud storage URLs to direct download URLs.

    Supports Google Drive, Box, Dropbox, SharePoint, and OneDrive.

    Parameters
    ----------
    url : str
        Original cloud storage URL.

    Returns
    -------
    str
        Direct download URL.
    """

    if url.startswith("https://drive.google.com/file/d/"):
        hash = url.split("/")[5]
        return f"https://drive.google.com/uc?export=download&id={hash}"
    elif url.startswith("https://app.box.com/s/"):
        hash = url.split("/")[-1]
        return f"https://app.box.com/shared/static/{hash}"
    elif url.startswith("https://www.dropbox.com"):
        if url.find("dl=1") != -1:
            return url
        elif url.find("dl=0") != -1:
            return url.replace("dl=0", "dl=1")
        else:
            return url + "?dl=1"
    elif url.find("sharepoint.com") != -1 and url.find("guestaccess.aspx") != -1:
        return url.replace("guestaccess.aspx", "download.aspx")
    elif url.startswith("https://1drv.ms"):
        import base64

        data_bytes64 = base64.b64encode(bytes(url, "utf-8"))
        data_bytes64_String = (
            data_bytes64.decode("utf-8").replace("/", "_").replace("+", "-").rstrip("=")
        )
        return (
            f"https://api.onedrive.com/v1.0/shares/u!{data_bytes64_String}/root/content"
        )
    else:
        return url


def _patch_requests_for_browser() -> None:
    """Make ``requests`` work under Pyodide (no raw sockets to make a real
    connection with): patch it, via the ``pyodide-http`` package, to route
    through the browser's own ``fetch``/``XMLHttpRequest`` instead -- the same
    reasoning as :func:`helicon.webApps.deployment.url_allowed` skipping its
    own SSRF check in the browser: the request is made by the visitor's own
    browser, not a shared server. A no-op outside the browser, and safe to
    call on every :func:`_get` (``pyodide_http.patch_all()`` only patches
    once).
    """
    from ..webApps import deployment

    if not deployment.is_browser():
        return
    import pyodide_http

    pyodide_http.patch_all()


def _get(url: str, **kwargs):
    """``requests.get``; on a hosting service every redirect hop is checked too.

    A public URL that redirects to 169.254.169.254 or the server's own network
    would pass a check of the first host alone. (A name that changes its address
    between the check and the fetch is not covered.)
    """
    import requests
    from urllib.parse import urljoin

    from ..webApps import deployment

    _patch_requests_for_browser()
    if not deployment.is_cloud():
        return requests.get(url, **kwargs)
    for _ in range(5):
        if not deployment.url_allowed(url):
            raise IOError(f"ERROR: {url} is not a public URL")
        r = requests.get(url, allow_redirects=False, **kwargs)
        if not r.is_redirect:
            return r
        url = urljoin(url, r.headers.get("location", ""))
        r.close()
    raise IOError("ERROR: too many redirects")


def download_file_from_url(
    url: str, target_file_name: str | None = None, return_filename: bool = False
) -> object | str:
    """Download a file from a URL or return a local file object.

    Parameters
    ----------
    url : str
        Remote URL or local file path.
    target_file_name : str, optional
        If given, write to this file path.
    return_filename : bool, optional
        If True, return the filename instead of a file object. Only with
        ``target_file_name``.

    Returns
    -------
    file object or str
        Opened file (readable binary), or with ``return_filename`` and
        ``target_file_name`` the name of the file written. A download without
        ``target_file_name`` is a named temporary file that can be opened
        again by its ``name`` (on Windows too) while the object is alive; it
        is deleted when the object leaves a ``with`` block or is
        garbage-collected, so keep a reference until done with the name.

    Raises
    ------
    IOError
        If the download fails.
    """
    import tempfile
    import requests
    import os

    if return_filename and not target_file_name:
        raise ValueError("return_filename needs target_file_name")
    if Path(url).is_file():
        if target_file_name:
            # honour the same contract as the download branch: a caller that
            # asked for a file at target_file_name must find it there
            import shutil

            target = Path(target_file_name)
            if Path(url).resolve() != target.resolve():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(url, target)
            return str(target) if return_filename else open(target, "rb")
        return open(url, "rb")
    if target_file_name:
        # Written under a temporary name in the same directory and renamed
        # into place only when complete. The final name used to be opened
        # first and filled in place, so a reader -- another user of a shared
        # EMDB mirror, or another thread of the web app fetching the same
        # entry -- could find a half-written .map.gz and take it for a whole
        # one, and an interrupted download left a truncated file that every
        # later call trusted. A rename within one directory is atomic, so the
        # final name only ever refers to a complete file.
        import uuid

        target = Path(target_file_name)
        partial = target.with_name(
            ".%s.%d.%s.part" % (target.name, os.getpid(), uuid.uuid4().hex[:8])
        )
        try:
            with _get(url, stream=True, timeout=_request_timeout()) as r:
                r.raise_for_status()
                with open(partial, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            os.replace(partial, target)
        except requests.exceptions.RequestException:
            partial.unlink(missing_ok=True)
            logger.error("Failed to download %s", url, exc_info=True)
            raise IOError(f"ERROR: failed to download {url}")
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return str(target) if return_filename else open(target, "rb")
    suffix = "." + url.split("/")[-1]
    # Callers read the download by name (mrcfile.open(fileobj.name), ...). With
    # the default delete_on_close=True, Windows opens the file with
    # O_TEMPORARY, which forbids any second open while this object holds it:
    # every URL load failed there with PermissionError. delete_on_close=False
    # leaves it openable by name on every platform; it is still removed when
    # the object is garbage-collected or leaves a ``with`` block.
    fileobj = tempfile.NamedTemporaryFile(suffix=suffix, delete_on_close=False)
    try:
        with _get(url, stream=True, timeout=_request_timeout()) as r:
            r.raise_for_status()  # Check for request success
            for chunk in r.iter_content(chunk_size=1 << 20):
                fileobj.write(chunk)
        fileobj.flush()  # so readers that open fileobj.name see the data
        fileobj.seek(0)
        return fileobj
    except BaseException as e:
        # close and remove the partial download now, not whenever the
        # traceback holding it is freed
        fileobj.__exit__(None, None, None)
        if isinstance(e, requests.exceptions.RequestException):
            logger.error("Failed to download %s", url, exc_info=True)
            raise IOError(f"ERROR: failed to download {url}") from e
        raise


def get_emdb_id(label: str) -> str | None:
    """Extract an EMDB identifier (e.g. EMD-1234) from a string.

    Parameters
    ----------
    label : str
        Input string.

    Returns
    -------
    str or None
        The matched EMDB ID, or None if not found.
    """
    import re

    pattern = r"(?i)(EMD[-_]\d{4,5})"
    match = re.search(pattern, str(label))
    if match:
        return match.group(1)
    return None


def is_file_readable(filename: str) -> bool:
    """Check whether a file exists and is readable.

    Parameters
    ----------
    filename : str
        Path to the file.

    Returns
    -------
    bool
        True if the file exists and is readable, False otherwise.
    """
    if not Path(filename).exists():
        return False
    if Path(filename).is_file():
        return os.access(filename, os.R_OK)
    else:
        return False


def is_file_writable(filename: str) -> bool:
    """Check whether a file (or its parent directory) is writable.

    Parameters
    ----------
    filename : str
        Path to check.

    Returns
    -------
    bool
        True if the file or its parent directory is writable.
    """
    if Path(filename).exists():
        if Path(filename).is_file():
            return os.access(filename, os.W_OK)
        else:
            return False
    pdir = Path(filename).parent
    if not str(pdir):
        pdir = Path(".")
    return os.access(pdir, os.W_OK)


_PATH_FORMATS = "current absolute abs real relative rel shortest".split()


def _lexical_absolute(path: Path) -> Path:
    """``path`` made absolute and with ``.`` and ``..`` folded away, symlinks left alone.

    What ``os.path.abspath`` does, which ``Path.resolve()`` does not: it follows no
    symlink, so a path that goes through a link keeps the link's name.

    Parameters
    ----------
    path : pathlib.Path

    Returns
    -------
    pathlib.Path
    """
    parts = []
    for part in path.absolute().parts[1:]:
        if part == "..":
            if parts:
                parts.pop()
        elif part != ".":
            parts.append(part)
    return Path(path.absolute().anchor, *parts)


def convert_file_path(
    filenames, to: str = "current", relpath_start: str = "."
) -> pd.Series:
    """Convert pandas Series of file paths between absolute, relative, and shortest forms.

    Parameters
    ----------
    filenames : pd.Series
        Series of file paths.
    to : str, optional
        Target format: "current", "absolute"/"abs" (symlinks kept),
        "real" (symlinks followed), "relative"/"rel", or "shortest". Defaults to
        "current" (no-op).
    relpath_start : str, optional
        Base path for relative conversion.

    Returns
    -------
    pd.Series
        Converted file paths.

    Raises
    ------
    ValueError
        For a ``to`` that is not one of the formats above.
    TypeError
        If ``filenames`` is not a Series.
    """
    import pandas as pd

    if to not in _PATH_FORMATS:
        raise ValueError(f"unknown path format {to!r}; choose from {_PATH_FORMATS}")
    if to == "current":
        return filenames
    if not isinstance(filenames, pd.Series):
        raise TypeError(f"filenames must be a pandas Series, not {type(filenames)}")
    names = filenames.unique()
    mapping = {}

    for name in names:
        p = Path(name)
        p_abs = p.resolve()
        if to == "real":
            name2 = p_abs.as_posix()
        elif to in ["absolute", "abs"]:
            name2 = _lexical_absolute(p).as_posix()
        else:
            try:
                name2_rel = p_abs.relative_to(relpath_start).as_posix()
            except ValueError:
                name2_rel = os.path.relpath(p_abs, relpath_start)
            if to in ["relative", "rel"]:
                name2 = name2_rel
            elif to == "shortest":
                if len(p_abs.as_posix()) < len(name2_rel):
                    name2 = p_abs.as_posix()
                else:
                    name2 = name2_rel
        if not (Path(name2).exists() or (Path(relpath_start) / Path(name2)).exists()):
            name2 = name
        mapping[name] = name2
    ret = filenames.map(mapping)
    return ret


def convert_dataframe_file_path(
    df, attr: str, to: str = "current", relpath_start: str = "."
) -> pd.Series:
    """Convert file paths in a DataFrame column, preserving stack indices.

    Handles cryoSPARC-style ``"stack_index@filename"`` format.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the column.
    attr : str
        Column name with file paths.
    to : str, optional
        Target path format (see :func:`convert_file_path`).
    relpath_start : str, optional
        Base path for relative conversion.

    Returns
    -------
    pd.Series
        Converted file paths, with stack indices re-attached.
    """
    if to == "current":
        return df[attr]
    if df[attr].iloc[0].find("@") != -1:
        tmp = df[attr].str.split("@", expand=True)
        indices, filenames = tmp.loc[:, 0], tmp.loc[:, 1]
        filenames = convert_file_path(filenames, to, relpath_start)
        ret = indices + "@" + filenames
    else:
        ret = convert_file_path(df[attr], to, relpath_start)
    return ret


def check_required_columns(data, required_cols: list | None = None) -> None:
    """Check that required columns exist in a cryoSPARC Dataset or DataFrame.

    Parameters
    ----------
    data : Dataset or DataFrame
        Data object to check.
    required_cols : list of str
        Column names that must be present.

    Raises
    ------
    ValueError
        If any required columns are missing.
    """
    from cryosparc.dataset import Dataset

    if isinstance(data, Dataset):
        cols = data.fields()
    else:
        cols = data.columns
    missing_cols = [c for c in required_cols if c not in cols]
    if missing_cols:
        msg = f"required columns {' '.join(missing_cols)} are unavailable. Available columns are {' '.join(cols)}"
        logger.error(msg)
        raise ValueError(msg)
