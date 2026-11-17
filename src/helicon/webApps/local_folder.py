"""A folder of the visitor's own computer, in a browser-side (Shinylive) copy.

There Python runs in the browser and cannot see the disk, so the "server"
input mode has nothing to list. This gives it something to list: a button of
the file dialog asks the browser for a folder (the File System Access API: Chrome and Edge), and
the folder is attached under :data:`ROOT` for Python to read like any other --
read-only, in place (a file is read when it is opened, not copied when the
folder is attached), and for as long as the page stays open.

The "server" input mode is then the local folder: :func:`helicon.shiny.source_modes`
offers it under the name :data:`LABEL`, and :func:`helicon.shiny.file_picker_fill`
runs the dialog confined to :data:`ROOT`, with the button that adds a folder
(:func:`choose_button`) in it. Every dialog of a page lists every folder added,
so one button serves all the path fields of an app, and a path field looks as
it does on a server. A tab changes nothing but to ask
:func:`helicon.webApps.deployment.has_server_files` where it asked whether it
ran on a hosting service.

The page keeps the folder's handle in IndexedDB for the worker Python runs in
to pick up: a handle cannot be sent as an input value.

What the browser does not allow, and the page can only explain (Chrome's File
System Access API):

- It does not follow links (symbolic links, and junctions on Windows). A
  folder chosen through a link cannot be listed, and the links in a folder are
  left out of it: the visitor is told to choose the folder a link points to.
- It refuses folders that hold system files (``C:\\``, ``/``, the home
  folder itself) in its own dialog. The root of another drive (``D:\\``) is
  given, but its system folders cannot be read: what cannot be read is left
  out and named, and the folder is attached as ``drive``, as the browser gives
  no drive letter.

Every file is listed when the folder is attached, so a folder of more than
:data:`MAX_FILES` files (a whole drive, say) is refused rather than read for
minutes. Two different folders of the same name are attached side by side
(``data``, ``data-2``); choosing the same folder again reads it afresh, at the
same place.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from . import deployment

logger = logging.getLogger(__name__)

# What the "server" input mode is called to a visitor of a browser-side copy.
LABEL = "local folder"
# Where the folders chosen are attached, each under its own name.
ROOT = "/local"
# The most files a folder chosen may have: listing a file takes the browser a
# fraction of a millisecond, and the page shows nothing while it lists.
MAX_FILES = 200_000
# What the root of a drive is attached as: the browser calls it "\".
DRIVE = "drive"

_DB = "helicon-local-folders"

_PAGE_JS = (
    """
window.heliconChooseLocalFolder = async function (inputId) {
  if (!window.showDirectoryPicker) {
    alert("This browser cannot give a page access to a local folder. " +
          "Use Chrome or Edge, or give the file by its URL.");
    return;
  }
  let handle;
  try {
    handle = await window.showDirectoryPicker({mode: "read"});
  } catch (e) {
    return;  // the dialog was closed
  }
  const key = handle.name + "-" + Date.now();
  const db = await new Promise((resolve, reject) => {
    const r = indexedDB.open("%s", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("handles");
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
  await new Promise((resolve, reject) => {
    const t = db.transaction("handles", "readwrite");
    t.objectStore("handles").put(handle, key);
    t.oncomplete = resolve;
    t.onerror = () => reject(t.error);
  });
  db.close();
  Shiny.setInputValue(inputId, {key: key, name: handle.name}, {priority: "event"});
};
"""
    % _DB
)

# Every file of a folder, as a File (a reference: no content is read).
# -> {blobs, skipped, tooMany, rootError}: what could not be read is skipped
# (a folder's path ends with "/"), and nothing more is listed after `limit`
# files. rootError is the name of the error the folder itself gave when
# listed ("NotFoundError" for a link), and then nothing else is set.
_WALK_JS = """
(async (handle, limit) => {
  const blobs = [], skipped = [];
  let tooMany = false, rootError = null;
  async function walk(dir, prefix) {
    try {
      for await (const [name, entry] of dir.entries()) {
        if (entry.kind === "file") {
          if (blobs.length >= limit) { tooMany = true; return false; }
          try {
            blobs.push({name: prefix + name, data: await entry.getFile()});
          } catch (e) {
            skipped.push(prefix + name);
          }
        } else if (!(await walk(entry, prefix + name + "/"))) {
          return false;
        }
      }
    } catch (e) {
      if (!prefix) { rootError = (e && e.name) || "Error"; return false; }
      skipped.push(prefix);
    }
    return true;
  }
  await walk(handle, "");
  return {blobs, skipped, tooMany, rootError};
})
"""

# Where a folder is attached -> {mountpoint, reused}: where the same folder was
# attached before, else at `base`, or `base-2`, `base-3` ... if another folder
# of the same name is there. `attached` maps mount points to handles.
_MOUNTPOINT_JS = """
(async (attached, handle, base) => {
  for (const [mountpoint, other] of attached) {
    try {
      if (await other.isSameEntry(handle)) return {mountpoint, reused: true};
    } catch (e) {}
  }
  let mountpoint = base;
  for (let n = 2; attached.has(mountpoint); n++) mountpoint = base + "-" + n;
  return {mountpoint, reused: false};
})
"""

# Run in the worker: every file of the folder becomes a File in a WORKERFS
# mount, which reads a file's bytes when asked. A folder that cannot be read
# leaves what is attached as it was.
_ATTACH_JS = """
(async (FS, key, base, limit) => {
  const walkFolder = %s;
  const mountpointFor = %s;
  const db = await new Promise((resolve, reject) => {
    const r = indexedDB.open("%s", 1);
    r.onupgradeneeded = () => r.result.createObjectStore("handles");
    r.onsuccess = () => resolve(r.result);
    r.onerror = () => reject(r.error);
  });
  const handle = await new Promise((resolve, reject) => {
    const t = db.transaction("handles", "readwrite");
    const r = t.objectStore("handles").get(key);
    r.onsuccess = () => { t.objectStore("handles").delete(key); resolve(r.result); };
    r.onerror = () => reject(r.error);
  });
  db.close();
  if (!handle) throw new Error("the folder chosen was not found");
  const found = await walkFolder(handle, limit);
  const result = {
    files: found.blobs.length, skipped: found.skipped,
    tooMany: found.tooMany, rootError: found.rootError,
    mountpoint: null, reused: false,
  };
  if (found.tooMany || found.rootError) return result;
  const attached = (self.heliconLocalFolders ??= new Map());
  const where = await mountpointFor(attached, handle, base);
  try { FS.unmount(where.mountpoint); } catch (e) {}
  FS.mkdirTree(where.mountpoint);
  FS.mount(FS.filesystems.WORKERFS, {blobs: found.blobs}, where.mountpoint);
  attached.set(where.mountpoint, handle);
  return Object.assign(result, where);
})
""" % (
    _WALK_JS.strip(),
    _MOUNTPOINT_JS.strip(),
    _DB,
)


def available() -> bool:
    """Whether a local folder can be offered: only in a browser-side copy.

    Returns
    -------
    bool
    """
    return deployment.is_browser()


def choose_button(id, label="Add local folder…"):
    """The button that asks the browser for a folder.

    Its input (``input[id]``) is set to ``{"key", "name"}`` each time a folder
    is chosen; :func:`local_folder_server` attaches it.

    Parameters
    ----------
    id : str
        The input id, within the calling module.
    label : str, optional

    Returns
    -------
    htmltools.TagList
    """
    from shiny import ui
    from shiny.module import resolve_id

    return ui.TagList(
        ui.tags.script(_PAGE_JS),
        ui.tags.button(
            label,
            type="button",
            class_="btn btn-sm btn-outline-primary helicon-local-folder",
            onclick=f"heliconChooseLocalFolder('{resolve_id(id)}')",
            title="Let this page read a folder of your computer, e.g. a RELION "
            "or cryoSPARC project. Nothing is uploaded. The browser does not "
            "follow links (symbolic links, junctions): choose the folder a link "
            "points to.",
        ),
    )


def is_drive_root(name):
    """Whether the browser's name of a folder chosen is that of a drive's root.

    The browser names a folder after the last part of its path, which for
    ``D:\\`` is ``\\``.

    Parameters
    ----------
    name : str

    Returns
    -------
    bool
    """
    name = str(name or "")
    return bool(name) and not name.strip("/\\")


def mount_name(name):
    """The name a folder chosen is attached under, in :data:`ROOT`.

    Parameters
    ----------
    name : str
        The browser's name of the folder.

    Returns
    -------
    str
        :data:`DRIVE` for the root of a drive, ``folder`` for no name.
    """
    if is_drive_root(name):
        return DRIVE
    name = str(name or "").replace("/", "_").replace("\\", "_").strip()
    return name if name not in ("", ".", "..") else "folder"


@dataclass
class Attached:
    """What became of a folder chosen (see :func:`attach`).

    Attributes
    ----------
    name : str
        The browser's name of the folder.
    folder : Path or None
        Where it is attached; None if it was not.
    files : int
        How many files were listed.
    skipped : list of str
        What in it could not be read and was left out, relative to it; a
        folder ends with ``/``.
    too_many : bool
        It has more than :data:`MAX_FILES` files, and was not attached.
    root_error : str or None
        The error the folder itself gave when listed (``NotFoundError`` for a
        folder chosen through a link), and it was not attached.
    reused : bool
        It is the folder attached there before, read afresh.
    """

    name: str
    folder: Path | None = None
    files: int = 0
    skipped: list = None
    too_many: bool = False
    root_error: str | None = None
    reused: bool = False

    def __post_init__(self):
        self.skipped = list(self.skipped or [])

    @classmethod
    def from_js(cls, name, result):
        """From what the attaching script returns (a dict).

        Parameters
        ----------
        name : str
        result : dict

        Returns
        -------
        Attached
        """
        mountpoint = result.get("mountpoint")
        return cls(
            name=str(name),
            folder=Path(mountpoint) if mountpoint else None,
            files=int(result.get("files") or 0),
            skipped=[str(s) for s in (result.get("skipped") or [])],
            too_many=bool(result.get("tooMany")),
            root_error=result.get("rootError") or None,
            reused=bool(result.get("reused")),
        )


async def attach(key, name):
    """Attach the folder the page stored under ``key`` in :data:`ROOT`.

    Parameters
    ----------
    key : str
        The key the page stored the folder's handle under.
    name : str
        The folder's name, as the browser gives it.

    Returns
    -------
    Attached
    """
    import pyodide_js
    from pyodide.code import run_js

    base = f"{ROOT}/{mount_name(name)}"
    result = await run_js(_ATTACH_JS)(pyodide_js.FS, str(key), base, MAX_FILES)
    if hasattr(result, "to_py"):
        result = result.to_py()
    return Attached.from_js(name, dict(result))


def _listed(paths, most=5):
    """``a, b, c and 4 more``."""
    shown = ", ".join(paths[:most])
    return shown if len(paths) <= most else f"{shown} and {len(paths) - most} more"


def messages(attached):
    """What to tell the visitor about a folder chosen.

    Parameters
    ----------
    attached : Attached

    Returns
    -------
    list of (str, str)
        ``(text, type)`` pairs for ``ui.notification_show``, the outcome first.
    """
    drive = is_drive_root(attached.name)
    label = "the drive" if drive else attached.name
    # at the start of a sentence
    first = "The drive" if drive else attached.name
    at = attached.folder.as_posix() if attached.folder is not None else ""
    smaller = (
        "Choose the project folder on it rather than the whole drive."
        if drive
        else "Choose a smaller folder, e.g. the project folder itself."
    )
    if attached.root_error == "NotFoundError":
        return [
            (
                f"Could not read {label}. The browser does not follow links "
                "(symbolic links, and junctions on Windows), so a folder chosen "
                "through a link cannot be read: choose the folder the link points "
                "to. Or the folder was moved or deleted after it was chosen.",
                "error",
            )
        ]
    if attached.root_error:
        return [
            (
                f"The browser did not let the page read {label} "
                f"({attached.root_error}). Choose another folder.",
                "error",
            )
        ]
    if attached.too_many:
        return [
            (
                f"{first} has more than {MAX_FILES:,} files, too many to read in "
                f"the browser: it was not opened. {smaller}",
                "error",
            )
        ]
    n = attached.files
    out = [
        (
            f"{first}: {n} file{'' if n == 1 else 's'}, at {at}. "
            "Browse for a file in it. Links in it (symbolic links, junctions) "
            "are not followed by the browser.",
            "message",
        )
    ]
    if drive:
        out.append(
            (
                "You chose the root of a drive: the browser does not say which, so "
                f"it is at {at}. Its system folders cannot be read, "
                f"and reading a whole drive is slow. {smaller}",
                "warning",
            )
        )
    elif not attached.reused and attached.folder.name != mount_name(attached.name):
        out.append(
            (
                f"Another folder named {attached.name} is open already, at "
                f"{(attached.folder.parent / mount_name(attached.name)).as_posix()}: "
                f"this one is at {at}.",
                "warning",
            )
        )
    if attached.skipped:
        k = len(attached.skipped)
        out.append(
            (
                f"{k} item{'' if k == 1 else 's'} of {label} could not be read and "
                f"{'was' if k == 1 else 'were'} left out (no permission, or in use): "
                f"{_listed(attached.skipped)}.",
                "warning",
            )
        )
    return out


def local_folder_server(input, id, on_attach=None):
    """Attach each folder chosen with :func:`choose_button` of the same id.

    Call it in the server function of the module the button is in.

    Parameters
    ----------
    input : shiny.Inputs
        The calling module's inputs.
    id : str
        The button's input id.
    on_attach : callable, optional
        ``on_attach(folder)``, with the Path of each folder attached.

    Returns
    -------
    reactive.Value
        The folder attached last (a Path), None before the first.
    """
    from shiny import reactive, ui

    folder = reactive.value(None)

    @reactive.effect
    @reactive.event(input[id])
    async def _attach_chosen_folder():
        chosen = input[id]()
        if not isinstance(chosen, dict) or not chosen.get("key"):
            return
        name = str(chosen.get("name") or "folder")
        label = "the drive" if is_drive_root(name) else f"the folder {name}"
        note = f"helicon_local_folder_{id}"
        ui.notification_show(
            f"Reading {label} … (a large folder takes a while)",
            id=note,
            duration=None,
            close_button=False,
        )
        try:
            attached = await attach(chosen["key"], name)
        except Exception as e:
            logger.warning("Could not attach the folder %s", name, exc_info=True)
            ui.notification_show(
                f"Could not read {label}: {e}", type="warning", duration=10
            )
            return
        finally:
            ui.notification_remove(note)
        for text, kind in messages(attached):
            ui.notification_show(
                text, type=kind, duration=8 if kind == "message" else 20
            )
        if attached.folder is not None:
            folder.set(attached.folder)
            if on_attach is not None:
                on_attach(attached.folder)

    return folder
