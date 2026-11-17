"""In a browser-side (Shinylive) copy, the "server" input mode is a local folder.

There are no server files there, so the "server" input source is offered as the folder
of the visitor's computer they give the page: the same path field, the same file dialog
(confined to the folders given), the same loaders. The dialog's button that adds a folder
is all it shows beyond what it shows on a server -- one for all the path fields of a tab,
as every dialog lists every folder given -- and a tab changes nothing but to ask whether
it can read files by a path (``deployment.has_server_files``).
"""

import pytest

from _ui import page

import helicon
from helicon.webApps import deployment, local_folder


@pytest.fixture
def in_the_browser(monkeypatch):
    monkeypatch.delenv(deployment._OVERRIDE, raising=False)
    monkeypatch.setattr(deployment, "is_browser", lambda: True)


@pytest.fixture
def on_a_server(monkeypatch):
    monkeypatch.setenv(deployment._OVERRIDE, "local")


@pytest.fixture
def on_a_host(monkeypatch):
    monkeypatch.setenv(deployment._OVERRIDE, "cloud")


class TestHasServerFiles:
    def test_a_local_run_has_them(self, on_a_server):
        assert deployment.has_server_files()

    def test_a_browser_side_copy_has_what_the_visitor_gave_it(self, in_the_browser):
        assert deployment.is_cloud()
        assert deployment.has_server_files()

    def test_a_hosting_service_has_none(self, on_a_host):
        assert not deployment.has_server_files()

    def test_the_loaders_are_not_refused_in_a_browser_but_are_on_a_host(
        self, monkeypatch, in_the_browser
    ):
        shown = []
        monkeypatch.setattr("shiny.ui.modal_show", lambda *a, **k: shown.append(a))
        assert not deployment.refuse_server_mode()
        assert not shown
        monkeypatch.setattr(deployment, "is_browser", lambda: False)
        monkeypatch.setenv(deployment._OVERRIDE, "cloud")
        assert deployment.refuse_server_mode()
        assert shown


class TestSourceModes:
    def test_server_is_the_local_folder_in_a_browser(self, in_the_browser):
        modes = helicon.shiny.source_modes(deployment.is_cloud())
        assert list(modes) == ["server", "upload", "url"]
        assert local_folder.LABEL in str(modes["server"])

    def test_server_is_server_on_a_server(self, on_a_server):
        modes = helicon.shiny.source_modes(deployment.is_cloud())
        assert list(modes) == ["server", "upload", "url"]
        assert "server" in str(modes["server"])
        assert local_folder.LABEL not in str(modes["server"])

    def test_no_server_on_a_host(self, on_a_host):
        assert list(helicon.shiny.source_modes(deployment.is_cloud())) == [
            "upload",
            "url",
        ]


def _choose_buttons(tab):
    return tab.root.find_all(
        lambda n: n.tag == "button" and "helicon-local-folder" in n.classes()
    )


def _server_labels(tab):
    """What each "server" choice of the page's radio groups is called."""
    return [
        n.parent.text()
        for n in tab.root.walk()
        if n.tag == "input" and n.attrs.get("type") == "radio"
        if n.attrs.get("value") == "server"
    ]


def _tab_ui(module, name):
    import importlib

    return getattr(importlib.import_module(f"helicon.webApps.tabs.{module}"), name)


# tab -> (module, UI function, fields that take a path and are on the page at the start)
TABS = {
    "WhereIsMyClass": ("where_is_my_class_tab", "where_is_my_class_tab_ui", 1),
    "HelicalPitch": ("helical_pitch_tab", "helical_pitch_tab_ui", 2),
    "AbInitio3D": ("abinitio3d_ui", "abinitio3d_tab_ui", 2),
    "HI3D": ("hi3d_tab", "hi3d_tab_ui", 1),
    # drawn when their input mode is chosen: only the radio is on the page at the start
    "HelicalProjection": ("helical_projection_tab", "helical_projection_tab_ui", 0),
    "Denovo3D": ("denovo3d_ui", "denovo3d_tab_ui", 0),
    "HILL": ("hill_ui", "hill_tab_ui", 0),
}


@pytest.mark.parametrize("name", TABS)
class TestEveryTabWithFiles:
    def test_the_server_choice_is_called_the_local_folder_in_a_browser(
        self, name, in_the_browser
    ):
        module, function, _ = TABS[name]
        labels = _server_labels(page(_tab_ui(module, function)))
        assert labels and all(label == local_folder.LABEL for label in labels)

    def test_the_path_fields_have_no_button_of_their_own(self, name, in_the_browser):
        # a folder is added in the file dialog, once for all the path fields
        module, function, fields = TABS[name]
        tab = page(_tab_ui(module, function))
        rows = tab.root.find_all(lambda n: "hfp-field" in n.classes())
        assert len(rows) == fields
        assert not _choose_buttons(tab)

    def test_a_server_shows_none_of_it(self, name, on_a_server):
        module, function, _ = TABS[name]
        tab = page(_tab_ui(module, function))
        assert not _choose_buttons(tab)
        assert all(label == "server" for label in _server_labels(tab))

    def test_a_host_offers_no_server_choice(self, name, on_a_host):
        module, function, _ = TABS[name]
        tab = page(_tab_ui(module, function))
        assert not _choose_buttons(tab)
        assert not _server_labels(tab)


class TestNames:
    """Where a folder chosen is attached, from the name the browser gives it."""

    def test_a_folder_keeps_its_name(self):
        assert local_folder.mount_name("Class2D") == "Class2D"
        assert not local_folder.is_drive_root("Class2D")

    def test_the_root_of_a_drive_is_called_drive(self):
        # the browser names D:\ after the last part of its path: "\"
        assert local_folder.is_drive_root("\\")
        assert local_folder.mount_name("\\") == local_folder.DRIVE

    def test_no_name_or_a_dot_is_a_folder(self):
        for name in ("", None, ".", ".."):
            assert local_folder.mount_name(name) == "folder"
            assert not local_folder.is_drive_root(name)

    def test_from_what_the_script_returns(self):
        attached = local_folder.Attached.from_js(
            "data",
            {
                "files": 3,
                "skipped": ["locked/"],
                "tooMany": False,
                "rootError": None,
                "mountpoint": "/local/data-2",
                "reused": False,
            },
        )
        assert attached.folder == local_folder.Path("/local/data-2")
        assert attached.files == 3 and attached.skipped == ["locked/"]

    def test_a_folder_not_attached_has_no_place(self):
        attached = local_folder.Attached.from_js(
            "data", {"files": 0, "tooMany": True, "mountpoint": None}
        )
        assert attached.folder is None and attached.too_many


def _attached(name="data", folder="/local/data", **kw):
    return local_folder.Attached(
        name=name, folder=None if folder is None else local_folder.Path(folder), **kw
    )


def _kinds(attached):
    return [kind for _, kind in local_folder.messages(attached)]


def _text(attached):
    return " ".join(text for text, _ in local_folder.messages(attached))


class TestMessages:
    """What the visitor is told about the folder they chose."""

    def test_a_plain_folder(self):
        attached = _attached(files=12)
        assert _kinds(attached) == ["message"]
        assert "12 files" in _text(attached) and "/local/data" in _text(attached)

    def test_a_folder_chosen_through_a_link_cannot_be_read(self):
        attached = _attached(folder=None, root_error="NotFoundError")
        assert _kinds(attached) == ["error"]
        text = _text(attached)
        assert "link" in text and "points to" in text

    def test_another_refusal_is_named(self):
        attached = _attached(folder=None, root_error="NotAllowedError")
        assert _kinds(attached) == ["error"]
        assert "NotAllowedError" in _text(attached)

    def test_too_many_files_is_refused_with_advice(self):
        attached = _attached(folder=None, too_many=True)
        assert _kinds(attached) == ["error"]
        assert f"{local_folder.MAX_FILES:,}" in _text(attached)
        assert "smaller folder" in _text(attached)

    def test_a_whole_drive_with_too_many_files(self):
        attached = _attached(name="\\", folder=None, too_many=True)
        assert _text(attached).startswith("The drive has more than")
        assert "project folder on it" in _text(attached)

    def test_the_root_of_a_drive_is_warned_about(self):
        attached = _attached(
            name="\\",
            folder="/local/drive",
            files=40,
            skipped=["System Volume Information/", "$RECYCLE.BIN/S-1-5-18/"],
        )
        assert _kinds(attached) == ["message", "warning", "warning"]
        text = _text(attached)
        assert "root of a drive" in text and "/local/drive" in text
        assert "2 items" in text and "System Volume Information/" in text

    def test_a_second_folder_of_the_same_name_is_put_beside_the_first(self):
        attached = _attached(folder="/local/data-2", files=1)
        assert _kinds(attached) == ["message", "warning"]
        text = _text(attached)
        assert "Another folder named data" in text and "/local/data-2" in text

    def test_the_same_folder_again_is_no_news(self):
        attached = _attached(folder="/local/data", files=1, reused=True)
        assert _kinds(attached) == ["message"]

    def test_a_long_list_of_what_was_left_out_is_cut(self):
        attached = _attached(files=1, skipped=[f"d{i}/" for i in range(9)])
        text = _text(attached)
        assert "9 items" in text and "d4/" in text and "and 4 more" in text
        assert "d5/" not in text


# Folders and files as Chrome hands them to the page, in plain JavaScript: a
# folder whose listing fails throws the error named by `fail`, as Chrome does
# for a folder chosen through a link (NotFoundError) or a system folder.
_FAKES_JS = """
const dir = (name, children, fail) => ({
  kind: "directory", name,
  async *entries() {
    if (fail) throw new DOMException("cannot list", fail);
    for (const c of children) yield [c.name, c];
  },
  async isSameEntry(other) { return other === this; },
});
const file = (name, fail) => ({
  kind: "file", name,
  async getFile() {
    if (fail) throw new DOMException("in use", fail);
    return new File(["x"], name);
  },
});
"""


def _walk(page, tree, limit=100):
    page.set_content("<html><body></body></html>")
    return page.evaluate(
        f"""async () => {{
          {_FAKES_JS}
          const r = await ({local_folder._WALK_JS})({tree}, {limit});
          return {{names: r.blobs.map(b => b.name), skipped: r.skipped,
                   tooMany: r.tooMany, rootError: r.rootError}};
        }}"""
    )


class TestTheWalk:
    """The listing of a folder chosen, run in a real browser on fake folders."""

    def test_every_file_is_listed_with_its_path(self, page):
        r = _walk(page, 'dir("p", [file("a.star"), dir("J1", [file("b.cs")])])')
        assert r["names"] == ["a.star", "J1/b.cs"]
        assert r["skipped"] == [] and not r["tooMany"] and r["rootError"] is None

    def test_a_folder_that_cannot_be_read_is_left_out_not_fatal(self, page):
        r = _walk(
            page,
            'dir("\\\\", [dir("System Volume Information", [], "NotAllowedError"),'
            ' dir("proj", [file("x.mrcs")]), file("pagefile.sys", "NotReadableError")])',
        )
        assert r["names"] == ["proj/x.mrcs"]
        assert r["skipped"] == ["System Volume Information/", "pagefile.sys"]
        assert r["rootError"] is None

    def test_the_folder_itself_unreadable_is_a_root_error(self, page):
        r = _walk(page, 'dir("link", [file("a")], "NotFoundError")')
        assert r["rootError"] == "NotFoundError" and r["names"] == []

    def test_listing_stops_at_the_limit(self, page):
        r = _walk(
            page,
            'dir("d", [file("1"), dir("s", [file("2"), file("3")]), file("4")])',
            2,
        )
        assert r["tooMany"] and r["names"] == ["1", "s/2"]


class TestWhereAFolderGoes:
    def _place(self, page):
        page.set_content("<html><body></body></html>")
        return page.evaluate(
            f"""async () => {{
              {_FAKES_JS}
              const place = {local_folder._MOUNTPOINT_JS};
              const attached = new Map();
              const a = dir("data", []), b = dir("data", []), c = dir("data", []);
              const out = [];
              for (const h of [a, b, a, c]) {{
                const w = await place(attached, h, "/local/data");
                attached.set(w.mountpoint, h);
                out.push([w.mountpoint, w.reused]);
              }}
              return out;
            }}"""
        )

    def test_same_names_side_by_side_and_the_same_folder_in_place(self, page):
        assert self._place(page) == [
            ["/local/data", False],
            ["/local/data-2", False],
            ["/local/data", True],
            ["/local/data-3", False],
        ]


class TestThePathFieldOfADynamicInput:
    """HelicalProjection, Denovo3D and HILL draw their path field when the input mode
    is chosen: it is the same as on a server, its dialog adds the folders."""

    def _field(self):
        from shiny import ui

        return helicon.shiny.file_picker_field(
            ui.input_text("path", "A file"), "browse"
        )

    def test_in_a_browser(self, in_the_browser):
        import htmltools

        from _ui import Page

        html = htmltools.TagList(self._field()).render()["html"]
        tab = Page(html)
        assert len(tab.root.find_all(lambda n: "hfp-field" in n.classes())) == 1
        assert not _choose_buttons(tab)

    def test_on_a_server(self, on_a_server):
        import htmltools

        from _ui import Page

        html = htmltools.TagList(self._field()).render()["html"]
        assert not _choose_buttons(Page(html))
