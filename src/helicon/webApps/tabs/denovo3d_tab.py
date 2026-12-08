"""denovo3D tab — de novo 3D reconstruction from a single 2D image.

Ported from src/helicon/webApps/denovo3D/app.py (Shiny Express) into the
consolidated Helicon Lab Shiny module pattern.

Uses ``helicon.shiny.image_gallery`` (plain function, called with the
module's own session-namespaced ids) instead of an Express module, plus
``pio.to_html`` + ``render.ui`` instead of ``render_plotly``, and
``input_action_button`` instead of ``input_task_button``.
"""

import asyncio
import itertools
import logging
import mrcfile
import pathlib
import random
import tempfile
import traceback
import numpy as np

import helicon
from shiny import reactive, render, req, ui, module
from shiny.types import SilentException

from .. import deployment, map_viewers

from helicon.lib import stitch
from ..lib import denovo3d_joint, denovo3d_pipeline, pools
from ..lib import helix_transform
from ..lib.helix_transform import (
    estimate_helix_rotation_center_diameter as _estimate_helix_rotation_center_diameter,
    refine_helix_rotation_center as _refine_helix_rotation_center,
)
from ..lib.helical_projection_utils import (
    _combine_images_for_display,
    _image_stitching_x_positions,
)

logger = logging.getLogger(__name__)

# ── Multi-image workflows ───────────────────────────────────────────────
# Selecting several images offers two mutually exclusive routes, and they use
# separate transform chains, which is why only one set of controls is shown at
# a time. Stitching is a pre-step that turns N images into 1 (per-image
# rotation/shift, then compositing, and the result then feeds the normal
# single-image path). The joint search keeps the N images and applies one
# common threshold/rotation/crop to all of them, solving each and combining the
# score curves.
MODE_JOINT = "Joint parameter search"
# The projection-matching route, kept beside the curve-averaging one rather
# than replacing it. The two agree on every set measured so far -- 1.20, 1.25
# and 1.20 on two ten-class sets and all 33 of EMPIAR-10940 -- so there is no
# evidence for promoting this one over the method that is already validated;
# what it adds is a roughly doubled margin on the full set, placements that
# settle, and a composite you can look at. Leaving both in place means the
# agreement stays checkable on the user's own data instead of being asserted.
MODE_PROJMATCH = "Joint search by projection matching"
MODE_STITCH = "Stitch manually"
MODE_AUTOSTITCH = "Stitch automatically"


from .denovo3d_bookmark import _urls, _url_key  # noqa: E402,F401

from .denovo3d_bookmark import BOOKMARK_DEFAULTS  # noqa: E402
from .. import auto_method_ui  # noqa: E402

from .denovo3d_ui import (  # noqa: E402,F401 (moved to denovo3d_ui; also what callers and tests take from here)
    CLICK_HINT,
    _CLICK_TO_INPUT,
    _fig_to_html,
    _scores_figure,
    denovo3d_tab_ui,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _picked_pair(payload):
    """The ``(twist, rise)`` of a click on a candidate, or None if it is not one.

    The payload comes from the browser, so it is checked: both numbers finite,
    the rise positive and the twist within half a turn.
    """
    try:
        twist, rise = float(payload["twist"]), float(payload["rise"])
    except (TypeError, KeyError, ValueError):
        return None
    if not (np.isfinite(twist) and np.isfinite(rise)):
        return None
    if rise <= 0 or abs(twist) > 180:
        return None
    return twist, rise


def _display_key(param_tuple):
    """Identify one solved (image, twist, rise) combination.

    ``param_tuple`` is the third element of a solver result, laid out as
    ``(data, imageFile, imageIndex, apix3d, apix2d, twist, rise, ...)``. The
    twist and rise are rounded because they travel through the task tuple and
    back, and only exact equality would otherwise match.
    """
    return (
        round(float(param_tuple[5]), 6),
        round(float(param_tuple[6]), 6),
        param_tuple[2],
    )


def _display_redraw_plan(tasks, results, ranked, top_n, display_model):
    """Work out which tasks to re-solve so the displayed pictures come from
    ``display_model``, and where each answer belongs.

    Only the pairs that will actually be shown are re-solved -- the top ``top_n``
    ranked twist/rise pairs, across every image -- because a search may have
    scored hundreds of pairs and the rest are never drawn.

    Parameters
    ----------
    tasks : list of tuple
        The positional argument tuples that were handed to
        ``denovo3d_pipeline.process_one_task``. Index 4 is imageIndex, 5 twist,
        6 rise, and -3 the algorithm dict.
    results, ranked : list
        The raw results and their ranking, as ``(score, return_data, params)``.
    top_n : int
        How many ranked pairs are displayed; ``<= 0`` means all of them.
    display_model : str
        Solver to draw with.

    Returns
    -------
    redo : list of tuple
        Task tuples with the algorithm's model replaced, for the shown pairs.
    slot : dict
        ``_display_key`` -> index into ``results``, so a finished re-solve can
        be put back in the right place.
    """
    if top_n <= 0:
        top_n = len(ranked)
    wanted = {_display_key(r[2])[:2] for r in ranked[:top_n]}
    slot = {_display_key(r[2]): i for i, r in enumerate(results)}
    redo = []
    for task in tasks:
        key = (round(float(task[5]), 6), round(float(task[6]), 6), task[4])
        if key[:2] in wanted and key in slot:
            t = list(task)
            algo = dict(t[-3], model=display_model)
            algo.pop("score_only", None)
            t[-3] = algo
            redo.append(tuple(t))
    return redo, slot


def _denovo3d_logger():
    """The tab's log, under whichever cache root helicon resolved.

    Not ``~/.cache/helicon`` spelled out, which is only one of the four places
    ``setup_cache_dir`` may choose: it also honours HELICON_CACHE_DIR and
    prefers ``/fast-scratch`` when that exists. Hardcoding the home path sent
    the log somewhere other than the cache whenever either applied, which is
    the one thing a user looking for it would not expect.
    """
    log_dir = helicon.cache_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return helicon.getLogger(logfile=str(log_dir / "helicon.denovo3D.log"), verbose=1)


def _rank(results, n_images, log=None):
    """Order solver results best-first, jointly when several images were solved.

    With one image this is just a sort by score. With several, the scores are
    combined across images per twist/rise pair, because a single class average
    picks the twist unreliably -- only 5/10 good EMPIAR-10940 classes peaked at
    the right value on their own, whereas the combined curve was right with a
    ~50x larger margin. See ``denovo3d_joint`` for why the combination z-scores
    with a shrinkage floor rather than averaging raw scores.
    """
    if not results:
        return []
    if n_images < 2:
        return sorted(results, key=lambda x: x[0], reverse=True)
    joint, weights = denovo3d_joint.combine_results(results)
    if log is not None and weights:
        log.info(
            "joint weights: "
            + ", ".join(f"{k}={v:.2f}" for k, v in sorted(weights.items()))
        )
    return joint


def _prepare_download_map(
    result,
    *,
    match_input_box,
    input_image_shape,
    input_apix,
    compact_apix,
    cpu,
    box_size=0,
    apix=0,
):
    """Return the reconstructed map and voxel size for download.

    RELION expects an initial reference to use the particle images' cubic box
    and pixel size.  The compact map remains available to avoid the memory and
    download-size cost of padding a long helical reconstruction to a cube.

    Parameters
    ----------
    result : tuple
        One reconstruction result: ``(score, return_data, params)``.
    match_input_box : bool
        Return a cubic map (True) or the compact reconstruction (False).
    input_image_shape : tuple of int
        Shape of the input image; its larger dimension is the default box.
    input_apix : float
        Pixel size of the input images (Å), the default pixel size.
    compact_apix : float
        Voxel size of the compact map (Å).
    cpu : int
        Number of threads for imposing the helical symmetry.
    box_size : int, optional
        Edge of the cubic map (pixels). ``<= 0`` uses the input image box.
    apix : float, optional
        Voxel size of the cubic map (Å). ``<= 0`` uses ``input_apix``.

    Returns
    -------
    tuple
        ``(map, voxel_size)``: a float32 array and its voxel size (Å).
    """
    _score, return_data, params = result
    if return_data is None:
        raise ValueError("The reconstructed map is unavailable")
    rec3d = return_data[3]
    compact_map = return_data[8]

    if not match_input_box:
        if compact_map is None:
            raise ValueError("The compact reconstructed map is unavailable")
        return np.asarray(compact_map, dtype=np.float32), float(compact_apix)

    if rec3d is None:
        raise ValueError("The reconstructed map is unavailable")

    apix3d, twist, rise, csym = params[3], params[5], params[6], params[7]
    box_size = int(box_size or 0)
    if box_size <= 0:
        box_size = max(int(v) for v in input_image_shape[-2:])
    out_apix = float(apix or 0)
    if out_apix <= 0:
        out_apix = float(input_apix)
    rec3d_map = helicon.apply_helical_symmetry(
        data=rec3d[0],
        apix=apix3d,
        twist_degree=twist,
        rise_angstrom=rise,
        csym=csym,
        fraction=1.0,
        new_size=(box_size, box_size, box_size),
        new_apix=out_apix,
        cpu=cpu,
    )
    return np.asarray(rec3d_map, dtype=np.float32), out_apix


# ═══════════════════════════════════════════════════════════════════════════
# UI
# ═══════════════════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════════════════
# Server
# ═══════════════════════════════════════════════════════════════════════════


@module.server
def denovo3d_tab_server(input, output, session):
    # Browse... in the server mode: pick the files on this computer
    if deployment.has_server_files():
        helicon.shiny.file_picker_fill(
            "images_browse",
            "dn_server_images",
            input,
            ("*.mrcs", "*.mrc", "*.star"),
            "Select the 2D class averages (mrcs, mrc or star)",
        )

    # ── Reactive values ──────────────────────────────────────────────
    url_images_init = reactive.value("")
    input_data = reactive.value(None)
    map_symmetrized = reactive.value(None)
    map_xyz_projections = reactive.value([])
    all_images = reactive.value(None)

    displayed_image_ids = reactive.value([])
    displayed_images = reactive.value([])
    displayed_image_title = reactive.value("Select an image:")
    displayed_image_labels = reactive.value([])

    initial_selected_image_indices = reactive.value([0])
    selected_images_original = reactive.value([])
    selected_images_thresholded = reactive.value([])
    selected_images_thresholded_rotated_shifted = reactive.value([])
    selected_images_thresholded_rotated_shifted_cropped = reactive.value([])
    selected_images_title = reactive.value("Selected image:")
    selected_images_labels = reactive.value([])

    img_transpose_rv = reactive.value(False)
    img_flip_rv = reactive.value(False)
    img_negate_rv = reactive.value(False)
    new_initial_image = reactive.value(True)
    pre_rotation_rv = reactive.value(0)
    threshold_rv = reactive.value(0.0)
    skip_auto_transform = reactive.value(False)
    apix_rv = reactive.value(1.0)
    shift_y_rv = reactive.value(0)
    vertical_crop_size_rv = reactive.value(32)
    horizontal_crop_size_rv = reactive.value(256)

    t_ui_counter = reactive.value(0)
    selected_images_rotated_shifted = reactive.value([])
    transformed_images_displayed = reactive.value([])
    transformed_images_labels = reactive.value([])
    transformed_images_links = reactive.value([])
    transformed_images_x_offsets = reactive.value([])

    stitched_image_displayed = reactive.value([])
    stitched_image_labels = reactive.value([])
    stitched_image_links = reactive.value([])

    initial_image = reactive.value([])
    reactive.value([""])

    # Per-image (rotation_deg, shift_y_pixels) from auto-transform, one entry
    # per selected image. Empty means "nothing image-specific", which is the
    # single-image case where the shared Rotation/Vertical shift boxes hold the
    # absolute values instead.
    per_image_transforms = reactive.value([])

    # Mirror of the dynamically created mode radio; see _sync_multi_mode.
    multi_mode_rv = reactive.value(MODE_JOINT)

    # Diagnostics from the last automatic stitch, shown to the user.
    autostitch_report = reactive.value({})

    # The automatic stitch's per-image transforms, expressed in the manual
    # route's own terms so that switching to manual picks up where automatic
    # left off instead of starting from nothing. Possible only because the
    # manual card carries flips: without them a transferred state would still
    # not reproduce the composite.
    autostitch_transforms = reactive.value([])

    # (twist, rise) -> the composite of every image at the placement that twist
    # implies, produced by the projection-matching route and shown beside the
    # per-image reconstructions. Empty on every other route.
    projmatch_composites = reactive.value({})

    @reactive.calc
    def selected_gallery_title():
        """Heading of the selected images, with how many when there are many."""
        n = len(selected_images_original())
        if n > 4:
            return f"Selected images ({n}):"
        return selected_images_title()

    @reactive.calc
    def transformed_gallery_title():
        """Heading for the main gallery, which shows whatever the pipeline holds.

        Separate from ``selected_images_title`` because that one is also
        recorded as the imageFile in each reconstruction task, so it has to keep
        naming the source rather than what is currently on screen.
        """
        if len(stitched_image_displayed()):
            return "Stitched, transformed image:"
        return selected_gallery_title()

    @reactive.calc
    def transformed_image_labels():
        """One label per transformed image, so a multi-image set is legible."""
        n = len(selected_images_thresholded_rotated_shifted_cropped())
        labels = list(selected_images_labels())
        if n <= 1 or len(labels) != n:
            return [""] * n
        return [str(l) for l in labels]

    reconstruction_results = reactive.value([])
    # The candidates of the last search over several twist/rise pairs, kept while a
    # 3D map is reconstructed for one of them (which then is all that
    # reconstruction_results holds), so that another can be clicked.
    scan_results = reactive.value([])
    # The unranked per-(image, twist, rise) results. reconstruction_results
    # keeps one entry per twist/rise pair -- which is what the scores plot and
    # the download path expect -- so the per-image reconstructions behind each
    # pair are kept here for the results gallery to expand.
    reconstruction_results_raw = reactive.value([])
    reconstructed_projection_images = reactive.value([])
    reconstructed_projection_labels = reactive.value([])

    run_button_text = reactive.value("Search Parameters")
    abort_flag = [False]  # mutable container shared with the task (not reactive)

    # ── Per-image transform parameters ───────────────────────────────
    # In joint mode every image carries its own full set of transform
    # settings. All the per-image inputs are created up front, one card per
    # image, and only the card for the clicked image is shown -- switching is
    # pure CSS. Rendering them all means every input always exists, which
    # matters because reading an input that was never created raises
    # SilentException and can silently kill an effect.

    def _pi_id(kind, i):
        return f"dn_pi_{kind}_{i}"

    # The single-image control that each per-image setting corresponds to.
    _PI_SHARED_ID = {
        "transpose": "dn_img_transpose",
        "flip": "dn_img_flip",
        "negate": "dn_img_negate",
        "rot": "dn_pre_rotation",
        "threshold": "dn_threshold",
        "apix": "dn_apix",
        "dy": "dn_shift_y",
        "vcrop": "dn_vertical_crop_size",
        "hcrop": "dn_horizontal_crop_size",
    }

    def _param(kind, i, default=0.0):
        """Effective value of one transform setting for image ``i``.

        Joint mode reads that image's own control; otherwise the shared one.
        """
        if _per_image_transform_ui_active():
            return _input_or(_pi_id(kind, i), default)
        return _input_or(_PI_SHARED_ID[kind], default)

    def _pi_defaults(i):
        """Starting values for image ``i``'s card."""
        per = per_image_transforms()
        rot, shift_px = per[i] if i < len(per) else (0.0, 0.0)
        return dict(
            transpose=img_transpose_rv(),
            flip=img_flip_rv(),
            negate=img_negate_rv(),
            rot=round(float(rot), 2),
            threshold=threshold_rv(),
            apix=apix_rv(),
            dy=round(float(shift_px) * (apix_rv() or 1.0), 2),
            vcrop=vertical_crop_size_rv(),
            hcrop=horizontal_crop_size_rv(),
        )

    def _picked_image(gallery, n):
        """The image currently picked in a card-switching gallery.

        These galleries re-render whenever the images they show change -- every
        edit of a transform does that -- and each render re-selects its initial
        pick. Starting from the user's pick rather than from image 0 keeps the
        card being edited in view instead of jumping back to the first image.

        Parameters
        ----------
        gallery : str
            The gallery's input id.
        n : int
            The number of images it shows.

        Returns
        -------
        int
            The picked index, or 0 before any pick or when it is out of range.
        """
        with reactive.isolate():
            try:
                sel = input[gallery]()
            except SilentException:
                return 0
        try:
            idx = int(sel[0])
        except (TypeError, ValueError, IndexError):
            return 0
        return idx if 0 <= idx < n else 0

    def _transformation_card_per_image(i, label, ny, nx, visible=None):
        """The full transform card for one image, with per-image input ids."""
        if visible is None:
            visible = i == 0
        d = _pi_defaults(i)
        slider = input.dn_input_ui_type() == "Slider"
        num = helicon.shiny.slider if slider else ui.input_numeric
        extra = {} if slider else {"update_on": "blur"}
        return ui.div(
            ui.card(
                ui.div(
                    f"Image {label}",
                    style="font-weight: bold; margin-bottom: 4px;",
                ),
                ui.layout_columns(
                    ui.input_checkbox(
                        _pi_id("transpose", i), "Transpose", d["transpose"]
                    ),
                    ui.input_checkbox(_pi_id("flip", i), "Flip", d["flip"]),
                    ui.input_checkbox(
                        _pi_id("negate", i), "Invert contrast", d["negate"]
                    ),
                    num(
                        _pi_id("rot", i),
                        "Rotation (deg)",
                        min=-90,
                        max=90,
                        value=d["rot"],
                        step=0.1,
                        **extra,
                    ),
                    num(
                        _pi_id("threshold", i),
                        "Threshold",
                        min=round(d["threshold"] - 1, 3),
                        max=round(d["threshold"] + 1, 3),
                        value=d["threshold"],
                        step=0.001,
                        **extra,
                    ),
                    num(
                        _pi_id("apix", i),
                        "Pixel size (A)",
                        min=0.0,
                        max=10.0,
                        value=d["apix"],
                        step=0.001,
                        **extra,
                    ),
                    num(
                        _pi_id("dy", i),
                        "Vertical shift (A)",
                        min=-200,
                        max=200,
                        value=d["dy"],
                        step=0.1,
                        **extra,
                    ),
                    num(
                        _pi_id("vcrop", i),
                        "Vertical crop (pixel)",
                        min=32,
                        max=max(32, ny),
                        value=min(d["vcrop"], max(32, ny)),
                        step=2,
                        **extra,
                    ),
                    num(
                        _pi_id("hcrop", i),
                        "Horizontal crop (pixel)",
                        min=32,
                        max=max(32, nx),
                        value=min(d["hcrop"], max(32, nx)),
                        step=2,
                        **extra,
                    ),
                    col_widths=4,
                ),
            ),
            class_="dn-pi-card",
            **{"data-pi": str(i)},
            # A minimum width so the three slider columns and their labels are
            # not squeezed onto several lines, and the buttons below fit on one.
            # Only the picked card starts visible; the gallery click swaps them.
            style="min-width: 430px;" + ("" if visible else " display: none;"),
        )

    # ── Helper: UI for single-image transformation controls ──────────

    def _transformation_ui_single(shared_only=False):
        """Build the transformation control card.

        ``shared_only`` drops the Rotation and Vertical shift controls, for the
        multi-image joint route where those are per-image and rendered
        alongside each image instead. Everything left -- transpose, flip,
        contrast, threshold, pixel size, crops -- genuinely applies to the
        whole set.
        """
        if input.dn_input_ui_type() == "Slider":
            card_content = ui.card(
                ui.layout_columns(
                    ui.input_checkbox(
                        "dn_img_transpose", "Transpose", img_transpose_rv()
                    ),
                    ui.input_checkbox("dn_img_flip", "Flip", img_flip_rv()),
                    ui.input_checkbox(
                        "dn_img_negate", "Invert contrast", img_negate_rv()
                    ),
                    *(
                        []
                        if shared_only
                        else [
                            helicon.shiny.slider(
                                "dn_pre_rotation",
                                "Rotation (deg)",
                                min=-20,
                                max=20,
                                value=pre_rotation_rv(),
                                step=0.1,
                            )
                        ]
                    ),
                    helicon.shiny.slider(
                        "dn_threshold",
                        "Threshold",
                        min=threshold_rv() - 1,
                        max=threshold_rv() + 1,
                        value=threshold_rv(),
                        step=0.001,
                    ),
                    helicon.shiny.slider(
                        "dn_apix",
                        "Pixel size (A)",
                        min=0.0,
                        max=10.0,
                        value=apix_rv(),
                        step=0.001,
                    ),
                    *(
                        []
                        if shared_only
                        else [
                            helicon.shiny.slider(
                                "dn_shift_y",
                                "Vertical shift (A)",
                                min=-100,
                                max=100,
                                value=shift_y_rv(),
                                step=0.1,
                            )
                        ]
                    ),
                    helicon.shiny.slider(
                        "dn_vertical_crop_size",
                        "Vertical crop (pixel)",
                        min=32,
                        max=256,
                        value=vertical_crop_size_rv(),
                        step=2,
                    ),
                    helicon.shiny.slider(
                        "dn_horizontal_crop_size",
                        "Horizontal crop (pixel)",
                        min=32,
                        max=256,
                        value=horizontal_crop_size_rv(),
                        step=2,
                    ),
                    col_widths=4,
                ),
                id="dn_single_card_ui",
            )
        else:
            card_content = ui.card(
                ui.layout_columns(
                    ui.input_checkbox(
                        "dn_img_transpose", "Transpose", img_transpose_rv()
                    ),
                    ui.input_checkbox("dn_img_flip", "Flip", img_flip_rv()),
                    ui.input_checkbox(
                        "dn_img_negate", "Invert contrast", img_negate_rv()
                    ),
                    *(
                        []
                        if shared_only
                        else [
                            ui.input_numeric(
                                "dn_pre_rotation",
                                "Rotation (deg)",
                                min=-20,
                                max=20,
                                value=pre_rotation_rv(),
                                step=0.1,
                                update_on="blur",
                            )
                        ]
                    ),
                    ui.input_numeric(
                        "dn_threshold",
                        "Threshold",
                        min=threshold_rv() - 1,
                        max=threshold_rv() + 1,
                        value=threshold_rv(),
                        step=0.001,
                        update_on="blur",
                    ),
                    ui.input_numeric(
                        "dn_apix",
                        "Pixel size (A)",
                        min=0.0,
                        max=10.0,
                        value=apix_rv(),
                        step=0.001,
                        update_on="blur",
                    ),
                    *(
                        []
                        if shared_only
                        else [
                            ui.input_numeric(
                                "dn_shift_y",
                                "Vertical shift (A)",
                                min=-100,
                                max=100,
                                value=shift_y_rv(),
                                step=0.1,
                                update_on="blur",
                            )
                        ]
                    ),
                    ui.input_numeric(
                        "dn_vertical_crop_size",
                        "Vertical crop (pixel)",
                        min=32,
                        max=256,
                        value=vertical_crop_size_rv(),
                        step=2,
                        update_on="blur",
                    ),
                    ui.input_numeric(
                        "dn_horizontal_crop_size",
                        "Horizontal crop (pixel)",
                        min=32,
                        max=256,
                        value=horizontal_crop_size_rv(),
                        step=2,
                        update_on="blur",
                    ),
                    col_widths=4,
                ),
                id="dn_single_card_ui",
            )

        # Update ranges for new/existing images
        if new_initial_image():
            imgs = initial_image()
            if imgs:
                apix = round(all_images().apix, 4)
                ui.update_numeric("dn_apix", value=apix, max=apix * 2)
                ny, nx = np.shape(imgs[0])
                ui.update_numeric("dn_vertical_crop_size", min=32, max=ny)
                ui.update_numeric("dn_horizontal_crop_size", min=32, max=nx)
                ui.update_numeric("dn_shift_y", min=-ny // 2, max=ny // 2)
                if ny > nx:
                    ui.update_checkbox("dn_img_transpose", value=True)
                    ui.update_checkbox("dn_img_negate", value=True)
                else:
                    ui.update_checkbox("dn_img_transpose", value=False)
                    ui.update_checkbox("dn_img_negate", value=False)
            new_initial_image.set(False)
        else:
            if len(selected_images_thresholded()):
                ny, nx = np.shape(selected_images_thresholded()[0])
            else:
                imgs = initial_image()
                ny, nx = np.shape(imgs[0]) if imgs else (128, 128)
            ui.update_numeric("dn_vertical_crop_size", min=32, max=ny)
            ui.update_numeric("dn_horizontal_crop_size", min=32, max=nx)
            ui.update_numeric("dn_shift_y", min=-ny // 2, max=ny // 2)

            images = initial_image()
            if img_negate_rv():
                images = [-img for img in images]
            if images:
                min_val = float(np.min([np.min(img) for img in images]))
                max_val = float(np.max([np.max(img) for img in images]))
                step_val = (max_val - min_val) / 100
                ui.update_numeric(
                    "dn_threshold",
                    min=round(min_val, 3),
                    max=round(max_val, 3),
                    step=round(step_val, 3),
                )

        return card_content

    # ── Helper: UI for per-image transformation controls ─────────────

    def _transformation_ui_group(
        prefix, shift_scale=100, index=0, label="", visible=True, initial=None
    ):
        """Stitching controls for one image: rotation, the two shifts, and flip.

        Only what stitching needs -- threshold, pixel size and cropping belong
        to the reconstruction and would be noise here. One card is shown at a
        time, chosen by clicking the image above, rather than stacking a set per
        image down the page.

        Every card is rendered and hidden with CSS rather than created on
        demand, so each image keeps whatever was typed into it and no effect
        can read an input that does not exist.

        ``initial`` seeds the controls from a previous automatic stitch, so
        switching to manual continues from that result rather than from zero.
        """
        d = initial or {}
        return ui.div(
            ui.card(
                ui.div(
                    f"Image {label}" if label else "",
                    style="font-weight: bold; margin-bottom: 4px;",
                ),
                ui.layout_columns(
                    helicon.shiny.slider(
                        prefix + "_pre_rotation",
                        "Rotation (deg)",
                        min=-45,
                        max=45,
                        value=round(float(d.get("rotation", 0.0)), 2),
                        step=0.1,
                    ),
                    helicon.shiny.slider(
                        prefix + "_shift_x",
                        "Horizontal shift (pixel)",
                        min=-shift_scale,
                        max=shift_scale,
                        value=int(round(float(d.get("shift_x", 0.0)))),
                        step=1,
                    ),
                    helicon.shiny.slider(
                        prefix + "_shift_y",
                        "Vertical shift (pixel)",
                        min=-100,
                        max=100,
                        value=int(round(float(d.get("shift_y", 0.0)))),
                        step=1,
                    ),
                    col_widths=4,
                ),
                ui.layout_columns(
                    ui.input_checkbox(
                        prefix + "_flip_x",
                        "Flip polarity (x)",
                        bool(d.get("flip_x", False)),
                    ),
                    ui.input_checkbox(
                        prefix + "_flip_y",
                        "Flip side (y)",
                        bool(d.get("flip_y", False)),
                    ),
                    col_widths=6,
                ),
                id=f"{prefix}_card",
            ),
            class_="dn-ms-card",
            **{"data-ms": str(index)},
            style="min-width: 430px;" + ("" if visible else " display: none;"),
        )

    # ── Render: sidebar dynamic UI ───────────────────────────────────

    @render.ui
    def dn_create_input_image_files_ui():
        displayed_images.set([])
        ret = []
        mode = input.dn_input_mode_images()
        if mode == "upload":
            ret.append(
                ui.input_file(
                    "dn_upload_images",
                    "Upload the input images in MRC format (.mrcs, .mrc)",
                    accept=[".mrcs", ".mrc", ".star"],
                    placeholder="mrcs, mrc or star file",
                )
            )
        elif mode == "url":
            default_url = url_images_init() or _urls[_url_key][0]
            ret.append(
                ui.input_text(
                    "dn_url_images",
                    "Download URL for a RELION or cryoSPARC 2D class mrc(s) file",
                    value=default_url,
                )
            )
        elif mode == "server":
            ret.append(
                helicon.shiny.file_picker_field(
                    ui.input_text(
                        "dn_server_images",
                        "RELION or cryoSPARC 2D class mrc(s) file on the server",
                        value="",
                        placeholder="Browse, or type a path",
                    ),
                    "images_browse",
                )
            )
        elif mode == "emdb":
            ret.append(
                ui.div(
                    ui.input_text(
                        "dn_emdb_id",
                        "Specify an amyloid structure EMDB ID",
                        value="EMD-14046",
                        width="calc(100% - 110px)",
                    ),
                    ui.input_action_button(
                        "dn_randomize_emdb_id",
                        "Randomize",
                        class_="btn-primary",
                        style="width: 100px; height: 30px; margin-bottom: 14px; display: flex; align-items: center; justify-content: center;",
                    ),
                    style="display: flex; flex-wrap: wrap; width: 100%; justify-content: space-between; align-items: flex-end; gap: 10px;",
                )
            )
        return ret

    @render.ui
    def dn_display_emdb_info_ui():
        req(input_data() is not None)
        req(len(input_data().data))
        req(input_data().emdb_id)
        emdb = helicon.dataset.EMDB()
        emd_id_num = input.dn_emdb_id().split("-")[-1].split("_")[-1]
        req(emd_id_num in emdb.emd_ids)
        emd_id = f"EMD-{emd_id_num}"
        info = emdb.get_info(emd_id)
        nz, ny, nx = input_data().data.shape
        apix = input_data().apix
        s = (
            f"<p><a href='https://www.ebi.ac.uk/emdb/{emd_id}' target='_blank'>{emd_id}</a>"
            f": {info.title}"
            f"<br>{nx}x{ny}x{nz}|{apix}\u00c5/pixel|resolution={info.resolution}\u00c5|"
            f"twist={info.twist}\u00b0|pitch={info.pitch:,}\u00c5|rise={info.rise}\u00c5|{info.csym}</p>"
        )
        return ui.HTML(s)

    @render.ui
    def dn_map_xyz_projections_gallery():
        projs = map_xyz_projections()
        if not projs or len(projs) == 0:
            return ui.div()
        return helicon.shiny.image_gallery(
            id=session.ns("dn_xyz_proj"),
            label=reactive.value("XYZ Projections"),
            images=map_xyz_projections,
            image_labels=reactive.value("X Y Z".split()),
            image_size=reactive.value(128),
            enable_selection=False,
            style="margin-bottom: 20px;",
        )

    @render.ui
    def dn_generate_ui_symmetrize_projection():
        req(input_data() is not None)
        req(input_data().is_3d)
        req(len(input_data().data))
        twist = 0
        pitch = np.nan
        rise = 0
        csym = 1
        if input_data().emdb_id:
            try:
                emdb = helicon.dataset.EMDB()
                emd_id_num = input_data().emdb_id.split("-")[-1].split("_")[-1]
                if emd_id_num in emdb.emd_ids:
                    emd_id = f"EMD-{emd_id_num}"
                    info = emdb.get_info(emd_id)
                    twist = info.twist
                    rise = info.rise
                    csym = int(info.csym[1:])
                    pitch = info.pitch
            except Exception:
                logger.debug("EMDB info lookup failed, using defaults")
        width = int((input_data().data.shape[2] * input_data().apix) / 5) // 4 * 4
        length = (
            int(round(0.5 * pitch / 5)) // 4 * 4 if not np.isnan(pitch) else width * 2
        )

        params_row = ui.div(
            ui.tags.hr(),
            ui.input_numeric(
                "dn_input_twist",
                "Twist (deg)",
                value=twist,
                step=0.1,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_input_rise",
                "Rise (A)",
                value=rise,
                step=0.1,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_input_csym",
                "Csym",
                value=csym,
                min=1,
                step=1,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_input_apix",
                "Input voxel size (A)",
                value=input_data().apix,
                min=0.1,
                step=0.1,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_output_apix",
                "Output pixel size (A)",
                value=5,
                min=0.1,
                step=0.1,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_output_axial_rotation",
                "Axial rotation (deg)",
                value=0,
                min=-20,
                max=20,
                step=1,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_output_width",
                "Output width (pixels)",
                value=width,
                min=32,
                step=16,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_output_length",
                "Output length (pixels)",
                value=length,
                min=32,
                step=16,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_output_tilt",
                "Tilt out of plane (deg)",
                value=0,
                min=-90,
                max=90,
                step=1,
                width="140px",
                update_on="blur",
            ),
            ui.input_numeric(
                "dn_gauss_noise_std",
                "Gaussian noise standard deviation",
                value=1.0,
                width="140px",
                update_on="blur",
            ),
            style="display: flex; flex-wrap: wrap; flex-direction: row; gap: 4px; align-items: flex-end; justify-content: center;",
        )
        return ui.div(
            params_row,
            ui.input_action_button(
                "dn_symmetrization_projection",
                "Generate projection",
                class_="btn-primary",
                style="margin-bottom: 10px;",
            ),
            style="display: flex; flex-direction: column; justify-content: center;",
        )

    @render.ui
    def dn_select_image_gallery():
        imgs = displayed_images()
        if not imgs or len(imgs) == 0:
            return ui.div()
        # a bookmark's selection, used once: the gallery is not a Shiny input
        # that restores itself, so ask for it here. It names the images by the
        # numbers the gallery labels them with (their place in the input stack,
        # from 1), which stay the same when "Ignore blank images" hides some.
        from shiny.bookmark import restore_input
        from shiny.module import resolve_id

        saved = restore_input(resolve_id("dn_select_image_ids"), None)
        if saved is not None:
            position = {n + 1: i for i, n in enumerate(displayed_image_ids())}
            saved = [
                position[int(n)] for n in np.atleast_1d(saved) if int(n) in position
            ]
            if saved:
                initial_selected_image_indices.set(saved)
        return helicon.shiny.image_gallery(
            id=session.ns("dn_select_image"),
            label=displayed_image_title,
            images=displayed_images,
            image_labels=displayed_image_labels,
            image_size=reactive.value(128),
            initial_selected_indices=initial_selected_image_indices,
            image_ids=[n + 1 for n in displayed_image_ids()],
            enable_selection=True,
            allow_multiple_selection=True,
        )

    @render.ui
    def dn_generate_ui_symmetrize_projection_download():
        req(input_data() is not None)
        req(input_data().is_3d)
        req(map_symmetrized() is not None)

        dl = render.download(
            label="Download symmetrized input map",
            filename="helicon_denovo3d_input_map.mrc",
        )

        @dl
        def _download():
            with tempfile.NamedTemporaryFile(suffix=".mrc") as temp:
                with mrcfile.new(temp.name, overwrite=True) as mrc:
                    mrc.set_data(map_symmetrized())
                    mrc.voxel_size = input.dn_output_apix()
                with open(temp.name, "rb") as file:
                    yield file.read()

        return dl

    # ── Multi-image workflow mode ────────────────────────────────────

    @reactive.effect
    def _sync_multi_mode():
        """Mirror the mode radio into a reactive value that is always set.

        The radio is created by a render.ui, so `input.dn_multi_mode` does not
        exist until a multi-selection renders it. Naming a missing input in a
        reactive.event list is fatal -- reactive.event calls every dependency
        up front, so the SilentException from an unset input aborts the whole
        effect -- so everything triggers off this mirror instead. Reading the
        input registers the dependency before raising, so this re-runs as soon
        as the radio appears.
        """
        try:
            mode = input.dn_multi_mode()
        except SilentException:
            # Not created yet, or briefly gone during a re-render. Keep what we
            # have: defaulting here would fight whatever the user just picked.
            return
        if mode and multi_mode_rv() != mode:
            multi_mode_rv.set(mode)

    def _multi_mode():
        """Which multi-image route is active; joint search unless told otherwise."""
        return multi_mode_rv()

    def _stitching_active():
        """True when the manual stitch route owns the display."""
        return len(selected_images_original()) > 1 and _multi_mode() == MODE_STITCH

    def _autostitch_active():
        """True when the automatic stitch route owns the display."""
        return len(selected_images_original()) > 1 and _multi_mode() == MODE_AUTOSTITCH

    def _projmatch_active():
        """True when the projection-matching search route is chosen.

        It solves the same per-image tasks as the plain joint search -- so the
        per-image views are unchanged -- and then re-ranks the twists by fitting
        one volume to all the images at once, each at its own azimuth.
        """
        return len(selected_images_original()) > 1 and _multi_mode() == MODE_PROJMATCH

    @render.ui
    @reactive.event(selected_images_original)
    def dn_multi_mode_ui():
        """The route selector, rebuilt only when the selection changes.

        Deliberately not sensitive to the mode itself: reading multi_mode_rv
        here made every mode change re-render the radio, destroying and
        recreating the very input that had just been clicked. While it was
        being recreated the input read as unset, the sync below fell back to
        the default, and the selector snapped straight back to the joint
        search -- so no other mode could be chosen at all.
        """
        if len(selected_images_original()) < 2:
            return ui.div()
        return ui.div(
            ui.input_radio_buttons(
                "dn_multi_mode",
                "Multiple images selected — what to do with them:",
                # Labels carry their own tooltip. The four routes do quite
                # different things to the same selection and the names alone do
                # not say which, least of all what the two joint searches cost
                # relative to each other.
                choices={
                    MODE_JOINT: ui.tooltip(
                        ui.span(MODE_JOINT),
                        "Score every twist against each image separately, then"
                        " combine the score curves. Fast, and the method the"
                        " published measurements were made with.",
                    ),
                    MODE_PROJMATCH: ui.tooltip(
                        ui.span(MODE_PROJMATCH),
                        "Score every twist by fitting ONE reconstruction to all"
                        " the images at once, each placed at its own azimuth."
                        " Several times slower, and it also draws the images"
                        " composited at the positions each twist implies. On"
                        " the data measured so far it agrees with the plain"
                        " joint search.",
                    ),
                    MODE_AUTOSTITCH: ui.tooltip(
                        ui.span(MODE_AUTOSTITCH),
                        "Register the images to each other by correlation and"
                        " combine them into one longer image, which covers more"
                        " of the helical pitch than any single class does.",
                    ),
                    MODE_STITCH: ui.tooltip(
                        ui.span(MODE_STITCH),
                        "Place each image by hand -- rotation, shift and flip"
                        " per image -- then combine them. An automatic stitch,"
                        " or a joint search, can hand its layout over as the"
                        " starting point.",
                    ),
                },
                selected=_multi_mode(),
                inline=True,
            ),
            style="margin-bottom: 0",
        )

    @render.ui
    def dn_transform_buttons_ui():
        """Auto / Reset Transform, rendered from one place only.

        Both branches of the shared card and the per-image block used to carry
        their own copies, which collided as duplicate input ids whenever two of
        them were in the DOM at the same time.
        """
        if not len(selected_images_thresholded()):
            return ui.div()
        # Hidden on the manual stitch route until something has been stitched.
        # Until then each image is placed by its own card, and these two act on
        # the shared transform -- so before a composite exists there is nothing
        # for them to auto-transform or reset, and offering them only invites a
        # click that appears to do nothing. Once the stitch has collapsed the
        # selection into one image they apply to it, and come back.
        if _stitching_active() and not len(stitched_image_displayed()):
            return ui.div()
        # Stacked, not side by side: they now sit in a narrow column beside the
        # transform card, where two buttons in a row would either overflow it
        # or squeeze their labels onto two lines each.
        return ui.div(
            ui.input_action_button(
                "dn_auto_transform", label="Auto Transform", class_="btn-primary"
            ),
            ui.input_action_button(
                "dn_reset_transform", label="Reset Transform", class_="btn-primary"
            ),
            style="display: flex; flex-direction: column; gap: 6px;"
            " width: 160px; flex: 0 0 auto; margin-top: 4px;",
        )

    # ── Render: main area galleries ──────────────────────────────────

    @render.ui
    def dn_generate_image_gallery_multiple():
        imgs = displayed_images()
        if not imgs or len(imgs) == 0:
            return ui.div()
        sel = input.dn_select_image()
        if sel is None or len(sel) == 0:
            return ui.div()
        req(0 <= min(sel))
        req(max(sel) < len(imgs))
        if not _stitching_active():
            return ui.div()
        return helicon.shiny.image_gallery(
            id=session.ns("dn_stitch_active_image"),
            label=selected_gallery_title,
            images=selected_images_rotated_shifted,
            image_labels=selected_images_labels,
            image_size=reactive.value(128),
            justification="left",
            # Clicking picks which image's stitching card is shown, the same way
            # the joint route works, instead of stacking a card per image.
            enable_selection=True,
            allow_multiple_selection=False,
            initial_selected_indices=reactive.value(
                [
                    _picked_image(
                        "dn_stitch_active_image", len(selected_images_rotated_shifted())
                    )
                ]
            ),
            display_dashed_line=input.dn_show_center_line(),
        )

    @render.ui
    def dn_stitch_button_ui():
        """The manual Stitch button, rendered apart from the transform cards.

        It acts on the whole selection rather than on the one image the card is
        editing, so it belongs under the gallery it applies to.
        """
        if not _stitching_active():
            return ui.div()
        # No button for seeding the layout from a search: a projection-matching
        # search already places every image, and hands that layout over on its
        # own, exactly as the automatic stitcher does with its own.
        return ui.input_action_button(
            "dn_perform_stitching",
            label="Stitch Images",
            class_="btn-primary",
            style="max-width: 200px; margin-top: 6px;",
        )

    @render.ui
    @reactive.event(selected_images_original, multi_mode_rv, autostitch_transforms)
    def dn_generate_image_transformation_multiple():
        imgs = displayed_images()
        if not imgs or len(imgs) == 0:
            return ui.div()
        sel = input.dn_select_image()
        if sel is None or len(sel) == 0:
            return ui.div()
        if not (0 <= min(sel) and max(sel) < len(imgs)):
            return ui.div()
        if not _stitching_active():
            return ui.div()

        n_images_selected = len(selected_images_original())
        dim = len(selected_images_original()[0])
        width = int(np.shape(selected_images_original()[0])[1])
        # Wide enough for a transferred layout: undoing the end-to-end tiling
        # puts the last image at roughly -(n-1) * width.
        shift_scale = max(int(0.9 * dim) * n_images_selected, width * n_images_selected)
        transferred = autostitch_transforms()
        if len(transferred) != n_images_selected:
            transferred = [None] * n_images_selected
        container = ui.div(
            style="display: flex; flex-direction: column; align-items: flex-start; gap: 10px; margin-bottom: 0"
        )

        picked = _picked_image("dn_stitch_active_image", n_images_selected)
        for i, label in enumerate(selected_images_labels()):
            curr_counter = i
            container.append(
                _transformation_ui_group(
                    f"dn_t_ui_group_{curr_counter}",
                    shift_scale=shift_scale,
                    index=i,
                    label=str(label),
                    visible=(i == picked),
                    initial=transferred[i],
                )
            )

            id_rotation = f"dn_t_ui_group_{curr_counter}_pre_rotation"
            id_x_shift = f"dn_t_ui_group_{curr_counter}_shift_x"
            id_y_shift = f"dn_t_ui_group_{curr_counter}_shift_y"
            id_flip_x = f"dn_t_ui_group_{curr_counter}_flip_x"
            id_flip_y = f"dn_t_ui_group_{curr_counter}_flip_y"

            @reactive.effect
            @reactive.event(input.dn_select_image)
            def _update_multi_originals():
                selected_images_rotated_shifted.set(
                    [displayed_images()[j] for j in input.dn_select_image()]
                )
                transformed_images_x_offsets.set(np.zeros(len(input.dn_select_image())))

            def _make_transform_multi_img(_ii, _id_rot, _id_ys, _id_fx, _id_fy):
                @reactive.effect
                @reactive.event(
                    input[_id_rot], input[_id_ys], input[_id_fx], input[_id_fy]
                )
                def _fn():
                    req(len(selected_images_original()))
                    rotated = selected_images_rotated_shifted().copy()
                    work = selected_images_original()[_ii].copy()
                    # Flips first, as lossless array operations, so only the
                    # rotation and shift cost an interpolation.
                    if input[_id_fx]():
                        work = work[:, ::-1]
                    if input[_id_fy]():
                        work = work[::-1, :]
                    work = np.ascontiguousarray(work)
                    if input[_id_rot]() != 0 or input[_id_ys]() != 0:
                        work = helicon.transform_image(
                            image=work,
                            rotation=input[_id_rot](),
                            post_translation=(input[_id_ys](), 0),
                        )
                    rotated[_ii] = work
                    selected_images_rotated_shifted.set(rotated)

                return _fn

            _make_transform_multi_img(i, id_rotation, id_y_shift, id_flip_x, id_flip_y)

            def _make_update_multi_displayed(_xi, _id_xs):
                @reactive.effect
                @reactive.event(selected_images_rotated_shifted, input[_id_xs])
                def _fn():
                    req(len(selected_images_rotated_shifted()))
                    curr_offsets = transformed_images_x_offsets().copy()
                    if len(curr_offsets) != len(selected_images_rotated_shifted()):
                        curr_offsets = np.zeros(len(selected_images_rotated_shifted()))
                    for img_i in range(len(selected_images_rotated_shifted())):
                        if img_i == _xi:
                            curr_offsets[_xi] = input[_id_xs]()
                        else:
                            curr_offsets[img_i] = input[
                                f"dn_t_ui_group_{img_i}_shift_x"
                            ]()
                    image_work = _combine_images_for_display(
                        selected_images_rotated_shifted(), curr_offsets
                    )
                    transformed_images_displayed.set([image_work])
                    transformed_images_labels.set([""])
                    transformed_images_links.set([""])
                    transformed_images_x_offsets.set(curr_offsets)

                return _fn

            _make_update_multi_displayed(i, id_x_shift)

        t_ui_counter.set(t_ui_counter() + n_images_selected)
        return container

    @render.ui
    def dn_image_stitching_transformed():
        imgs = displayed_images()
        if not imgs or len(imgs) == 0:
            return ui.div()
        sel = input.dn_select_image()
        if sel is None or len(sel) == 0:
            return ui.div()
        req(0 <= min(sel))
        req(max(sel) < len(imgs))
        if not _stitching_active():
            return ui.div()
        req(len(transformed_images_displayed()))
        return helicon.shiny.image_gallery(
            id=session.ns("dn_display_transformed_images"),
            label=reactive.value("Transformed selected images:"),
            images=transformed_images_displayed,
            image_labels=transformed_images_labels,
            image_links=transformed_images_links,
            image_size=reactive.value(256),
            justification="left",
            display_dashed_line=input.dn_show_center_line(),
            enable_selection=False,
        )

    @render.ui
    def dn_display_stitched_image():
        imgs = displayed_images()
        if not imgs or len(imgs) == 0:
            return ui.div()
        sel = input.dn_select_image()
        if sel is None or len(sel) == 0:
            return ui.div()
        req(0 <= min(sel))
        req(max(sel) < len(imgs))
        # Either stitch route produces a stitched image to show.
        if not (_stitching_active() or _autostitch_active()):
            return ui.div()
        req(len(stitched_image_displayed()))
        return helicon.shiny.image_gallery(
            id=session.ns("dn_display_stitched_image"),
            label=reactive.value("Stitched image:"),
            images=stitched_image_displayed,
            image_labels=stitched_image_labels,
            image_links=stitched_image_links,
            image_size=reactive.value(128),
            display_dashed_line=input.dn_show_center_line(),
            justification="left",
            enable_selection=False,
        )

    @render.ui
    def dn_generate_image_gallery_single():
        init = initial_image()
        if not init:
            return ui.div()
        sel = input.dn_select_image()
        if sel is None or len(displayed_images()) == 0:
            return ui.div()
        req(0 <= min(sel))
        req(max(sel) < len(displayed_images()))
        multi = _per_image_transform_ui_active()
        return helicon.shiny.image_gallery(
            id=session.ns("dn_active_image"),
            label=transformed_gallery_title,
            images=selected_images_thresholded_rotated_shifted_cropped,
            image_labels=transformed_image_labels,
            image_size=input.dn_selected_image_display_size,
            justification="left",
            # Clicking picks which image's transform card is shown, so the
            # controls take one card's worth of space instead of N.
            enable_selection=multi,
            allow_multiple_selection=False,
            initial_selected_indices=reactive.value(
                [
                    _picked_image(
                        "dn_active_image",
                        len(
                            selected_images_thresholded_rotated_shifted_cropped() or []
                        ),
                    )
                ]
                if multi
                else []
            ),
            display_dashed_line=input.dn_show_center_line(),
        )

    @render.ui
    @reactive.event(initial_image)
    def dn_generate_image_transformation_single():
        init = initial_image()
        if not init:
            return ui.div()
        sel = input.dn_select_image()
        if sel is None or len(displayed_images()) == 0:
            return ui.div()
        if not (0 <= min(sel) and max(sel) < len(displayed_images())):
            return ui.div()
        # Shown for multi-selection too: the same threshold/rotation/crop applies
        # to the whole set, and the joint parameter search needs them transformed.
        if _per_image_transform_ui_active():
            # Every setting is per-image there, so this card would duplicate
            # controls that no longer drive anything.
            return ui.div()
        return ui.div(
            _transformation_ui_single(),
            style="display: flex; flex-direction: row; align-items: flex-start; gap: 10px; margin-bottom: 0",
        )

    def _per_image_transform_ui_active():
        """True when rotation/shift are per-image rather than shared.

        Both multi-image routes that auto-transform need this -- the automatic
        stitch registers the auto-transformed images, so those must have been
        transformed individually too. Manual stitching is excluded because it
        already has its own per-image sliders, and a single image has nothing
        to distinguish.
        """
        # Counted on initial_image -- what the pipeline is actually carrying --
        # rather than the selection, so that once a stitch has produced a single
        # image it belongs to the shared card however many were selected to make
        # it. Deliberately not selected_images_thresholded: _threshold_selected_
        # images calls this through _param, so reading its own output here is a
        # reactive cycle, and the whole tab silently stops rendering.
        return len(initial_image()) > 1 and _multi_mode() != MODE_STITCH

    @render.ui
    @reactive.event(
        selected_images_original,
        multi_mode_rv,
        autostitch_report,
        stitched_image_displayed,
    )
    def dn_autostitch_ui():
        """The automatic stitch route: one button and an honest verdict.

        The diagnostics are shown rather than hidden because whether a dataset
        can be stitched at all is a property of the data -- how much of the
        pitch its classes happen to cover -- not something the algorithm can
        decide for the user.
        """
        if not _autostitch_active():
            return ui.div()
        rep = autostitch_report()
        rows = []
        if rep:
            trust = rep.get("trustworthy")
            colour = "#1a7f37" if trust else "#b35900"
            verdict = (
                "Registration looks consistent."
                if trust
                else "Registration is NOT reliable - see below."
            )
            span_note = (
                f"Combined length {rep['span_gain']:.2f}x a single image"
                f" ({rep['span_px']:.0f} px)."
            )
            if rep.get("grown_used"):
                span_note += (
                    f" Extended end to end to {rep['grown_px']} px with"
                    f" {rep['grown_used']} of {rep['grown_of']} images."
                )
            elif rep.get("grown_of"):
                span_note += " The images could not be extended any further."
            detail = (
                f"{rep['n_pairs']} of {rep['n_possible']} image pairs registered"
                f" ({rep['n_rejected']} rejected as inconsistent),"
                f" {rep['n_connected']}/{rep['n_images']} images placed."
            )
            checks = []
            if rep["redundancy"] <= 0:
                checks.append(
                    "no redundant pairs, so the consistency check cannot verify anything"
                )
            elif not rep["closure_meaningful"]:
                checks.append("consistency check unavailable")
            else:
                checks.append(
                    f"consistency {rep['closure']['dx']:.2f} px,"
                    f" {rep['closure']['psi']:.2f} deg"
                )
            if rep.get("flip_conflicts"):
                checks.append(f"{rep['flip_conflicts']} pairs disagree on polarity")
            if rep.get("unconnected"):
                checks.append(
                    f"images {rep['unconnected']} could not be placed and were left out"
                )
            rows = [
                ui.div(verdict, style=f"color: {colour}; font-weight: bold;"),
                ui.div(span_note),
                ui.div(detail, style="font-size: 90%;"),
                ui.div("; ".join(checks), style="font-size: 90%; color: #555;"),
            ]
        if len(stitched_image_displayed()):
            # Stitched already: the pipeline now holds one image, so running it
            # again would do nothing. Offer the way back instead -- undoing
            # restores the individual images and their per-image controls, which
            # is what anyone unhappy with the result actually needs.
            return ui.div(
                *rows,
                ui.div(
                    ui.input_action_button(
                        "dn_undo_stitch",
                        label="Undo stitch",
                        class_="btn-primary",
                    ),
                    ui.download_button(
                        "dn_download_stitched",
                        label="Save stitched image (mrc)",
                        class_="btn-primary",
                    ),
                    style="display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px;",
                ),
                ui.div(
                    "Undoing brings back the individual images so you can adjust"
                    " them and stitch again.",
                    style="font-size: 85%; color: #777;",
                ),
                style="display: flex; flex-direction: column; gap: 4px; margin-bottom: 0;",
            )
        return ui.div(
            ui.div(
                "Register the selected images to each other and combine them into"
                " one longer image. A longer image covers more of the helical"
                " pitch, which is what the twist search needs.",
                style="font-size: 90%; color: #555;",
            ),
            ui.input_task_button(
                "dn_auto_stitch",
                label="Auto Stitch",
                label_busy="Stitching...",
                class_="btn-primary",
                style="max-width: 200px; margin-top: 6px;",
            ),
            *rows,
            style="display: flex; flex-direction: column; gap: 4px; margin-bottom: 0;",
        )

    @render.ui
    @reactive.event(selected_images_original, per_image_transforms, multi_mode_rv)
    def dn_joint_per_image_transform_ui():
        """One full transform card per image, only the clicked one visible.

        Every setting is per-image because every class average differs: the
        per-image rotations of ten good EMPIAR-10940 classes span -20.1 to
        +10.2 deg, and contrast and centring vary just as much. All the cards
        are rendered together and hidden with CSS rather than rendered on
        demand, so each image's inputs keep their values while you click
        between images and no effect can read an input that does not exist.
        """
        if not _per_image_transform_ui_active():
            return ui.div()
        labels = list(selected_images_labels())
        imgs = selected_images_thresholded() or initial_image() or []
        if imgs:
            ny, nx = np.shape(imgs[0])
        else:
            ny, nx = 128, 128
        picked = _picked_image("dn_active_image", len(labels))
        return ui.div(
            ui.div(
                "Per-image transform (click an image to edit it):",
                style="font-weight: bold; margin-bottom: 4px;",
            ),
            *[
                _transformation_card_per_image(
                    i, label, int(ny), int(nx), visible=(i == picked)
                )
                for i, label in enumerate(labels)
            ],
            style="display: flex; flex-direction: column; gap: 4px; margin-bottom: 0;",
        )

    @render.ui
    def dn_csym_card():
        """Csym, rendered server-side so it arrives with twist and rise."""
        return ui.card(
            ui.card_header("Csym"),
            ui.input_numeric(
                "dn_csym",
                "n",
                value=1,
                min=1,
                step=1,
                width="70px",
                update_on="blur",
            ),
        )

    @render.ui
    def dn_twist_card():
        return ui.card(
            ui.card_header("Twist (deg)"),
            ui.div(
                helicon.shiny.range_slider(
                    "dn_twist_range",
                    "min \u2013 max",
                    # the twists of most filaments; double-click an end of the
                    # slider to type a wider bound
                    min=0.1,
                    max=2.0,
                    value=(0.1, 2.0),
                    step=0.01,
                    width="230px",
                ),
                ui.input_numeric(
                    "dn_twist_step",
                    "step",
                    value=0.1,
                    step=0.1,
                    width="70px",
                    update_on="blur",
                ),
                ui.panel_conditional(
                    "(input['dn_twist_range'] || [0, 1])[0] === (input['dn_twist_range'] || [0, 1])[1] && (input['dn_rise_range'] || [0, 1])[0] === (input['dn_rise_range'] || [0, 1])[1]",
                    ui.input_radio_buttons(
                        "dn_twisting_handedness",
                        "Reconstruct with:",
                        [
                            "Left-handed twisting (force negative twist)",
                            "Right-handed twisting (force positive twist)",
                        ],
                    ),
                ),
                style="display: flex; flex-direction: row; align-items: flex-start; gap: 10px; margin-bottom: 0",
            ),
        )

    @render.ui
    def dn_rise_card():
        return ui.card(
            ui.card_header("Rise (A)"),
            ui.div(
                helicon.shiny.range_slider(
                    "dn_rise_range",
                    "min \u2013 max",
                    min=0.1,
                    max=10.0,
                    value=(4.75, 4.75),
                    step=0.01,
                    width="230px",
                ),
                ui.input_numeric(
                    "dn_rise_step",
                    "step",
                    value=0.1,
                    step=0.01,
                    width="70px",
                    update_on="blur",
                ),
                style="display: flex; flex-direction: row; align-items: flex-start; gap: 10px; margin-bottom: 0",
            ),
        )

    @render.ui
    def dn_show_run_button():
        return ui.input_action_button(
            "dn_run_denovo3D",
            run_button_text(),
            class_="btn-primary",
        )

    def _dn_map_for_download():
        """The reconstructed map and its voxel size, as downloaded."""
        req(len(reconstruction_results()) == 1)
        result = reconstruction_results()[0]
        imgs = all_images()
        req(imgs is not None)
        if isinstance(imgs.data, np.ndarray):
            if len(imgs.data.shape) < 3:
                input_image_shape = imgs.data.shape
            else:
                input_image_shape = imgs.data.shape[-2:]
        else:
            image_index = int(result[2][2]) - 1
            input_image_shape = imgs.data[image_index].shape

        compact_apix = _input_or("dn_apix", apix_rv()) * max(1, input.dn_binning())
        return _prepare_download_map(
            result,
            match_input_box=input.dn_match_input_box(),
            input_image_shape=input_image_shape,
            input_apix=imgs.apix,
            compact_apix=compact_apix,
            cpu=input.dn_cpu(),
            box_size=input.dn_download_box_size(),
            apix=input.dn_download_apix(),
        )

    @render.download(
        filename="helicon_denovo3d_reconstructed_map.mrc",
    )
    def dn_download_map():
        rec3d_map, apix = _dn_map_for_download()

        with tempfile.NamedTemporaryFile(suffix=".mrc") as temp:
            with mrcfile.new(temp.name, overwrite=True) as mrc:
                mrc.set_data(rec3d_map)
                mrc.voxel_size = apix
            with open(temp.name, "rb") as file:
                yield file.read()

    @render.download(filename="helicon_denovo3d_stitched_image.mrc")
    def dn_download_stitched():
        images = stitched_image_displayed()
        req(len(images))
        # the images the stitch was made from were binned by this much
        apix = _input_or("dn_apix", apix_rv()) * max(1, _input_or("dn_binning", 1))
        with tempfile.NamedTemporaryFile(suffix=".mrc") as temp:
            with mrcfile.new(temp.name, overwrite=True) as mrc:
                mrc.set_data(np.asarray(images[0], dtype=np.float32))
                mrc.voxel_size = apix
            with open(temp.name, "rb") as file:
                yield file.read()

    def _dn_map_if_any():
        try:
            return _dn_map_for_download()
        except (SilentException, ValueError):
            return None

    map_viewers.register(input, session, "dn_map_view", _dn_map_if_any, "denovo3d_map")

    @render.ui
    def dn_download_map_section():
        res = reconstruction_results()
        req(len(res) == 1)
        req(res[0][1] is not None and res[0][1][3] is not None)
        from htmltools import tags

        return map_viewers.button_row(
            tags.a(
                "Download reconstructed map",
                id=session.ns("dn_download_map"),
                class_="btn btn-primary shiny-download-link",
                href="",
                target="_blank",
            ),
            session,
            "dn_map_view",
            justify="center",
            style="margin-top: 10px;",
            button_class="btn-primary",
        )

    # ── Render: scores plot ──────────────────────────────────────────

    @render.ui
    def dn_scores_plot():
        res = reconstruction_results()
        scan = scan_results()
        picked = None
        # After a candidate has been reconstructed the displayed result is that one
        # alone: the candidates stay on screen, with it marked, to click another.
        if len(res) <= 1 and len(scan) > 1:
            if len(res) == 1:
                picked = (float(res[0][2][5]), float(res[0][2][6]))
            res = scan
        fig = _scores_figure(res, picked)
        if fig is None:
            return ui.div()
        return _fig_to_html(fig, click_input=session.ns("dn_pick_candidate"))

    # ── Render: reconstructed projections ────────────────────────────

    @render.ui
    def dn_reconstructed_projections():
        req(len(reconstructed_projection_images()))
        img_list = reconstructed_projection_images()
        label_list = reconstructed_projection_labels()

        pairs = []
        for img, label_value in zip(img_list, label_list):
            img_enc = helicon.encode_numpy(img)
            label_value = str(label_value)
            pairs.extend(
                [
                    ui.div(
                        {"class": "label-row", "style": "margin: 10px 0;"},
                        ui.h4(label_value),
                    ),
                    ui.div(
                        {
                            "class": "image-row",
                            "style": "max-height: 100vh; overflow-y: auto; display: flex; flex-direction: column; align-items: left; margin-bottom: 5px",
                        },
                        ui.img(
                            {"src": img_enc, "style": "max-width: 100%; height: auto;"}
                        ),
                    ),
                ]
            )
        return ui.div(pairs)

    # ══════════════════════════════════════════════════════════════════
    # Reactive effects: data loading
    # ══════════════════════════════════════════════════════════════════

    @reactive.effect
    @reactive.event(input.dn_input_mode_images)
    def _reset_input_data_ui():
        input_data.set(None)
        ui.update_checkbox("dn_is_3d", value=False)
        map_symmetrized.set(None)
        map_xyz_projections.set(None)
        selected_images_thresholded_rotated_shifted_cropped.set(None)

    @reactive.effect
    @reactive.event(input.dn_input_mode_images, input.dn_upload_images)
    def _get_image_from_upload():
        req(input.dn_input_mode_images() == "upload")
        fileinfo = input.dn_upload_images()
        req(fileinfo)
        image_file = fileinfo[0]["datapath"]

        if image_file.split(".")[-1] == "star":
            # the rows name image paths this server must read; on a hosting
            # service the visitor's files are not here
            if deployment.refuse_server_mode():
                return
            df = helicon.star2dataframe(str(image_file))
            indices = range(len(df))
            if "rlnHelixImageName" in df.columns:
                data = []

                for i in indices:
                    imageFile = pathlib.Path(df.loc[i, "rlnHelixImageName"])
                    with mrcfile.open(imageFile) as mrc:
                        apix = round(float(mrc.voxel_size.x), 4)
                        data.append(mrc.data)
                is_3d = False
                emdb_id = None
                is_amyloid = False
            else:
                try:
                    data, apix = denovo3d_pipeline.get_images_from_file(image_file)
                except Exception:
                    logger.error("Failed to read uploaded images", exc_info=True)
                    ui.modal_show(
                        ui.modal(
                            f"failed to read the uploaded 2D images from {fileinfo[0]['name']}",
                            title="File upload error",
                            easy_close=True,
                            footer=None,
                        )
                    )
                    return
                emdb_id = helicon.get_emdb_id(fileinfo[0]["name"])
                is_3d = emdb_id or denovo3d_pipeline.is_map(
                    image_file, data, fileinfo[0]["name"]
                )
                is_amyloid = helicon.is_amyloid(emdb_id)
        else:
            try:
                data, apix = denovo3d_pipeline.get_images_from_file(image_file)
            except Exception:
                logger.error("Failed to read uploaded images", exc_info=True)
                ui.modal_show(
                    ui.modal(
                        f"failed to read the uploaded 2D images from {fileinfo[0]['name']}",
                        title="File upload error",
                        easy_close=True,
                        footer=None,
                    )
                )
                return
            emdb_id = helicon.get_emdb_id(fileinfo[0]["name"])
            is_3d = emdb_id or denovo3d_pipeline.is_map(
                image_file, data, fileinfo[0]["name"]
            )
            is_amyloid = helicon.is_amyloid(emdb_id)

        d = helicon.DotDict(
            data=data, apix=apix, emdb_id=emdb_id, is_3d=is_3d, is_amyloid=is_amyloid
        )
        input_data.set(d)
        ui.update_checkbox("dn_is_3d", value=is_3d)

    @reactive.effect
    @reactive.event(input.dn_input_mode_images, input.dn_url_images)
    def _get_images_from_url():
        req(input.dn_input_mode_images() == "url")
        req(len(input.dn_url_images()) > 0)
        if deployment.refuse_local_path(input.dn_url_images()):
            return
        _load_images(input.dn_url_images())

    @reactive.effect
    @reactive.event(input.dn_input_mode_images, input.dn_server_images)
    def _get_images_from_server():
        req(input.dn_input_mode_images() == "server")
        req(len(input.dn_server_images().strip()) > 0)
        if deployment.refuse_server_mode():
            return
        _load_images(input.dn_server_images().strip())

    def _load_images(url):
        """Read the 2D images (or a 3D map) from a URL or a server file."""
        try:
            data, apix = denovo3d_pipeline.get_images_from_url(url)
        except Exception as e:
            # one line, as the other tabs do: a failed download (an unreachable
            # example host) is reported in the popup, it is not a bug to trace
            logger.error("Failed to read images from %s: %s", url, e)
            ui.modal_show(
                ui.modal(
                    f"failed to read 2D images from {url}",
                    title="File download error",
                    easy_close=True,
                    footer=None,
                )
            )
            return
        emdb_id = helicon.get_emdb_id(url)
        is_3d = emdb_id or denovo3d_pipeline.is_map(url, data)
        is_amyloid = helicon.is_amyloid(emdb_id)
        d = helicon.DotDict(
            data=data, apix=apix, emdb_id=emdb_id, is_3d=is_3d, is_amyloid=is_amyloid
        )
        input_data.set(d)
        ui.update_checkbox("dn_is_3d", value=is_3d)

    @reactive.effect
    @reactive.event(input.dn_randomize_emdb_id)
    def _randomize_emdb_id():
        emdb = helicon.dataset.EMDB()
        ids = emdb.amyloid_atlas_ids()
        ui.update_text("dn_emdb_id", value=f"EMD-{random.choice(ids)}")

    @reactive.effect
    @reactive.event(input.dn_input_mode_images, input.dn_emdb_id)
    def _get_images_from_emdb():
        req(input.dn_input_mode_images() == "emdb")
        emdb_id = input.dn_emdb_id()
        req(len(emdb_id) > 0)
        try:
            data, apix = denovo3d_pipeline.get_images_from_emdb(emdb_id=emdb_id)
        except Exception:
            logger.error("Failed to obtain map from EMDB", exc_info=True)
            ui.modal_show(
                ui.modal(
                    f"failed to obtain {emdb_id} map from EMDB",
                    title="File download error",
                    easy_close=True,
                    footer=None,
                )
            )
            return
        is_amyloid = helicon.is_amyloid(emdb_id)
        d = helicon.DotDict(
            data=data, apix=apix, emdb_id=emdb_id, is_3d=True, is_amyloid=is_amyloid
        )
        input_data.set(d)
        ui.update_checkbox("dn_is_3d", value=True)

    @reactive.effect
    @reactive.event(input_data)
    def _update_all_images_from_2d():
        req(input_data())
        req(len(input_data().data))
        if input_data().is_3d:
            all_images.set(None)
        else:
            d = helicon.DotDict(data=input_data().data, apix=input_data().apix)
            all_images.set(d)

    @reactive.effect
    @reactive.event(input.dn_is_3d)
    def _update_input_data_is_3d():
        req(input_data())
        d = input_data()
        d.is_3d = input.dn_is_3d()
        d2 = helicon.DotDict(d)
        input_data.set(d2)

    @reactive.effect
    @reactive.event(input_data)
    def _get_xyz_projections():
        req(input_data())
        req(len(input_data().data))
        if input_data().is_3d:
            proj_xyz = denovo3d_pipeline.generate_xyz_projections(
                input_data().data,
                is_amyloid=input_data().is_amyloid,
                apix=input_data().apix,
            )
            map_xyz_projections.set(proj_xyz)
        else:
            map_xyz_projections.set(None)

    @reactive.effect
    @reactive.event(input.dn_symmetrization_projection)
    def _update_all_images_from_3d():
        req(input_data())
        req(len(input_data().data))
        req(input_data().is_3d)
        m = denovo3d_pipeline.symmetrize_transform_map(
            data=input_data().data,
            apix=input.dn_input_apix(),
            twist_degree=input.dn_input_twist(),
            rise_angstrom=input.dn_input_rise(),
            csym=input.dn_input_csym(),
            new_size=(
                input.dn_output_length(),
                input.dn_output_width(),
                input.dn_output_width(),
            ),
            new_apix=input.dn_output_apix(),
            axial_rotation=input.dn_output_axial_rotation(),
            tilt=input.dn_output_tilt(),
        )
        map_symmetrized.set(m)
        proj = np.transpose(m.sum(axis=-1))[:, ::-1]
        proj = proj[np.newaxis, :, :]

        def _add_noise(image, noise, thres=1e-3):
            sigma = np.std(image[image > thres])
            image += np.random.normal(scale=sigma * noise, size=image.shape)
            return image

        if input.dn_gauss_noise_std() > 0:
            proj[0, :, :] = _add_noise(proj[0, :, :], input.dn_gauss_noise_std())

        d = helicon.DotDict(data=proj, apix=input.dn_output_apix())
        all_images.set(d)

    # ══════════════════════════════════════════════════════════════════
    # Reactive effects: image display & selection
    # ══════════════════════════════════════════════════════════════════

    @reactive.effect(priority=100)
    def _seed_crop_sizes_from_images():
        """Start the crop controls at the full image, not the 32/256 defaults.

        On the joint route the per-image cards read these reactive values for
        their initial Vertical/Horizontal crop, and there is no shared card to
        have corrected them first.
        """
        imgs = initial_image()
        req(len(imgs))
        ny, nx = np.shape(imgs[0])
        if vertical_crop_size_rv() > ny or vertical_crop_size_rv() < 32:
            vertical_crop_size_rv.set(int(ny) // 2 * 2)
        if horizontal_crop_size_rv() > nx:
            horizontal_crop_size_rv.set(int(nx) // 2 * 2)

    @reactive.effect(priority=100)
    def _seed_apix_from_images():
        """Keep apix_rv current from the loaded stack.

        Same reason as the threshold above: on the joint route there is no
        shared Pixel size control to sync this back, and the per-image cards
        read it for their starting value.
        """
        imgs = all_images()
        req(imgs is not None)
        apix = round(float(imgs.apix), 4)
        if apix > 0 and apix_rv() != apix:
            apix_rv.set(apix)

    @reactive.effect
    @reactive.event(all_images, input.dn_ignore_blank)
    def _get_displayed_images():
        if all_images() is None:
            displayed_images.set([])
            return
        req(len(all_images().data))
        data = all_images().data
        apix = all_images().apix
        if isinstance(data, np.ndarray):
            if len(data.shape) < 3:
                data = np.expand_dims(data, axis=0)
        n = len(data)
        if n:
            ny, nx = data[0].shape[:2]
            images = [data[i] for i in range(n)]
            display_seq_all = np.arange(n, dtype=int)
            if input.dn_ignore_blank():
                included = [
                    display_seq_all[i]
                    for i in range(n)
                    if np.max(images[display_seq_all[i]])
                    > np.min(images[display_seq_all[i]])
                ]
                images = [images[i] for i in included]
            else:
                included = list(display_seq_all)
            image_labels = [f"{i+1}" for i in included]
            title = f"{len(images)}/{n} images|{nx}x{ny}|{apix}\u00c5/pixel|length={round(nx*apix):,}\u00c5"
        else:
            included = []
            images = []
            image_labels = []
            title = ""
        displayed_image_ids.set(included)
        displayed_images.set(images)
        displayed_image_title.set(title)
        displayed_image_labels.set(image_labels)

    @reactive.effect
    @reactive.event(displayed_images)
    def _update_binning_default():
        req(len(displayed_images()))
        all_shapes = [img.shape for img in displayed_images()]
        max_dim = max([max(s) for s in all_shapes])
        suggested = max(1, int(np.ceil(max_dim / 256)))
        try:
            current = input.dn_binning()
        except Exception:
            logger.debug("dn_binning input not ready, defaulting to 1")
            current = 1
        if current != suggested:
            ui.update_numeric("dn_binning", value=suggested)

    @reactive.effect
    @reactive.event(
        input.dn_select_image,
        displayed_images,
        input.dn_lp_angst,
        input.dn_hp_angst,
        input.dn_binning,
    )
    def _on_image_selected():
        imgs = displayed_images()
        if not imgs:
            return
        sel = input.dn_select_image()
        if not sel:
            selected_images_original.set([])
            selected_images_labels.set([])
            return

        stitched_image_displayed.set([])
        stitched_image_labels.set([])
        stitched_image_links.set([])

        images = [imgs[i] for i in sel]

        try:
            apix = input.dn_apix()
        except Exception:
            logger.debug("dn_apix input not ready, falling back to all_images().apix")
            apix = round(all_images().apix, 4)

        try:
            binning = input.dn_binning()
        except Exception:
            logger.debug("dn_binning input not ready, defaulting to 1")
            binning = 1
        if binning and binning > 1:
            from skimage.transform import rescale

            images = [
                rescale(
                    img,
                    1.0 / binning,
                    anti_aliasing=True,
                    order=3,
                    preserve_range=True,
                )
                for img in images
            ]
            apix = apix * binning

        do_filtering = False
        low_pass_fraction = -1
        high_pass_fraction = -1
        try:
            lp = input.dn_lp_angst()
            hp = input.dn_hp_angst()
        except Exception:
            logger.debug(
                "dn_lp_angst/dn_hp_angst inputs not ready, disabling filtering"
            )
            lp = -1
            hp = -1
        if lp and lp > 0:
            low_pass_fraction = 2 * apix / lp
            do_filtering = True
        if hp and hp > 0:
            high_pass_fraction = 2 * apix / hp
            do_filtering = True
        if do_filtering:
            images = [
                helicon.low_high_pass_filter(
                    img,
                    low_pass_fraction=low_pass_fraction,
                    high_pass_fraction=high_pass_fraction,
                )
                for img in images
            ]

        selected_images_original.set(images)
        selected_images_labels.set([displayed_image_labels()[i] for i in sel])
        reconstruction_results.set([])
        scan_results.set([])

    @reactive.effect
    @reactive.event(selected_images_original)
    def _clear_per_image_transforms():
        """Per-image transforms belong to one selection; drop them on a change.

        A new selection of the same size would otherwise silently inherit the
        previous images' rotations, which the length check cannot catch.

        Keyed on the selection only, never the mode: the joint and automatic
        stitch routes both use these values, so clearing them on a mode change
        threw away the auto-transform just as the automatic stitch was about to
        compose with it -- which left every image's rotation coming out as the
        small registration residual alone.
        """
        per_image_transforms.set([])

    @reactive.effect
    @reactive.event(selected_images_original)
    def _clear_autostitch_transfer():
        """Drop a transferred layout when the selection changes.

        Deliberately keyed on the selection alone, not on the mode: the whole
        point of the transfer is to survive the switch from automatic to manual
        stitching, so clearing it on a mode change would erase it moments before
        the manual card reads it.
        """
        autostitch_transforms.set([])

    @reactive.effect
    @reactive.event(multi_mode_rv)
    def _discard_stitch_on_mode_change():
        """Any change of route discards the stitched image.

        A stitch made by one route is not a valid starting state for another.
        Left in place it keeps standing in for the selection: the joint search
        would quietly run on one stitched image instead of the several that were
        picked, and switching between the stitch routes showed a composite that
        the other route's controls did not describe.

        Each route therefore starts again from the individual images.
        """
        if len(stitched_image_displayed()):
            stitched_image_displayed.set([])
            stitched_image_labels.set([])
            stitched_image_links.set([])
        if autostitch_report():
            autostitch_report.set({})

    @reactive.effect
    @reactive.event(
        selected_images_original,
        stitched_image_displayed,
        multi_mode_rv,
        ignore_init=False,
    )
    def _set_initial_image():
        req(len(selected_images_original()))
        # What the threshold/transform/crop chain operates on:
        #   - a stitched image, once made, replaces the selection entirely;
        #   - the joint and automatic-stitch routes both need every selected
        #     image auto-transformed, so the whole selection goes through;
        #   - manual stitching before stitching has nothing to show yet, since
        #     running the selection through this chain individually is not what
        #     that route does.
        if len(stitched_image_displayed()):
            initial_image.set(stitched_image_displayed())
        elif _stitching_active():
            initial_image.set([])
        else:
            initial_image.set(selected_images_original())
        new_initial_image.set(True)

    # ══════════════════════════════════════════════════════════════════
    # Reactive effects: thresholding & transformation
    # ══════════════════════════════════════════════════════════════════

    # Plain effect: dn_img_negate belongs to the shared card, which the joint
    # route replaces with per-image cards, so naming it here would abort this
    # effect and leave threshold_rv at its 0.0 default -- which the per-image
    # cards then read as their starting Threshold.
    @reactive.effect(priority=100)
    def _update_threshold_scale():
        req(len(initial_image()))
        images = initial_image()
        if _input_or("dn_img_negate", img_negate_rv()):
            images = [-img for img in images]
        min_val = float(np.min([np.min(img) for img in images]))
        max_val = float(np.max([np.max(img) for img in images]))
        step_val = (max_val - min_val) / 100
        from skimage.filters import threshold_otsu

        thresh_value = float(np.median([threshold_otsu(img) for img in images]))
        # Set the reactive value directly, not only the input: the shared card
        # that used to sync it back does not exist on the joint route, and the
        # per-image cards seed their Threshold from this value.
        threshold_rv.set(round(thresh_value, 3))
        ui.update_numeric(
            "dn_threshold",
            value=round(thresh_value, 3),
            min=round(min_val, 3),
            max=round(max_val, 3),
            step=round(step_val, 3),
        )

    def _prepare_image(i, img, threshold=True):
        """Apply image *i*'s input options: negate, threshold, transpose, flip.

        ``threshold=False`` skips only the thresholding and keeps everything
        else, which is what automatic stitching resamples from. Thresholding
        flattens the background to a constant, so compositing thresholded
        images yields a stitched image with a dead flat background instead of
        the raw noise -- unlike every other view in the tab, and unlike manual
        stitching, which composites the untouched originals. The geometric
        options have to stay either way: the auto-transform's rotation and
        shift were measured through them, so dropping them would invalidate
        the transform being composed on top.
        """
        work = -img if _param("negate", i, False) else img
        if threshold:
            work = helicon.threshold_data(
                work, thresh_value=_param("threshold", i, threshold_rv())
            )
        if _param("transpose", i, False):
            work = np.transpose(work)
        if _param("flip", i, False):
            work = np.fliplr(work)
        return work

    # Plain effect, not reactive.event: in joint mode these settings live on
    # per-image controls, and naming a not-yet-created input in an event list
    # aborts the effect outright.
    @reactive.effect(priority=90)
    def _threshold_selected_images():
        images = initial_image()
        req(len(images))
        selected_images_thresholded.set(
            [_prepare_image(i, img) for i, img in enumerate(images)]
        )

    # Sync checkbox/reactive values
    @reactive.effect
    @reactive.event(input.dn_img_transpose)
    def _sync_transpose():
        if img_transpose_rv() != input.dn_img_transpose():
            img_transpose_rv.set(input.dn_img_transpose())

    @reactive.effect
    @reactive.event(input.dn_img_flip)
    def _sync_flip():
        if img_flip_rv() != input.dn_img_flip():
            img_flip_rv.set(input.dn_img_flip())

    @reactive.effect
    @reactive.event(input.dn_img_negate)
    def _sync_negate():
        if img_negate_rv() != input.dn_img_negate():
            img_negate_rv.set(input.dn_img_negate())

    @reactive.effect
    @reactive.event(input.dn_pre_rotation)
    def _sync_pre_rotation():
        if pre_rotation_rv() != input.dn_pre_rotation():
            pre_rotation_rv.set(input.dn_pre_rotation())

    @reactive.effect
    @reactive.event(input.dn_threshold)
    def _sync_threshold():
        if threshold_rv() != input.dn_threshold():
            threshold_rv.set(input.dn_threshold())

    @reactive.effect
    @reactive.event(input.dn_apix)
    def _sync_apix():
        if apix_rv() != input.dn_apix():
            apix_rv.set(input.dn_apix())

    @reactive.effect
    @reactive.event(input.dn_shift_y)
    def _sync_shift_y():
        if shift_y_rv() != input.dn_shift_y():
            shift_y_rv.set(input.dn_shift_y())

    @reactive.effect
    @reactive.event(input.dn_vertical_crop_size)
    def _sync_crop_y():
        if vertical_crop_size_rv() != input.dn_vertical_crop_size():
            vertical_crop_size_rv.set(input.dn_vertical_crop_size())

    @reactive.effect
    @reactive.event(input.dn_horizontal_crop_size)
    def _sync_crop_x():
        if horizontal_crop_size_rv() != input.dn_horizontal_crop_size():
            horizontal_crop_size_rv.set(input.dn_horizontal_crop_size())

    @reactive.effect
    @reactive.event(input.dn_auto_transform, threshold_rv)
    def _auto_transform():
        if skip_auto_transform():
            skip_auto_transform.set(False)
            return
        req(all_images())
        req(len(selected_images_thresholded()))
        images = selected_images_thresholded()
        ny = int(np.max([img.shape[0] for img in images]))
        nx = int(np.max([img.shape[1] for img in images]))

        if input_data().is_3d:
            estimate_rotation = False
            estimate_center = False
        else:
            estimate_rotation = True
            estimate_center = True

        auto = helix_transform.auto_transform(
            images,
            estimate_rotation=estimate_rotation,
            estimate_center=estimate_center,
            crop_factor=1.2 if input_data().is_3d else 2.0,
            method=input.dn_auto_method(),
        )
        tmp = np.array([(r, s, auto.diameter) for r, s in auto.per_image])
        diameter = auto.diameter
        crop_size = auto.crop_size

        if len(images) > 1:
            # Every class average sits at its own angle and height, and no
            # single value describes them: on ten good EMPIAR-10940 classes the
            # per-image rotations span -20.1 to +10.2 deg with a mean of -0.47,
            # so applying that mean leaves them 5.73 deg off horizontal on
            # average (worst 19.6) where per-image transforms give 0.06 (worst
            # 0.16). Keep the individual values and leave the shared Rotation
            # and Vertical shift boxes at zero, where they act as a common
            # nudge applied on top of each image's own transform.
            per_image_transforms.set([(float(r), float(s)) for r, s, _ in tmp])
            # The cards already exist, so update them in place rather than
            # re-rendering, which would discard the user's other edits.
            for i, (r, sh, _d) in enumerate(tmp):
                img_apix = _param("apix", i, apix_rv()) or 1.0
                ui.update_numeric(_pi_id("rot", i), value=round(float(r), 2))
                ui.update_numeric(_pi_id("dy", i), value=round(float(sh) * img_apix, 2))
                ui.update_numeric(_pi_id("vcrop", i), value=max(32, crop_size))
            rotation = 0.0
            shift_y = 0.0
        else:
            per_image_transforms.set([])
            rotation = float(tmp[0, 0])
            shift_y = float(tmp[0, 1]) * _input_or("dn_apix", apix_rv())

        apix = round(all_images().apix, 4)
        ui.update_numeric("dn_apix", value=apix, max=apix * 2)
        ui.update_numeric("dn_pre_rotation", value=round(rotation, 1))
        ui.update_numeric(
            "dn_shift_y",
            value=round(shift_y, 1),
            min=-crop_size * apix // 2,
            max=crop_size * apix // 2,
        )
        ui.update_numeric(
            "dn_vertical_crop_size",
            value=max(32, crop_size),
            min=min(32, int(diameter) // 2 * 2),
            max=ny // 2 * 2,
        )
        ui.update_numeric("dn_horizontal_crop_size", value=nx, min=32, max=nx // 2 * 2)

    @reactive.effect
    @reactive.event(input.dn_reset_transform)
    def _reset_transform():
        req(len(selected_images_thresholded()))
        images = selected_images_thresholded()
        ny = int(np.max([img.shape[0] for img in images]))
        nx = int(np.max([img.shape[1] for img in images]))
        per_image_transforms.set([])
        # no threshold at all: the lowest value of the images
        originals = initial_image()
        if _input_or("dn_img_negate", img_negate_rv()):
            originals = [-img for img in originals]
        threshold = round(float(np.min([np.min(img) for img in originals])), 3)
        if threshold_rv() != threshold:
            # the new threshold would start an auto transform that undoes this reset
            skip_auto_transform.set(True)
        threshold_rv.set(threshold)
        ui.update_numeric("dn_threshold", value=threshold)
        for i in range(len(images)):
            ui.update_numeric(_pi_id("threshold", i), value=threshold)
            ui.update_numeric(_pi_id("rot", i), value=0.0)
            ui.update_numeric(_pi_id("dy", i), value=0.0)
            ui.update_numeric(_pi_id("vcrop", i), value=ny // 2 * 2)
            ui.update_numeric(_pi_id("hcrop", i), value=nx // 2 * 2)
        ui.update_numeric("dn_pre_rotation", value=0.0)
        ui.update_numeric("dn_shift_y", value=0.0)
        ui.update_numeric("dn_vertical_crop_size", value=ny // 2 * 2)
        ui.update_numeric("dn_horizontal_crop_size", value=nx // 2 * 2)

    def _input_or(name, default=0.0):
        """Read a dynamically created input, or a default before it exists.

        Reading an unset input registers the dependency and then raises
        SilentException, so catching it here still means this effect re-runs
        once the input appears or the user changes it.
        """
        try:
            val = input[name]()
        except SilentException:
            return default
        return default if val is None else val

    # A plain effect, deliberately not reactive.event: the per-image inputs are
    # created dynamically, and reactive.event calls every dependency up front,
    # so naming an input that does not exist yet raises SilentException and
    # silently aborts the whole effect -- which left the transformed images
    # never being set, and so no gallery at all. An effect tracks whatever it
    # actually reads, which also means there is no cap on the image count.
    @reactive.effect
    def _transform_selected_images():
        images = selected_images_thresholded()
        req(len(images))
        per = per_image_transforms()
        if len(per) != len(images):
            per = [(0.0, 0.0)] * len(images)
        apix = _input_or("dn_apix", apix_rv()) or 1.0

        rotated = []
        for i, img in enumerate(images):
            img_apix = _param("apix", i, apix) or apix
            rotation = _param("rot", i, per[i][0])
            shift = _param("dy", i, per[i][1] * img_apix) / img_apix
            if rotation or shift:
                rotated.append(
                    helicon.transform_image(
                        image=img, rotation=rotation, post_translation=(shift, 0)
                    )
                )
            else:
                # Must stay on the thresholded image: the originals would
                # silently drop the thresholding, and for a stitched image they
                # are the wrong images entirely.
                rotated.append(img)
        selected_images_thresholded_rotated_shifted.set(rotated)

    @reactive.effect
    def _crop_selected_images():
        images = selected_images_thresholded_rotated_shifted()
        req(len(images))
        cropped = []
        for i, img in enumerate(images):
            ny, nx = img.shape
            crop_ny = int(_param("vcrop", i, vertical_crop_size_rv()) or ny)
            crop_nx = int(_param("hcrop", i, horizontal_crop_size_rv()) or nx)
            if crop_ny < ny or crop_nx < nx:
                cropped.append(
                    helicon.crop_center(img, shape=(min(ny, crop_ny), min(nx, crop_nx)))
                )
            else:
                cropped.append(img)
        selected_images_thresholded_rotated_shifted_cropped.set(cropped)

    # ══════════════════════════════════════════════════════════════════
    # Reactive effects: multi-image stitching
    # ══════════════════════════════════════════════════════════════════

    @reactive.effect
    @reactive.event(selected_images_rotated_shifted)
    def _update_transformed_images_displayed():
        req(len(selected_images_rotated_shifted()))
        image_work = _combine_images_for_display(selected_images_rotated_shifted())
        transformed_images_displayed.set([image_work])
        transformed_images_labels.set(["Selected images:"])
        transformed_images_links.set([""])

    @reactive.effect
    @reactive.event(input.dn_undo_stitch)
    def _undo_auto_stitch():
        """Discard the stitched image and go back to the individual images."""
        stitched_image_displayed.set([])
        stitched_image_labels.set([])
        stitched_image_links.set([])
        autostitch_report.set({})

    # Auto Stitch registers every pair of images: seconds to minutes. The
    # registration and the composite run in a worker thread (background_task),
    # so the event loop every session shares stays free.

    def _auto_stitch_work(job, progress):
        images, originals, auto = job["images"], job["originals"], job["auto"]
        # Every pair is registered twice (polarity, then rotation and shifts)
        # and every image once per refinement round, so the count is knowable
        # up front and the bar can be honest about how far along it is.
        n_jobs = stitch.n_registration_jobs(len(images))
        done = [0]

        def _tick(label):
            done[0] += 1
            # the bar runs 0-1: its length is set before the count is known
            progress.set(
                done[0] / max(n_jobs, 1),
                message=f"Registering: {done[0]}/{n_jobs}",
                detail=label,
            )

        progress.set(0, message=f"Registering: 0/{n_jobs}", detail="starting ...")
        res = stitch.stitch_images(
            images,
            axis="x",
            originals=originals,
            auto=auto,
            extend=job["extend"],
            progress=_tick,
        )
        if res.image is None:
            return None
        stitched, composed, transforms = res.image, res.composed, res.transforms
        diagnostics, extension = res.diagnostics, res.extension

        # Convert into what the manual sliders mean. Their x value is a
        # correction from an end-to-end tiled layout, not an absolute position,
        # so the tiled offset has to come back out.
        width = int(np.shape(originals[0])[1]) if len(originals) else 0
        placed_dx = [c["dx"] for c in composed if c["connected"]]
        base = min(placed_dx) if placed_dx else 0.0
        transferred = []
        for i, (c, t) in enumerate(zip(composed, transforms)):
            transferred.append(
                dict(
                    flip_x=bool(t.get("flip_x", False)),
                    flip_y=bool(t.get("flip_y", False)),
                    rotation=float(c["rotation"]),
                    shift_y=float(c["shift_y"]),
                    shift_x=float(c["dx"] - base - i * width),
                    connected=bool(c["connected"]),
                )
            )
        report = dict(diagnostics)
        report.update(extension)
        report.update(
            n_images=len(images),
            n_possible=len(images) * (len(images) - 1) // 2,
        )
        result = np.asarray(stitched, dtype=np.float32)
        if result.std() > 0:
            result = (result - result.mean()) / result.std()
            result = result / max(abs(result.max()), 1e-6)
        return transferred, report, result

    def _auto_stitch_apply(job, out):
        if out is None:
            logger.warning("automatic stitching produced no image")
            return
        transferred, report, result = out
        autostitch_transforms.set(transferred)
        autostitch_report.set(report)
        logger.info(
            "auto stitch: %d/%d pairs, %d placed, span %.2fx, trustworthy=%s",
            report.get("n_pairs", 0),
            report["n_possible"],
            report.get("n_connected", 0),
            report.get("span_gain", 1.0),
            report.get("trustworthy"),
        )
        stitched_image_displayed.set([result])
        stitched_image_labels.set([""])
        stitched_image_links.set([""])

    def _auto_stitch_error(job, e):
        logger.error("automatic stitching failed", exc_info=e)
        ui.modal_show(
            ui.modal(
                "Automatic registration failed; see the log for details.",
                title="Auto Stitch",
                easy_close=True,
                footer=None,
            )
        )

    auto_stitch_task = helicon.shiny.background_task(
        "dn_auto_stitch",
        _auto_stitch_work,
        _auto_stitch_apply,
        _auto_stitch_error,
        progress_max=1,
        session=session,
        label="Auto Stitch",
    )

    @reactive.effect
    @reactive.event(input.dn_auto_stitch)
    def _auto_stitch_images():
        """Register the selected images to each other and composite them.

        Registration runs on the *auto-transformed* images, which are already
        near horizontal and centred, so only a small residual remains to be
        found and the search stays tight and reliable. The transforms are then
        composed with the auto-transform and applied once to the originals, so
        the composite is interpolated a single time rather than twice.
        """
        # The auto-transformed, cropped images -- not selected_images_thresholded,
        # which is thresholded but NOT yet rotated or centred. Registering those
        # would hand a tight rotation search images still tilted by up to ten
        # degrees, and then compose the auto-transform on top of a registration
        # that had already tried to absorb it.
        images = selected_images_thresholded_rotated_shifted_cropped()
        req(len(images) > 1)
        # Resample from the *unthresholded* images. Registration wants the
        # threshold -- it suppresses the background that would otherwise
        # dominate the correlation -- but the composite must not carry it, or
        # the stitched image comes out with a flat background instead of the
        # raw noise the inputs actually have. Manual stitching composites the
        # untouched originals, and this is the same thing.
        originals = [
            _prepare_image(i, img, threshold=False)
            for i, img in enumerate(initial_image())
        ]
        if len(originals) != len(images):
            originals = images

        per = per_image_transforms()
        if len(per) != len(images):
            per = [(0.0, 0.0)] * len(images)
        apix = _input_or("dn_apix", apix_rv()) or 1.0
        # What auto-transform applied, per image, so it can be folded back in.
        auto = [
            (
                _param("rot", i, per[i][0]),
                _param("dy", i, per[i][1] * apix) / apix,
            )
            for i in range(len(images))
        ]
        auto_stitch_task.invoke(
            dict(
                images=list(images),
                originals=originals,
                auto=auto,
                extend=bool(_input_or("dn_stitch_extend", True)),
            )
        )

    @reactive.effect
    @reactive.event(input.dn_perform_stitching)
    def _update_stitched_image_displayed():
        """Composite the manually placed images.

        Placed directly rather than through ITK's montage: that expects a
        regular grid of tiles and infers the grid from the positions, so it
        fails outright once the images overlap substantially -- which is
        exactly what a layout transferred from the automatic stitch looks like
        (four 128 px images spanning 172 px). It raised

            ITK ERROR: Axis sizes: [2, 1] current index: [0, 1]

        for four images in a row. Compositing here also means the two stitch
        routes combine their images the same way, so a transferred layout
        reproduces the automatic result instead of merely approximating it.
        """
        images = selected_images_rotated_shifted()
        req(len(images))
        x_positions = _image_stitching_x_positions(
            images, transformed_images_x_offsets()
        )
        # The per-image effects have already applied flip, rotation and dy, so
        # only the placement is left.
        placed = [
            dict(
                psi=0.0, dy=0.0, dx=float(x), flip_x=False, flip_y=False, connected=True
            )
            for x in x_positions
        ]
        result, _coverage = stitch.composite(images, placed)
        if result is None:
            logger.warning("manual stitching produced no image")
            return

        result = np.asarray(result, dtype=np.float32)
        if result.std() > 0:
            result = (result - result.mean()) / result.std()
            result = result / max(abs(result.max()), 1e-6)
        stitched_image_displayed.set([result])
        stitched_image_labels.set([""])
        stitched_image_links.set([""])

    # ══════════════════════════════════════════════════════════════════
    # Reactive effects: reconstruction
    # ══════════════════════════════════════════════════════════════════

    @reactive.effect
    @reactive.event(
        input.dn_twist_range,
        input.dn_rise_range,
        input.dn_select_image,
    )
    def _update_run_button_label():
        tw_lo, tw_hi = input.dn_twist_range()
        rs_lo, rs_hi = input.dn_rise_range()
        if tw_lo != tw_hi or rs_lo != rs_hi:
            run_button_text.set("Search Parameters")
        else:
            run_button_text.set("Reconstruct 3D map")

    @reactive.effect
    @reactive.event(input.dn_run_denovo3D)
    def _run_denovo3D_reconstruction():
        _start_reconstruction()

    def _start_reconstruction(pair=None):
        """Search the twist/rise ranges, or reconstruct the map of one pair.

        Parameters
        ----------
        pair : tuple of float, optional
            ``(twist, rise)`` to reconstruct a 3D map for, as clicked on the
            candidates; the ranges are not read then. Without it the ranges of the
            inputs are searched (and a range of one value gives the map too).
        """
        images = selected_images_thresholded_rotated_shifted_cropped()
        req(len(images) > 0)

        binning_factor = max(1, getattr(input, "dn_binning", lambda: 1)())
        # Pixel size is per-image in joint mode, so each task carries its own.
        apix_per_image = [
            _param("apix", i, apix_rv()) * binning_factor for i in range(len(images))
        ]
        apix_binned = apix_per_image[0]

        imageFile = selected_images_title().strip(":")
        labels = list(selected_images_labels())
        if len(labels) != len(images):
            # A stitched image collapses the selection into one image
            labels = [f"Stitched: {'+'.join(str(l) for l in labels)}"][: len(images)]

        log = _denovo3d_logger()

        # Build twist/rise parameter grid
        twist_min, twist_max = input.dn_twist_range()
        rise_min, rise_max = input.dn_rise_range()
        if (
            input.dn_twisting_handedness()
            == "Left-handed twisting (force negative twist)"
            and twist_max == twist_min
        ):
            twists = [np.negative(np.abs(twist_max))]
        elif (
            input.dn_twisting_handedness()
            == "Right-handed twisting (force positive twist)"
            and twist_max == twist_min
        ):
            twists = [np.abs(twist_max)]
        else:
            if twist_min < twist_max:
                twists = np.arange(
                    twist_min,
                    twist_max + input.dn_twist_step() / 2,
                    input.dn_twist_step(),
                )
            else:
                twists = [twist_min]

        if rise_min < rise_max:
            rises = np.arange(
                rise_min,
                rise_max + input.dn_rise_step() / 2,
                input.dn_rise_step(),
            )
        else:
            rises = [rise_min]

        tr_pairs = list(itertools.product(twists, rises))
        if pair is not None:
            tr_pairs = [pair]
        n_pairs = len(tr_pairs)
        return_3d = n_pairs == 1
        n_cpu = input.dn_cpu()
        n_jobs = n_pairs * len(images)
        n_threads_per_job = max(1, n_cpu // max(1, n_jobs))

        if input.dn_target_apix2d() > apix_binned:
            target_apix2d_overwrite = input.dn_target_apix2d()
        else:
            target_apix2d_overwrite = -1
        if input.dn_target_apix3d() > apix_binned:
            target_apix3d_overwrite = input.dn_target_apix3d()
        else:
            target_apix3d_overwrite = -1

        tasks = []
        for ti, t in enumerate(tr_pairs):
            twist, rise = t
            twist = np.round(helicon.set_to_periodic_range(twist, min=-180, max=180), 6)
            csym = input.dn_csym()
            apix = apix_binned
            tilt = 0
            tilt_min = 0
            tilt_max = 0
            psi = 0
            psi_range_val = 0
            dy = 0
            dy_range_val = 0
            reconstruct_length = input.dn_reconstruct_length_rise() * rise

            # A search cares only about the score; a single pair means the user
            # wants the map, and the same solver is not best for both.
            algorithm = dict(
                model=(
                    input.dn_rec_algorithm() if return_3d else input.dn_lr_algorithm()
                ),
                l1_ratio=input.dn_lr_l1_ratio(),
            )
            if input.dn_lr_alpha() >= 0:
                algorithm["alpha"] = input.dn_lr_alpha()

            if abs(twist) < 0.01:
                log.warning(f"WARNING: twist={round(twist, 3)} ignored (too small)")
                continue
            if abs(rise) < 0.01:
                log.warning(f"WARNING: rise={round(rise, 3)} ignored (too small)")
                continue

            for img_i, (data, imageIndex) in enumerate(zip(images, labels)):
                apix = apix_per_image[img_i]
                ny, nx = data.shape
                tube_length = nx * apix
                tube_diameter = ny * apix
                if abs(rise) >= tube_length / 2:
                    log.warning(f"WARNING: rise={round(rise, 3)} ignored (too large)")
                    continue

                tasks.append(
                    (
                        ti,
                        len(tr_pairs),
                        data,
                        imageFile,
                        imageIndex,
                        twist,
                        rise,
                        (np.min(rises), np.max(rises)),
                        csym,
                        tilt,
                        (tilt_min, tilt_max),
                        psi,
                        psi_range_val,
                        dy,
                        dy_range_val,
                        apix,
                        "",
                        -1,
                        0,
                        0,
                        target_apix3d_overwrite,
                        target_apix2d_overwrite,
                        -1,
                        int(input.dn_positive_constraint()),
                        tube_length,
                        tube_diameter,
                        0.0,
                        reconstruct_length,
                        input.dn_sym_oversample(),
                        input.dn_interpolation(),
                        0,
                        return_3d,
                        input.dn_score_metric(),
                        algorithm,
                        2,
                        n_threads_per_job,
                    )
                )

        if len(tasks) < 1:
            log.warning("Nothing to do. I will quit")
            return

        if len(images) > 1:
            log.info(
                f"joint search over {len(images)} images x {n_pairs} twist/rise pairs"
            )

        # A search scores with the search solver, but the pictures it puts on
        # screen are reconstructions, and the user compares them against the
        # input image. Drawing them with the search solver shows a map the
        # reconstruction selector was never going to produce -- so when the two
        # differ, redraw the displayed pairs with the reconstruction solver.
        # When score_only is used for a multi-candidate scan, the top_n pairs
        # also need redrawing even when the search and reconstruction solvers
        # match, because the scan skipped volume rendering and projections.
        # The scores, and therefore the ranking, stay the search solver's.
        use_score_only = len(tasks) > 1 and not return_3d and not _projmatch_active()
        if return_3d or (
            not use_score_only and input.dn_rec_algorithm() == input.dn_lr_algorithm()
        ):
            display_model = None
        else:
            display_model = input.dn_rec_algorithm()
        log.info(
            f"{n_pairs} twist/rise pair(s) x {len(images)} image(s);"
            f" search={input.dn_lr_algorithm()}"
            f" reconstruction={input.dn_rec_algorithm()}"
            f" -> solving with {algorithm['model']}"
            + (f", redrawing the display with {display_model}" if display_model else "")
        )

        abort_flag[0] = False
        if pair is None:
            # a new search: the candidates of the last one are gone
            scan_results.set([])
        # Everything the task needs is read here, on this side of the boundary.
        # An extended task may not read reactive sources at all -- doing so
        # raises, the run dies inside the catch-all below, and the only symptom
        # is a search that produces nothing.
        _reconstruction_task(
            tasks,
            n_cpu,
            abort_flag,
            len(images),
            display_model,
            input.dn_top_n_results(),
            _projmatch_active(),
            input.dn_lr_algorithm(),
            list(images),
            input.dn_rec_algorithm(),
            is_scan=pair is None and n_pairs > 1,
            threads=n_threads_per_job,
        )

    @reactive.effect
    @reactive.event(input.dn_pick_candidate)
    def _reconstruct_picked_candidate():
        """A click on a candidate of the scores plot: reconstruct its 3D map."""
        pair = _picked_pair(input.dn_pick_candidate())
        req(pair is not None)
        if _reconstruction_task.status() == "running":
            ui.notification_show(
                "A calculation is running. Wait for it, or stop it, and click again.",
                duration=6,
            )
            return
        ui.notification_show(
            f"Reconstructing a 3D map with twist {pair[0]:.3f} deg and "
            f"rise {pair[1]:.3f} A.",
            duration=6,
        )
        _start_reconstruction(pair)

    @reactive.extended_task
    async def _reconstruction_task(
        tasks,
        cpu,
        abort_ref,
        n_images=1,
        display_model=None,
        top_n=1,
        projmatch=False,
        lr_algorithm="elasticnet",
        images=None,
        rec_algorithm=None,
        is_scan=False,
        threads=1,
    ):
        await _run_reconstruction_task(
            tasks,
            cpu,
            abort_ref,
            reconstruction_results_raw=reconstruction_results_raw,
            reconstruction_results=reconstruction_results,
            scan_results=scan_results,
            projmatch_composites=projmatch_composites,
            autostitch_transforms=autostitch_transforms,
            n_images=n_images,
            display_model=display_model,
            top_n=top_n,
            projmatch=projmatch,
            lr_algorithm=lr_algorithm,
            images=images,
            rec_algorithm=rec_algorithm,
            is_scan=is_scan,
            threads=threads,
        )

    @reactive.effect
    @reactive.event(input.dn_stop_denovo3D)
    def _on_stop_denovo3D():
        abort_flag[0] = True

    # ══════════════════════════════════════════════════════════════════
    # Reactive effects: display results
    # ══════════════════════════════════════════════════════════════════

    @reactive.effect
    @reactive.event(reconstruction_results)
    def _display_denovo3D_projections():
        reconstructed_projection_labels.set([])
        reconstructed_projection_images.set([])
        ranked = reconstruction_results()
        req(len(ranked))

        labels, images = _collect_projection_gallery(
            ranked,
            reconstruction_results_raw(),
            input.dn_top_n_results(),
            selected_labels=selected_images_labels(),
            n_solved=len(selected_images_thresholded_rotated_shifted_cropped()),
            composites=projmatch_composites(),
        )
        reconstructed_projection_labels.set(labels)
        reconstructed_projection_images.set(images)

    # ══════════════════════════════════════════════════════════════════
    # Reactive effects: misc
    # ══════════════════════════════════════════════════════════════════

    @reactive.effect
    @reactive.event(input.dn_clear_cache)
    def _clear_joblib_cache():
        from joblib import Memory

        cache_dir_path = helicon.cache_dir / "denovo3D"
        if cache_dir_path.exists():
            mem = Memory(location=str(cache_dir_path), verbose=0)
            mem.clear()
            logger.info(f"Cleared joblib cache at {cache_dir_path}")


async def _run_reconstruction_task(
    tasks,
    cpu,
    abort_ref,
    *,
    reconstruction_results_raw,
    reconstruction_results,
    scan_results,
    projmatch_composites=None,
    autostitch_transforms=None,
    n_images=1,
    display_model=None,
    top_n=1,
    projmatch=False,
    lr_algorithm="elasticnet",
    images=None,
    rec_algorithm=None,
    is_scan=False,
    threads=1,
):
    """Execute the parameter scan (or single-pair reconstruction) and top-N redraw."""
    log = _denovo3d_logger()
    use_score_only = (
        len(tasks) > 1 and not projmatch and not any(bool(t[-5]) for t in tasks)
    )
    if use_score_only:
        scan_tasks = []
        for task in tasks:
            t = list(task)
            t[-3] = dict(t[-3], score_only=True)
            scan_tasks.append(tuple(t))
    else:
        scan_tasks = tasks

    redraw_model = display_model
    if use_score_only and not redraw_model:
        redraw_model = rec_algorithm or tasks[0][-3].get("model") or lr_algorithm

    try:
        with ui.Progress(min=0, max=len(scan_tasks)) as p:
            p.set(
                message="Calculation in progress",
                detail="This may take a while ...",
            )

            from time import time

            # The tasks run in worker processes, and their results are
            # awaited on the event loop in steps of 0.2 s: a blocking wait
            # would stop every other session between results (seconds
            # each), and would not see a Stop until a task had finished. A
            # Stop ends the workers themselves, at once: a task in a thread
            # cannot be interrupted, and ran on, using the CPUs.
            pool = pools.TaskPool(min(cpu, len(scan_tasks)), threads=threads)
            waiting = []
            stopped = False
            try:
                t0 = time()
                results = []
                n_discarded = 0
                update_interval = max(1, len(scan_tasks) // 20)

                def _record_result(result, error):
                    nonlocal n_discarded
                    if error is not None:
                        log.error("Task raised an exception:\n%s", error)
                        n_discarded += 1
                        return
                    if result is None:
                        n_discarded += 1
                        return

                    results.append(result)
                    t1 = time()
                    remaining = (
                        (len(scan_tasks) - len(results) - n_discarded)
                        / max(len(results), 1)
                        * (t1 - t0)
                    )
                    p.set(
                        len(results) + n_discarded,
                        message=f"Completed {len(results) + n_discarded}/{len(scan_tasks)}",
                        detail=f"{helicon.timedelta2string(remaining)} remaining",
                    )

                    if len(results) % update_interval == 0:
                        reconstruction_results_raw.set(list(results))
                        reconstruction_results.set(_rank(results, n_images))

                if helicon.has_real_threads():
                    future_tasks = [
                        pool.submit(denovo3d_pipeline.process_one_task, *task)
                        for task in scan_tasks
                    ]
                    waiting = [asyncio.wrap_future(f) for f in future_tasks]
                    pending = set(waiting)
                    while pending and not stopped:
                        finished, pending = await asyncio.wait(
                            pending,
                            timeout=0.2,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if abort_ref[0] is True:
                            log.warning("User aborted the denovo3D run early.")
                            stopped = True
                            break
                        for completed_task in finished:
                            try:
                                result, error = completed_task.result(), None
                            except Exception:
                                result, error = None, traceback.format_exc()
                            _record_result(result, error)
                else:
                    # Single-threaded (e.g. Pyodide / SerialExecutor): submit
                    # one task per iteration after yielding to the event loop
                    # so progress updates, live score plots, and Stop work.
                    for task in scan_tasks:
                        await asyncio.sleep(0)
                        if abort_ref[0] is True:
                            log.warning("User aborted the denovo3D run early.")
                            stopped = True
                            break
                        try:
                            completed_task = asyncio.wrap_future(
                                pool.submit(denovo3d_pipeline.process_one_task, *task)
                            )
                            result, error = await completed_task, None
                        except Exception:
                            result, error = None, traceback.format_exc()
                        _record_result(result, error)
                        if abort_ref[0] is True:
                            log.warning("User aborted the denovo3D run early.")
                            stopped = True
                            break

                t_final = time()
                log.info("reconstruction time: %s", t_final - t0)
            finally:
                for w in waiting:
                    w.cancel()  # those not awaited (after a Stop)
                if stopped:
                    pool.stop()
                else:
                    pool.shutdown()

        if n_discarded:
            log.info(
                f"{n_discarded}/{len(scan_tasks)} results are None and thus discarded"
            )
        if not results and not stopped:
            ui.notification_show(
                f"All {len(scan_tasks)} calculations failed, so there is nothing to"
                f" show. See helicon.denovo3D.log under {helicon.cache_dir / 'logs'}"
                " for the reason.",
                type="error",
                duration=15,
            )

        async def _rank_final(results, log=None):
            """Rank, by whichever joint method the route asks for.

            Used everywhere a *final* ranking is produced -- including after
            the display re-solve, which otherwise re-ranked with the plain
            joint method and silently undid the projection-matching order.
            The interim rankings inside the solve loop deliberately stay on
            the cheap method: projection matching costs a refinement per
            twist, which is worth paying once, not on every progress update.

            Run in a worker thread, for the same reason the solve above is:
            it takes minutes, and called straight from this coroutine it
            blocked the event loop for all of them. Nothing was serviced
            while it ran -- no progress, no other effects -- and a session
            left unattended that long can lose its connection, after which
            the *next* run looks stuck whichever route it uses.
            """
            from concurrent.futures import ThreadPoolExecutor

            ranked = _rank(results, n_images, log)
            if not (projmatch and n_images > 1 and images and not abort_ref[0]):
                if projmatch_composites is not None:
                    projmatch_composites.set({})
                return ranked

            # The per-image results are kept exactly as solved, so the
            # per-image views are identical on both joint routes and only
            # the ordering -- and the composite -- differ.
            seen = dict(i=0, n=0, twist=0.0)

            def _on_pair(i, n, twist):
                seen.update(i=i, n=n, twist=twist)
                return not abort_ref[0]

            def _work():
                return denovo3d_joint.rank_by_projection_matching(
                    results,
                    images,
                    algorithm=dict(model=lr_algorithm),
                    display_algorithm=(
                        dict(model=rec_algorithm)
                        if rec_algorithm and rec_algorithm != lr_algorithm
                        else None
                    ),
                    log=log,
                    progress=_on_pair,
                )

            loop = asyncio.get_running_loop()
            # Not a "with" block: leaving one waits for the thread, and a Stop
            # must not. The thread sees the flag at its next pair of images
            # (see _on_pair) and ends by itself; nothing waits for it.
            pool = ThreadPoolExecutor(max_workers=1)
            try:
                future = loop.run_in_executor(pool, _work)
                with ui.Progress(min=0, max=1) as pm:
                    pm.set(0, message="Matching projections across images")
                    while not future.done() and not abort_ref[0]:
                        await asyncio.sleep(0.1)
                        if seen["n"]:
                            pm.set(
                                seen["i"] / seen["n"],
                                message="Matching projections across images",
                                detail=f"twist {seen['twist']:.3f}"
                                f" ({seen['i'] + 1}/{seen['n']})",
                            )
                    if not abort_ref[0]:
                        matched, composites = await future
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            if abort_ref[0]:
                if projmatch_composites is not None:
                    projmatch_composites.set({})
                return ranked
            if projmatch_composites is not None:
                projmatch_composites.set(composites)

            # Hand the winning twist's placements to the manual stitch, the
            # same way the automatic stitcher hands over its own layout. An
            # azimuth is an axial position, so the search has already
            # worked out where every image sits; making the user press a
            # button to have that computed again -- which is what this used
            # to do -- was redundant twice over, since the answer was
            # already in hand.
            best = matched[0][2] if matched else None
            found = (
                composites.get((round(float(best[5]), 6), round(float(best[6]), 6)))
                if best is not None
                else None
            )
            if found and found.get("two_fold"):
                ui.notification_show(
                    "A two-fold about the helical axis (a 2\u2081 screw) was "
                    "found: the model repeats at half a period, so the "
                    "placements were searched over half of it.",
                    type="message",
                    duration=15,
                )
            if (
                found
                and found.get("placed") is not None
                and autostitch_transforms is not None
            ):
                try:
                    autostitch_transforms.set(
                        denovo3d_joint.placements_as_transforms(
                            found["phis"],
                            found["placed"],
                            found["twist"],
                            found["rise"],
                            found["apix2d"],
                            int(np.shape(images[0])[1]),
                            two_fold=found["two_fold"],
                        )
                    )
                except Exception:  # pragma: no cover - a layout is a bonus
                    logger.warning(
                        "could not express the placements as a manual"
                        " stitch layout:\n%s",
                        traceback.format_exc(),
                    )
            return matched

        ranked = await _rank_final(results, log)
        reconstruction_results_raw.set(list(results))
        reconstruction_results.set(ranked)
        if is_scan:
            scan_results.set(list(ranked))

        if redraw_model and results and not abort_ref[0]:
            results = await _redraw_with(
                tasks,
                results,
                ranked,
                top_n,
                redraw_model,
                cpu,
                abort_ref,
                log,
                threads,
            )
            reconstruction_results_raw.set(list(results))
            ranked = await _rank_final(results, log)
            reconstruction_results.set(ranked)
            if is_scan:
                scan_results.set(list(ranked))
    except Exception:
        log.error("Reconstruction task failed:\n%s", traceback.format_exc())
        # Say so on screen. Swallowed silently, a failure here is
        # indistinguishable from a slow run: the progress bar goes, no
        # results appear, and the app looks hung rather than broken. That
        # is exactly how a RuntimeError raised inside this task -- for
        # reading a reactive source, which an extended task may not do --
        # presented itself.
        try:
            ui.notification_show(
                "The search failed. See helicon.denovo3D.log under"
                f" {helicon.cache_dir / 'logs'} for the details.",
                type="error",
                duration=15,
            )
        except Exception:  # pragma: no cover - no session to notify
            pass


async def _redraw_with(
    tasks, results, ranked, top_n, display_model, cpu, abort_ref, log, threads=1
):
    """Re-solve the displayed twist/rise pairs with another solver.

    Only the projections are taken from the second solve. Every score keeps
    the value the search produced, so the ranking the user is looking at is
    the one the search actually computed -- this changes the picture, not
    the answer.

    Returns
    -------
    list
        ``results`` with the displayed entries' return_data replaced. Pairs
        that were not displayed, and any re-solve that failed, are left as
        they were.
    """
    redo, slot = _display_redraw_plan(tasks, results, ranked, top_n, display_model)
    if not redo:
        return results

    log.info(f"redrawing {len(redo)} displayed reconstructions with {display_model}")
    results = list(results)
    with ui.Progress(min=0, max=len(redo)) as p:
        p.set(message=f"Reconstructing with {display_model}", detail="for display")
        # in worker processes, awaited on the event loop in steps, as in the
        # search above: a Stop ends them at once
        pool = pools.TaskPool(min(cpu, len(redo)), threads=threads)
        waiting = []
        stopped = False
        try:
            done = 0

            def _apply_redraw_result(result, error):
                nonlocal done
                done += 1
                p.set(done, message=f"Reconstructed {done}/{len(redo)}")
                if error is not None:
                    log.error(
                        "Display reconstruction raised an exception:\n%s",
                        error,
                    )
                    return
                if result is None:
                    return
                i = slot.get(_display_key(result[2]))
                if i is not None:
                    # Score and parameters from the search, images from here.
                    results[i] = (results[i][0], result[1], results[i][2])

            if helicon.has_real_threads():
                futures = [
                    pool.submit(denovo3d_pipeline.process_one_task, *t) for t in redo
                ]
                waiting = [asyncio.wrap_future(f) for f in futures]
                pending = set(waiting)
                while pending and not stopped:
                    finished, pending = await asyncio.wait(
                        pending, timeout=0.2, return_when=asyncio.FIRST_COMPLETED
                    )
                    if abort_ref[0] is True:
                        stopped = True
                        break
                    for completed_task in finished:
                        try:
                            result, error = completed_task.result(), None
                        except Exception:
                            result, error = None, traceback.format_exc()
                        _apply_redraw_result(result, error)
            else:
                for t in redo:
                    await asyncio.sleep(0)
                    if abort_ref[0] is True:
                        stopped = True
                        break
                    try:
                        completed_task = asyncio.wrap_future(
                            pool.submit(denovo3d_pipeline.process_one_task, *t)
                        )
                        result, error = await completed_task, None
                    except Exception:
                        result, error = None, traceback.format_exc()
                    _apply_redraw_result(result, error)
                    if abort_ref[0] is True:
                        stopped = True
                        break
        finally:
            for w in waiting:
                w.cancel()  # those not awaited (after a Stop)
            if stopped:
                pool.stop()
            else:
                pool.shutdown()
    return results


def _collect_projection_gallery(
    ranked,
    raw_results,
    top_n,
    *,
    selected_labels=(),
    n_solved=1,
    composites=None,
):
    """Build ``(labels, images)`` for the displayed top-N reconstructions.

    Entries whose ``rec3d_z_sections`` (or ``rec3d_x_proj``) is ``None`` —
    such as intermediate ticks of a ``score_only`` scan, or candidates outside
    ``top_n`` — are skipped cleanly instead of raising.
    """
    if top_n <= 0:
        top_n = len(ranked)

    # Group the raw results by twist/rise so each ranked pair can show every
    # image's reconstruction. Ordered rank-major and image-minor: the best
    # twist for image 1, 2, ... n, then the second-best for image 1, 2, ...
    # so the same twist can be compared across images side by side. That is
    # n * top_n entries for n selected images.
    by_pair = {}
    for r in raw_results:
        key = (round(float(r[2][5]), 6), round(float(r[2][6]), 6))
        by_pair.setdefault(key, {})[r[2][2]] = r
    image_order = [str(l) for l in selected_labels]
    joint = n_solved > 1
    composites = composites or {}

    labels = []
    images = []
    for ri, ranked_result in enumerate(ranked[:top_n]):
        joint_score = ranked_result[0]
        pair = (
            round(float(ranked_result[2][5]), 6),
            round(float(ranked_result[2][6]), 6),
        )
        group = by_pair.get(pair, {})
        # Selection order where known, so the images stay in a stable,
        # recognisable sequence; anything unmatched is appended.
        ordered = [group[k] for k in image_order if k in group]
        ordered += [v for k, v in group.items() if k not in image_order]
        if not ordered:
            ordered = [ranked_result]

        # The whole-set views come first, before this twist's per-image
        # rows: every selected image laid onto one canvas at the axial
        # position its azimuth implies, and directly beneath it the long
        # side projection of the volume that placement produced. They share
        # a canvas -- one period plus an image width -- so they line up
        # column for column and can be read against each other.
        #
        # A picture, not a score. Measured, the composite's contrast peaks
        # at a different twist from the fit (see placement_composite), so
        # take the ranking from the score and this from the eye.
        pictures = composites.get(pair) or {}
        twist_val, rise_val = pair
        stamp = f"|twist={round(twist_val, 3)}deg|rise={round(rise_val, 6)}A"
        composite = pictures.get("composite")
        model = pictures.get("model")
        if composite is not None and np.size(composite):
            labels.append(f"{ri+1}: all {len(ordered)} images placed{stamp}")
            images.append(np.asarray(composite, dtype=np.float32))
        if model is not None and np.size(model):
            labels.append(f"{ri+1}: model projection{stamp}")
            images.append(np.asarray(model, dtype=np.float32))
        zview = pictures.get("zview")
        if zview is not None and np.size(zview):
            labels.append(f"{ri+1}: model Z{stamp}")
            images.append(np.asarray(zview, dtype=np.float32))

        for result in ordered:
            (
                score,
                return_data,
                (
                    query_image,
                    _imageFile,
                    imageIndex,
                    _apix3d,
                    _apix2d,
                    twist,
                    rise,
                    _csym,
                    _tilt,
                    _psi,
                    _dy,
                ),
            ) = result
            if return_data is None:
                continue
            rec3d_x_proj, _rec3d_y_proj, rec3d_z_sections, rec3d, *_rest1 = return_data
            if rec3d_x_proj is None or rec3d_z_sections is None:
                continue

            # The query image comes from the result itself, so it is always
            # the image this reconstruction was solved from.
            query_image_padded = helicon.pad_to_size(
                query_image, shape=rec3d_x_proj.shape
            )
            rec3d_z_sections_padded = helicon.pad_to_size(
                rec3d_z_sections, shape=rec3d_x_proj.shape
            )

            pitch_val = int(round(rise * 360 / abs(twist))) if abs(twist) > 0.01 else 0
            if joint:
                label_x = (
                    f"{ri+1}: X|{imageIndex}|score={score:.4f}"
                    f"|joint={joint_score:.4f}|pitch={pitch_val:,}A"
                    f"|twist={round(twist, 3)}deg|rise={round(rise, 6)}A"
                )
            else:
                label_x = (
                    f"{ri+1}: X|score={score:.4f}|pitch={pitch_val:,}A"
                    f"|twist={round(twist, 3)}deg|rise={round(rise, 6)}A"
                )
            labels += [
                f"Input image: {imageIndex}",
                label_x,
                f"{ri+1}: Z",
            ]
            images += [
                query_image_padded,
                rec3d_x_proj,
                rec3d_z_sections_padded,
            ]

    return labels, images
