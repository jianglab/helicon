"""In denovo3D, editing one image's transform keeps that image picked.

With several images selected, a gallery picks whose transform card is shown.
The gallery is redrawn whenever the images it shows change -- every edit of a
transform does that -- and each redraw used to re-select image 1, so editing
image 3 jumped back to image 1's card after the first change.
"""

from pathlib import Path
from urllib.parse import quote

import numpy as np
import pytest
from shiny.pytest import create_app_fixture

APP_PATH = Path(__file__).parents[1] / "src/helicon/webApps/app.py"

app = create_app_fixture(APP_PATH)

# (multi-image mode, gallery id, card class, card data- key, rotation of image 3)
MODES = {
    "joint": (
        "Joint parameter search",
        "dn_active_image",
        "dn-pi-card",
        "pi",
        "dn_pi_rot_2",
    ),
    "stitch": (
        "Stitch manually",
        "dn_stitch_active_image",
        "dn-ms-card",
        "ms",
        "dn_t_ui_group_2_pre_rotation",
    ),
}


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    """Four distinguishable 128x128 images, so each one draws differently."""
    import mrcfile

    n = 128
    y, x = np.mgrid[:n, :n] - n / 2
    images = [
        np.exp(-((x / (10 + 3 * k)) ** 2))
        * (1 + 0.5 * np.cos(2 * np.pi * (y + 5 * k) / (20 + 4 * k)))
        for k in range(4)
    ]
    path = tmp_path_factory.mktemp("denovo3d") / "stack.mrcs"
    with mrcfile.new(path) as mrc:
        mrc.set_data(np.stack(images).astype(np.float32))
        mrc.voxel_size = 2.0
    return path.as_posix()


def _state(page, gallery, card, key):
    """The picked images (1-based) and the cards shown (0-based)."""
    return page.evaluate(
        """([gallery, card, key]) => ({
            picked: [...document.querySelectorAll(
                `[id^="denovo3d-${gallery}_image_"]`)]
                .filter(e => e.getAttribute('selected') === 'true')
                .map(e => e.id.split('_').pop()),
            shown: [...document.querySelectorAll('.' + card)]
                .filter(e => e.style.display !== 'none')
                .map(e => e.dataset[key]),
        })""",
        [gallery, card, key],
    )


def _image_src(page, gallery, i):
    return page.locator(f"#denovo3d-{gallery}_image_{i} img").get_attribute("src")


def _wait_idle(page):
    """Wait until no output of the tab is being recalculated.

    A change can start a redraw a moment later -- of the very cards whose
    sliders the test moves next, which would throw that move away -- so give it
    that moment first. Only this tab's outputs count: those of the hidden tabs
    are suspended and stay marked as recalculating.
    """
    page.wait_for_timeout(1000)
    page.wait_for_function(
        "!document.querySelector('.recalculating[id^=\"denovo3d-\"]')",
        timeout=30000,
    )


@pytest.mark.parametrize("mode", MODES)
def test_editing_image_3_keeps_it_picked(page, app, stack, mode):
    label, gallery, card, key, rotation = MODES[mode]
    page.goto(f"{app.url}?tab=Denovo3D&url_images={quote(stack)}&selected=1,2,3")
    page.wait_for_selector(".dn-pi-card[data-pi='2']", state="attached", timeout=60000)
    # The automatic transform on loading re-renders the cards when it is done,
    # discarding anything moved before; the images stand vertical, so it turns
    # each one by 90 degrees.
    page.wait_for_function(
        "Math.abs(Shiny.shinyapp.$inputValues['denovo3d-dn_pi_rot_2']) === 90",
        timeout=60000,
    )
    _wait_idle(page)
    radio = page.locator(f"input[name='denovo3d-dn_multi_mode'][value='{label}']")
    if not radio.is_checked():
        radio.dispatch_event("click")
    page.wait_for_selector(f".{card}[data-{key}='2']", state="attached", timeout=30000)
    _wait_idle(page)

    page.locator(f"#denovo3d-{gallery}_image_3").click()
    page.wait_for_selector(f".{card}[data-{key}='2']", state="visible")
    assert _state(page, gallery, card, key) == {"picked": ["3"], "shown": ["2"]}

    for degrees in (10, 20):
        before = _image_src(page, gallery, 3)
        # update() moves the slider without telling Shiny; the change event does
        page.evaluate(
            "([id, v]) => { const el = $('#denovo3d-' + id);"
            " el.data('ionRangeSlider').update({from: v}); el.trigger('change'); }",
            [rotation, degrees],
        )
        page.wait_for_function(
            "([id, v]) => Shiny.shinyapp.$inputValues['denovo3d-' + id] === v",
            arg=[rotation, degrees],
            timeout=10000,
        )
        # the gallery is redrawn with image 3 rotated
        page.wait_for_function(
            "([id, before]) => {"
            " const img = document.querySelector('#' + id + ' img');"
            " return img && img.getAttribute('src') !== before; }",
            arg=[f"denovo3d-{gallery}_image_3", before],
            timeout=30000,
        )
        _wait_idle(page)
        assert _state(page, gallery, card, key) == {
            "picked": ["3"],
            "shown": ["2"],
        }
