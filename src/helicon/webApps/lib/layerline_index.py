"""Finding the csym, twist and rise of a helix from the layer lines of its images.

The transform of a straightened helix says three things, each answering what
the others cannot:

* **Where the lines are.** They lie at ``Y = m / rise + n / pitch`` with the
  order ``n`` a multiple of ``csym``. That fixes the rise and ``csym * twist``:
  C6 at twist 30, C4 at 45 and C8 at 22.5 put their lines at the same heights.
* **The parity of the orders.** ``J_n(-X) = (-1)**n J_n(X)``, so once the axis is
  at the origin the phases of the two sides of the meridian differ by 0 for even
  ``n`` and by 180 degrees for odd ``n``, on every line. An even csym has only
  even orders, an odd csym has odd orders on alternate lines. A shift of the image
  along the axis multiplies both sides alike and drops out. This tells C3 at twist
  59 from C6 at twist 30, which have the same line heights. Farther from the
  meridian the higher orders of a line start too, and where one of the other parity
  has (``n`` and ``n + 11`` meet on every line of a filament of 11
  protofilaments) the phases say nothing: each line is read only from where its
  lowest order can start to where the lowest of the other parity can
  (:func:`parity_agreement`).
* **The radial profile of each line.** A line of order ``n`` is ``J_n(2 pi R X)``:
  nothing within an onset that grows with ``n`` (the absence of high orders near
  the meridian), then lobes whose places depend on ``n``. Among helices with the
  same line heights this is what should tell the csym. It did so for simulated
  helices (``model="bessel"``), but on real class averages the thin-shell
  ``J_n`` of one radius was less reliable than the plain mask of where each
  order starts (``model="mask"``, the default), which cannot rank symmetries
  that put their lines at the same heights, so these come back as near-equal
  scores: the answer is then among the first few candidates, not always the first.

A candidate is scored by the correlation of the transform with the model of its
lines, times the agreement of its parities with the measured phases. Everything is
a sum over the transform, so the scores of several images of the same helix add and
the noise of one image is not the noise of another.

What the search cannot tell is returned as near-equal scores: when the resolution
limit is below ``1 / rise`` the ``m = 1`` lines are out of reach and every rise gives
the same lines, and helices with the same pitch and symmetry are then the same.

The twist is returned positive: a power spectrum cannot tell the hand of a helix.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

# below this parity agreement a candidate is not scored further
MIN_PARITY = 0.3
# how the symmetries that put their lines at the same heights are ranked
MODELS = ("orders", "mask", "lines", "onset", "bessel")
# the share of the first pass a worker process should have, in seconds: more
# than its start-up
SECONDS_PER_WORKER = 4.0
# a predicted line is there if the transform along it is this many noise sigmas
LINE_Z_MIN = 3.0
# when the phases cannot tell odd orders from even ones (phases_are_clear), the
# candidates are ranked by the table of layer lines (check_lines), over the members
# of this many lattices of the first pass: on flagellar class averages the right
# lattice is far down the first pass, whose contrast prefers sparse lattices on the
# strongest lines
LINES_LATTICES = 60
# the share of its predicted lines the transform has, to this power, multiplies the
# score of a helix: a lattice with lines where the transform has gaps loses much
PRECISION_POWER = 2.0
# the share of the best member's order agreement a member of a lattice (the same
# line heights, another csym) reaches, to this power, is what it keeps of the score
MEMBER_POWER = 2.0
# the transform is there where it stands this many noise sigmas out of the noise
ONSET_SIGMA = 3.0
# the order of a line is read from its first lobe out from the meridian: the first
# run of columns whose excess, smoothed over 3 columns, stands this many noise sigmas
# out of the noise
LOBE_SIGMA = 3.0
# the lobe ends at its first maximum once it falls to this share of it (and by 2
# sigmas): what lies beyond holds the higher orders of the line, the lines next to it
# and, as the noise of a ring falls with resolution, outweighs the start of the line
LOBE_DIP = 0.75
# the radius is only known roughly; these multiples of it are tried
RADIUS_FACTORS = (0.94, 1.0, 1.06)
# the parities are read where each order of a helix can start, from this multiple of
# the radius given: HILL's diameter is that of the bulk of the density, and an order
# starts nearer the meridian the larger the radius, so a larger one forbids less and
# leaves fewer pixels to a mix of orders of both parities. On the cases of
# tests/quality_scenarios.py and five more (HILL's class averages, MAVS, F-actin)
# 1.25 did as well as or better than 1.0 and 1.5. It is used when the outer edge of
# the helix is not measured (index_images(outer_radius=...)): measured, it is 1.35 to
# 2.8 times HILL's radius on the cases of figures/hill_suggest_symmetry
OUTER_RADIUS_FACTOR = 1.25


def _outer(spectra, radius):
    """Where the orders of a helix of this radius are read from to start, A.

    Parameters
    ----------
    spectra : _Spectra
        Its ``outer_radius``, the outer edge measured on the images, when set.
    radius : float
        The radius of the search, A.

    Returns
    -------
    float
        The measured outer edge, and no less than ``radius``; else
        :data:`OUTER_RADIUS_FACTOR` times ``radius``.
    """
    measured = getattr(spectra, "outer_radius", None)
    if measured:
        return max(float(measured), float(radius))
    return radius * OUTER_RADIUS_FACTOR


@dataclass
class Candidate:
    """One answer of :func:`index_images`.

    Attributes
    ----------
    csym : int
    twist : float
        Degrees, positive.
    rise : float
        A.
    score : float
        ``profile * parity``, less what its extra lines cost (the share of its
        predicted lines that the transform has, squared: see
        :meth:`_Spectra.line_precision`); compare candidates of one search only.
    profile : float
        How well the lines of this helix fit the transform: the F1 of the ``"onset"``
        model, or the contrast or correlation of the others.
    parity : float
        How much of the signed layer-line signal its parities explain, from -1
        to 1 (:func:`parity_agreement`).
    radius : float
        The radius, A, at which it matched best.
    """

    csym: int
    twist: float
    rise: float
    score: float
    profile: float
    parity: float
    radius: float


class _Spectra:
    """What the search needs of a set of images, summed over them."""

    def __init__(
        self,
        shape,
        apix,
        cutoff_res,
        excess,
        rows,
        signed,
        n_images,
        density=None,
        signed_cum=None,
        weight_cum=None,
    ):
        self.shape = shape
        # the radial density of the helix, (r, rho), from the images (radial_density)
        self.density = density
        self.apix = apix
        self.cutoff_res = cutoff_res
        self.excess = excess  # power / noise - 1, in the layout of rfft2, summed
        self.rows = rows  # the layer-line rows 1 .. ny/2 - 1
        self.signed = signed  # per row: the coherent sum across the meridian, summed
        # per row, the same sum and that of its weights from the meridian out: column
        # k holds the columns 1 .. k of the transform (column 0 is 0)
        if signed_cum is None:
            signed_cum = np.zeros((len(signed), 2), dtype=complex)
            signed_cum[:, 1] = signed
        self.signed_cum = signed_cum
        self.weight_cum = (
            np.abs(signed_cum) if weight_cum is None else np.asarray(weight_cum)
        )
        self.n_images = n_images
        # the outer edge of the helix measured on the images, A, or None: see _outer
        self.outer_radius = None
        ny, nx = shape
        fy = np.fft.fftfreq(ny)[:, None] * ny
        fx = np.arange(nx // 2 + 1)[None, :].astype(float)
        ring = np.rint(np.hypot(fy, fx)).astype(np.intp)
        k_max = min(0.5 / apix, 1.0 / cutoff_res) * ny * apix
        # the equator is in every candidate and is left out; so is what is beyond the limit
        self.valid = (np.abs(fy) > 3.0) & (np.hypot(fy, fx) < k_max)
        self._ring = ring[self.valid]
        self._count = np.maximum(
            np.bincount(self._ring, minlength=int(ring.max()) + 1), 1
        ).astype(float)
        self._excess_valid = excess[self.valid]
        ring_mean = (
            np.bincount(
                self._ring, weights=self._excess_valid, minlength=len(self._count)
            )
            / self._count
        )
        self._excess_centred = self._excess_valid - ring_mean[self._ring]
        self._fy = np.fft.fftfreq(ny, apix)
        self._fx = np.fft.rfftfreq(nx, apix)

    def onset_pixels(self, radius, n_max):
        """Where the line of each order 0 .. ``n_max`` can start, in columns of the transform.

        Parameters
        ----------
        radius : float
            The outer radius, A.
        n_max : int

        Returns
        -------
        numpy.ndarray
            ``(n_max + 1,)``: ``X`` of the onset of ``J_n`` at ``radius``
            (``layerlines.bessel_onsets``) times ``nx * apix``.
        """
        from helicon.lib import layerlines

        n_max = int(n_max)
        on = layerlines.bessel_onsets(max(n_max, 1))[: n_max + 1]
        return on / (2.0 * np.pi * float(radius)) * self.shape[1] * self.apix

    def phase_columns(self, radius, n_max):
        """The index of :attr:`signed_cum` that sums the columns nearer the meridian than each order can start.

        Returns
        -------
        numpy.ndarray
            ``(n_max + 1,)`` int, for the orders 0 .. ``n_max``
            (:meth:`onset_pixels`).
        """
        k_max = self.signed_cum.shape[1] - 1
        on = self.onset_pixels(radius, n_max)
        return np.clip(np.ceil(on).astype(np.intp) - 1, 0, k_max)

    def _mask_table(self, csym, radius, width=3.0):
        key = (int(csym), round(float(radius), 6), float(width))
        cache = self.__dict__.setdefault("_mask_tables", {})
        if key not in cache:
            cache[key] = _MaskContrastTable(self, int(csym), float(radius), width)
        return cache[key]

    def observed(self, z_on=ONSET_SIGMA):
        """Where the transform is there: its excess, smoothed over 3 x 3 pixels, is above ``z_on`` noise sigmas."""
        from scipy import ndimage

        smooth = (
            ndimage.uniform_filter(self.excess, size=(3, 3), mode="nearest")
            * 3.0
            / np.sqrt(self.n_images)
        )
        return smooth > z_on

    def onset_f1(self, heights, model, band=2):
        """How well a model of the lines agrees with where the transform is, near the lines, in both ways.

        Within ``band`` rows of every line of the lattice (whatever its order) and
        up to the resolution limit, the pixels where the transform is there and
        the model is not are missing, and those where the model is and the
        transform is not are extra; the F1 score, ``2 TP / (2 TP + missing +
        extra)``, falls with both. The lattice is the same for helices that put
        their lines at the same heights, so the pixels compared are too, and what
        decides is where along X each line starts and stops: the onset of its
        order.
        """
        ny = self.shape[0]
        rows = np.unique(np.rint(np.asarray(heights) * ny * self.apix).astype(int))
        zone = np.zeros(self.excess.shape, dtype=bool)
        n_columns = int(np.searchsorted(self._fx, 1.0 / self.cutoff_res, side="right"))
        for row in rows:
            for offset in range(-band, band + 1):
                if abs(row + offset) > 3:  # the equator is in every candidate
                    zone[(row + offset) % ny, :n_columns] = True
        seen = self.observed()
        predicted = model > 0.5
        hit = (seen & predicted & zone).sum()
        missing = (seen & ~predicted & zone).sum()
        extra = (~seen & predicted & zone).sum()
        return float(2 * hit / max(2 * hit + missing + extra, 1))

    def measured_orders(self, radius, z_min=4.0):
        """The strong layer lines of the transform, each with the Bessel order its first lobe shows.

        A row is a line if its excess, summed along X up to the resolution limit, is
        ``z_min`` noise sigmas or more and at least that of the rows next to it. Its
        order is the ``n`` whose ``J_n(2 pi radius X)**2`` is most like its profile
        from the meridian to the end of its first lobe (:func:`_first_lobe`), as one
        reads the order of a line in HILL: where it starts and where it first peaks.
        The rest of the line is left out. It holds the higher orders of the line
        (``n`` and ``n + 11`` of a flagellar filament) and what spreads from the
        lines next to it, and the noise of a ring, which the excess is measured
        against, falls with the resolution, so that on class averages the far part
        outweighed the start: the whole row read the pitch line of a flagellar
        filament as order 16, its first lobe reads 1.

        Returns
        -------
        list of tuple
            ``(row, z, order)``, in the order of the rows; ``z`` is the significance
            of the first lobe.
        """
        from scipy.special import jv

        key = "density" if self.density is not None else round(float(radius), 3)
        cache = self.__dict__.setdefault("_orders", {})
        if key in cache:
            return cache[key]
        ny = self.shape[0]
        n_columns = int(np.searchsorted(self._fx, 1.0 / self.cutoff_res, side="right"))
        fx = self._fx[:n_columns]
        if self.density is not None:
            r, rho = self.density
            mass = np.cumsum(np.maximum(rho, 0.0) * r)
            r_out = (
                float(np.interp(0.99, mass / mass[-1], r)) if mass[-1] > 0 else radius
            )
            n_max = int(2.0 * np.pi * r_out * fx[-1]) + 8
            shapes = np.array(
                [self.order_profile(n, fx) ** 2 for n in range(n_max + 1)]
            )
        else:
            n_max = int(2.0 * np.pi * radius * fx[-1]) + 8
            shapes = np.array(
                [jv(n, 2.0 * np.pi * radius * fx) ** 2 for n in range(n_max + 1)]
            )
        found = []
        last_row = min(int(ny * self.apix / self.cutoff_res), ny // 2 - 1)
        for row in range(4, last_row + 1):
            profile = self.excess[row, :n_columns]
            z_row = profile.sum() / np.sqrt(n_columns * self.n_images)
            if z_row < z_min:
                continue
            lobe = _first_lobe(profile, self.n_images)
            if lobe is None:
                continue
            start, end, z = lobe
            part = shapes[:, : end + 1]
            part = part / np.maximum(np.linalg.norm(part, axis=1, keepdims=True), 1e-30)
            near = profile[: end + 1]
            likeness = part @ (near / max(np.linalg.norm(near), 1e-30))
            found.append((row, z, int(np.argmax(likeness)), float(z_row)))
        # a line spreads over the rows next to it: keep the strongest of each
        lines = [
            line[:3]
            for line in found
            if all(line[3] >= o[3] for o in found if abs(o[0] - line[0]) == 1)
        ]
        cache[key] = lines
        return lines

    def order_profile(self, n, fx):
        """The amplitude along X of a layer line of order ``n`` for the radial density of the images.

        ``G_n(X) = integral of rho(r) J_n(2 pi r X) 2 pi r dr``: what a single
        shell of radius ``R`` gives (``J_n(2 pi R X)``) summed over the radii of the
        density, so that a helix that is not a thin shell has the lobes and onsets
        its own density gives, and no radius has to be assumed.

        Parameters
        ----------
        n : int
            The Bessel order.
        fx : numpy.ndarray
            The X frequencies, 1/A.

        Returns
        -------
        numpy.ndarray
        """
        from scipy.special import jv

        r, rho = self.density
        w = np.maximum(rho, 0.0) * r * (r[1] - r[0])
        return (w[:, None] * jv(n, 2.0 * np.pi * r[:, None] * fx[None, :])).sum(axis=0)

    def order_agreement(self, heights, orders, radius):
        """How well the lowest order a helix puts on each strong line agrees with the order measured there.

        Near the meridian a layer line is the Bessel function of the lowest order on
        it. A helix whose lowest order at a line is lower than the line shows has a
        line there that is missing from the transform; one whose lowest order is
        higher allows no signal where the transform has some, an extra line. Each
        strong line counts by its significance, for the helix if the orders agree
        (within 1, or a fifth of the order) and against it if not. Helices that put
        their lines at the same heights (C4, C6 and C8 at the same ``csym * twist``)
        differ in these orders by discrete steps, which is what tells them apart,
        and the lattice is needed only to within a row: a line is compared with the
        lines the helix puts on its row, or, with none there, on the rows next to it.
        Taking the lowest order of the three rows read a line of order 3 of F-actin
        (1/71.5 A) against the line of order 1 a row away (1/59.6 A) in a box of
        276 A, and ranked C3 above C1.
        """
        ny = self.shape[0]
        lowest = {}
        for height, order in zip(heights, orders):
            row = int(round(height * ny * self.apix))
            if row > 0:
                lowest[row] = min(lowest.get(row, 1 << 30), abs(int(order)))
        total = 0.0
        for row, z, measured in self.measured_orders(radius):
            if row in lowest:
                predicted = lowest[row]
            else:
                predicted = min(lowest.get(row + d, 1 << 30) for d in (-1, 1))
            agree = abs(measured - predicted) <= max(1, 0.2 * predicted)
            total += z if agree else -z
        return total

    def line_profiles(self, heights, orders, radius, half_rows=2, flat=False):
        """The significance ``z`` of every line of a helix: how well the transform along it follows ``J_n**2``.

        Each line has its own amplitude, so the lines that are weak or strong for
        reasons the model does not have (the real density is not a shell at one
        radius) do not count against the helix; only the shape along X does, and
        that shape depends on the order ``n`` of the line. ``z`` is in units of the
        noise. Each line is read on the rows of the transform within ``half_rows`` of
        it, weighted by a Gaussian of the width of a line centred on its exact
        height, so that the score changes smoothly as the helix does. With ``flat``
        the profile along X is 1 up to the resolution limit: the significance of
        the line itself, whatever its order, which is the same for helices that put
        their lines at the same heights.
        """
        ny = self.shape[0]
        n_columns = int(np.searchsorted(self._fx, 1.0 / self.cutoff_res, side="right"))
        offsets = np.arange(-half_rows, half_rows + 1)
        sigma_rows = 1.27
        if flat:
            if n_columns == 0 or len(heights) == 0:
                return np.array([])
            exact = np.asarray(heights, dtype=float) * (ny * self.apix)
            rows = np.rint(exact).astype(np.intp)
            keep = (rows > 3) & (rows < ny // 2)
            if not keep.any():
                return np.array([])
            exact = exact[keep]
            rows = rows[keep]
            idx = (rows[:, None] + offsets[None, :]) % ny
            weight = np.exp(
                -0.5
                * ((rows[:, None] + offsets[None, :] - exact[:, None]) / sigma_rows)
                ** 2
            )
            row_sums = self.excess[:, :n_columns].sum(axis=1)
            along = (weight * row_sums[idx]).sum(axis=1)
            return along / np.sqrt(n_columns * (weight**2).sum(axis=1) * self.n_images)

        from scipy.special import jv

        fx = self._fx[:n_columns]
        profiles = {}
        out = []
        for height, order in zip(heights, orders):
            row = int(round(height * ny * self.apix))
            if row <= 3 or row >= ny // 2:
                continue
            n = abs(int(order))
            if n not in profiles:
                g = jv(n, 2.0 * np.pi * radius * fx) ** 2
                peak = g.max()
                profiles[n] = g / peak if peak > 0 else g * 0.0
            g = profiles[n]
            norm = (g**2).sum()
            if norm < 1e-12:
                continue
            exact = height * ny * self.apix
            weight = np.exp(-0.5 * ((row + offsets - exact) / sigma_rows) ** 2)
            along = weight @ self.excess[(row + offsets) % ny, :n_columns] @ g
            out.append(along / np.sqrt(norm * (weight**2).sum() * self.n_images))
        return np.array(out)

    def line_precision(self, heights, orders, radius, z_min=LINE_Z_MIN):
        """The share of the lines a helix predicts that the transform has.

        A helix whose lattice holds every line of another and more (C3 at 30 degrees
        has the lines of C6 at 30 and, between them, those of the odd multiples of
        3) puts the extra lines where the transform has a gap. They cost it
        nothing in the contrast of the lines it has right, so they are counted here:
        a line is there if the transform along its rows, whatever its profile along
        X, is ``z_min`` noise sigmas or more (:meth:`line_profiles` with ``flat``).
        Only the lines that can be read are counted: those whose rows are within the
        transform and the resolution limit, and that can carry signal at the radius.

        Parameters
        ----------
        heights, orders : numpy.ndarray
            The lines of the helix (``layerlines.layer_line_heights``, with the
            radius, so that the lines that cannot carry signal are left out).
        radius : float
            A.
        z_min : float, optional
            Defaults to :data:`LINE_Z_MIN`.

        Returns
        -------
        float
            From 0 to 1; 1 when no line can be read.
        """
        keep = np.asarray(heights) > 0
        z = self.line_profiles(
            np.asarray(heights)[keep], np.asarray(orders)[keep], radius, flat=True
        )
        if len(z) == 0:
            return 1.0
        return float(np.mean(z >= z_min))

    def contrast(self, model):
        """Correlation of the excess with ``model``, once the mean of the model over each ring is taken out.

        The lines have to be stronger than the transform between them at the
        same resolution, not than the smooth fall-off of the whole transform.
        """
        m = model[self.valid]
        mean = (
            np.bincount(self._ring, weights=m, minlength=len(self._count)) / self._count
        )
        centred = m - mean[self._ring]
        scale = np.sqrt((centred**2).sum())
        if scale < 1e-9:
            return 0.0
        return float((self._excess_valid * centred).sum() / scale)


def _centred_cross_meridian(image, cutoff_res, apix, recentre=False):
    """The excess of the power over the noise, and the signed strength of each layer-line row.

    The axis is along the rows. The signed strength of a row is the sum, over
    its pixels on one side of the meridian, of the product of the transform with
    the conjugate of that of the mirror pixel, as a phasor weighted by how far
    both stand out of the noise. Its real part is positive for even orders and
    negative for odd ones when the axis is in the middle of the box.

    Parameters
    ----------
    image : numpy.ndarray
        2D image of a straight filament, the helical axis along the rows.
    cutoff_res : float
        Resolution limit, A.
    apix : float
        Pixel size, A.
    recentre : bool, optional
        Whether to take out an offset of the axis from the middle of the box first,
        the one that makes the phases of each line agree along it
        (``helix_transform.meridian_offset``). Defaults to False: HILL centres the
        images it searches (``hill_compute.images_for_indexing``), and where a line
        holds orders of both parities (``n`` and ``n + 11`` of a flagellar
        filament) the phases along it do not agree at any offset, and the offset
        that comes closest was 2 to 4 pixels off and scrambled the parities.

    Returns
    -------
    excess : numpy.ndarray
        ``power / noise - 1`` in the layout of ``rfft2``.
    rows : numpy.ndarray
        The layer-line rows, 1 to ``ny // 2 - 1``.
    signed : numpy.ndarray
        The complex signed strength of each of those rows.
    quality : float
        The signal-weighted mean cosine of twice the phase difference (1 at 0 or 180
        degrees, 0 for random phases) over the strongest 5% of the pixels, from -1
        to 1: how clean the phase difference of the image is (the dark lines of the PD plot of HILL,
        against its mosaic).
    signed_cum, weight_cum : numpy.ndarray
        Per row, the signed strength and the sum of the weights of its pixels from
        the meridian out: column ``k`` sums the columns 1 to ``k`` of the transform
        (column 0 is 0, the last holds all of ``signed``).
    """
    from . import helix_transform

    ny, nx = image.shape
    img = np.roll(np.asarray(image, dtype=float) - np.mean(image), -(nx // 2), axis=1)
    # meridian_offset takes the filament horizontal and gives the offset across it
    offset = helix_transform.meridian_offset(img.T) if recentre else 0.0
    F = np.fft.fft2(img)
    F_half = F[:, : nx // 2 + 1]
    power = F_half.real**2 + F_half.imag**2
    excess = power / helix_transform.ring_noise(power) - 1.0
    k_max = int(nx * apix / cutoff_res)
    xs = np.arange(1, min(k_max, nx // 2 - 1) + 1)
    rows = np.arange(1, ny // 2)
    mirror = (-rows) % ny
    cross = F[np.ix_(rows, xs)] * np.conj(F[np.ix_(rows, (-xs) % nx)])
    weight = np.sqrt(
        np.maximum(excess[np.ix_(rows, xs)], 0.0)
        * np.maximum(excess[np.ix_(mirror, xs)], 0.0)
    )
    phasor = weight * cross / np.maximum(np.abs(cross), 1e-30)
    phasor = phasor * np.exp(4j * np.pi * xs[None, :] / nx * offset)
    # cos(2 phase difference): 1 at 0 or 180 degrees, -1 at 90, 0 for random phases
    c2 = ((phasor / np.maximum(weight, 1e-30)) ** 2).real
    strong = weight > np.percentile(weight, 95)
    quality = float(
        (weight[strong] * c2[strong]).sum() / max(weight[strong].sum(), 1e-30)
    )
    signed_cum = np.zeros((len(rows), len(xs) + 1), dtype=complex)
    np.cumsum(phasor, axis=1, out=signed_cum[:, 1:])
    weight_cum = np.zeros((len(rows), len(xs) + 1))
    np.cumsum(weight, axis=1, out=weight_cum[:, 1:])
    return excess, rows, phasor.sum(axis=1), quality, signed_cum, weight_cum


def radial_density(images, apix, cutoff_res):
    """The radial density of the helix: its circular average, from the axial average of the images.

    The mean of a straightened image along the axis is the projection of the helix
    averaged along its axis, which is a tube with the density of a circular
    average. The profile across it is centred (the filament may be off the middle
    by a fraction of a pixel), made even and taken to zero at the edges. Its
    transform is the equator of the layer-line transform, ``G_0(X) = integral of
    rho(r) J_0(2 pi X r) 2 pi r dr``, so the density is the inverse Hankel
    transform of it, ``rho(r) = integral of G_0(X) J_0(2 pi r X) 2 pi X dX``, up to
    the resolution limit with a cosine taper (the equivalent of the inverse Abel
    transform of the profile, done in Fourier space). On the maps of 14 helical
    EMDB entries it matched the cylindrical average of the map, at the same
    resolution, with a correlation of 0.99 or more and its 50% and 95% mass radii
    within 1 A. A fit of non-negative shells to the profile, used before, turned it
    into spikes and cut its outer edge by up to 12 A.

    Parameters
    ----------
    images : sequence of numpy.ndarray
        Straightened images, the helical axis along the rows.
    apix : float
        Pixel size, A.
    cutoff_res : float
        Resolution limit, A.

    Returns
    -------
    r : numpy.ndarray
        Radii, A, from 0 in steps of ``apix``, as far as half the width of the box.
    rho : numpy.ndarray
        The density at those radii (arbitrary scale; the taper leaves small
        ripples, which may be negative).
    """
    from scipy.special import j0

    nx = images[0].shape[1]
    profile = np.mean(
        [np.mean(np.asarray(i, dtype=float), axis=0) for i in images], axis=0
    )
    edge = max(nx // 16, 2)
    profile = profile - 0.5 * (profile[:edge].mean() + profile[-edge:].mean())
    x = np.arange(nx, dtype=float)
    # the centre: where the profile is most alike its own mirror image
    shifts = np.arange(-(nx // 8), nx // 8 + 1)
    match = np.array(
        [
            np.dot(
                profile, np.interp(2.0 * (nx // 2 + s) - x, x, profile, left=0, right=0)
            )
            for s in shifts
        ]
    )
    k = int(np.argmax(match))
    shift = float(shifts[k])
    if 0 < k < len(shifts) - 1:  # to a fraction of a pixel
        a, b, c = match[k - 1], match[k], match[k + 1]
        if a - 2.0 * b + c < 0:
            shift += 0.5 * (a - c) / (a - 2.0 * b + c)
    centre = nx // 2 + shift
    half = nx // 2
    xs = np.arange(0, half + 1, dtype=float)  # pixels from the centre
    even = 0.5 * (
        np.interp(centre + xs, x, profile, right=0)
        + np.interp(centre - xs, x, profile, left=0)
    )
    r = xs * apix
    # the equator: the transform of the even profile (both sides of the centre)
    # fine enough that J_0 does not alias up to the edge of the box
    f = np.linspace(0.0, 1.0 / cutoff_res, max(256, int(4.0 * r[-1] / cutoff_res) + 1))
    weight = np.where(xs == 0, 1.0, 2.0) * apix
    g0 = (weight * even * np.cos(2.0 * np.pi * f[:, None] * r[None, :])).sum(axis=1)
    taper = 0.5 * (1.0 + np.cos(np.pi * f / f[-1]))
    rho = (
        (g0 * taper * 2.0 * np.pi * f)[None, :] * j0(2.0 * np.pi * r[:, None] * f)
    ).sum(axis=1) * (f[1] - f[0])
    return r, rho


def prepare(images, apix, cutoff_res, radial=False, pd_weight=None, recentre=False):
    """The spectra of a set of images of one helix, summed.

    Parameters
    ----------
    images : sequence of numpy.ndarray
        2D images of the same shape, each with the helical axis along the rows
        (vertical, as HILL keeps it).
    apix : float
        Pixel size, A.
    cutoff_res : float
        Resolution limit, A.
    radial : bool, optional
        Whether to take the radial density of the helix from the images
        (:func:`radial_density`) for the Bessel profile of each layer line, instead
        of a single radius given by the user. Defaults to False: on the 13 default
        class averages of HILL it was worse than the radius (see :func:`index_images`).
    pd_weight : {None, "image"}, optional
        How the phase difference across the meridian (PD) says how far each image
        is to be believed. ``"image"``: an image counts with the square of the
        coherence of its PD (the cosine of twice the phase difference over its
        strongest 5% of pixels), so that images with a clean PD (the dark lines of
        HILL's PD plot) outweigh those with a mosaic. On the 13 default class
        averages of HILL it left the right answer as it was and widened the margin
        of the best candidate over the second by 5 to 10%; weighting each pixel of
        the power by the local coherence as well was worse (C6 first on 7 of 13
        single images, from 10). Defaults to None: all alike.
    recentre : bool, optional
        Whether each image's axis is put in the middle of its box first
        (:func:`_centred_cross_meridian`). Defaults to False: the images are taken
        as centred.

    Returns
    -------
    _Spectra

    Raises
    ------
    ValueError
        For no images, or images that differ in shape.
    """
    images = [np.asarray(i, dtype=float) for i in images]
    if not images:
        raise ValueError("no images")
    if any(i.shape != images[0].shape for i in images):
        raise ValueError("the images must all have the same shape")
    excess, signed, signed_cum, weight_cum = 0.0, 0.0, 0.0, 0.0
    weights = []
    for image in images:
        e, rows, s, quality, s_cum, w_cum = _centred_cross_meridian(
            image, cutoff_res, apix, recentre
        )
        w = max(quality, 0.0) ** 2 if pd_weight == "image" else 1.0
        excess, signed = excess + w * e, signed + w * s
        signed_cum, weight_cum = signed_cum + w * s_cum, weight_cum + w * w_cum
        weights.append(w)
    density = radial_density(images, apix, cutoff_res) if radial else None
    # noise adds in quadrature: the z-scores are scaled by the root of the sum of the
    # squares of the weights, which is the number of images when they are equal
    w = np.array(weights)
    if w.sum() <= 0:  # no image has a clean phase difference
        raise ValueError("no image has a phase difference to weigh by")
    n_effective = float((w**2).sum()) if pd_weight == "image" else len(images)
    return _Spectra(
        images[0].shape,
        apix,
        cutoff_res,
        excess,
        rows,
        signed,
        n_effective,
        density=density,
        signed_cum=signed_cum,
        weight_cum=weight_cum,
    )


_NO_ORDER = 1 << 29  # a row with no line of that parity


def _row_orders(spectra, heights, orders):
    """The lowest order of each parity a helix puts on each row, within a row of it.

    Parameters
    ----------
    spectra : _Spectra
    heights, orders : numpy.ndarray
        The lines of the helix (``layerlines.layer_line_heights``).

    Returns
    -------
    lo, hi : numpy.ndarray
        For the rows 1 .. ``ny // 2 - 1`` (index ``row - 1``): the lowest
        ``|order|`` near the row, and the lowest of the other parity
        (:data:`_NO_ORDER` for none).
    """
    ny = spectra.shape[0]
    n_rows = len(spectra.rows)
    centres = np.rint(np.abs(heights) * (ny * spectra.apix)).astype(np.intp)
    abs_orders = np.abs(np.asarray(orders, dtype=np.intp))
    in_range = centres <= n_rows + 1
    best = []
    for parity in (0, 1):
        pick = in_range & ((abs_orders & 1) == parity)
        lowest = np.full(n_rows + 3, _NO_ORDER, dtype=np.intp)
        np.minimum.at(lowest, centres[pick], abs_orders[pick])
        best.append(
            np.minimum(np.minimum(lowest[:-2], lowest[1:-1]), lowest[2:])[:n_rows]
        )
    return np.minimum(*best), np.maximum(*best)


def _read_columns(phase_columns, lo, hi, k_end):
    """The columns of each row that tell the parity of its lowest order.

    From where the lowest order ``lo`` can start to where the lowest order of the
    other parity ``hi`` can (:meth:`_Spectra.phase_columns`); a row with no line
    is read nowhere and all of it is before its start.

    Returns
    -------
    k_lo, k_hi : numpy.ndarray
        Indices of :attr:`_Spectra.signed_cum`: the columns ``k_lo + 1 .. k_hi``
        are read, those up to ``k_lo`` are nearer the meridian than ``lo`` starts.
    """
    top = len(phase_columns) - 1
    has_lo = lo < _NO_ORDER
    k_lo = np.where(
        has_lo, phase_columns[np.where(has_lo, np.minimum(lo, top), 0)], k_end
    )
    has_hi = hi < _NO_ORDER
    k_hi = np.where(
        has_hi, phase_columns[np.where(has_hi, np.minimum(hi, top), 0)], k_end
    )
    return k_lo, np.maximum(k_hi, k_lo)


def parity_agreement(spectra, heights, orders, radius=None):
    """How well the parities of the orders of the lines of a helix agree with the phases.

    Near the meridian a layer line is the Bessel function of the lowest order on it,
    and the phases across the meridian differ by 0 for an even order and by 180
    degrees for an odd one. Farther out the orders above it start too, and once one
    of the other parity has (on every line of a flagellar filament, where ``n`` and
    ``n + 11`` meet) the phase difference is neither. With ``radius``, a line is
    read only from where its lowest order can start to where the lowest of the other
    parity can; what lies nearer the meridian than its lowest order can start counts
    against it, as does a row with signal and no line. The orders start at
    ``layerlines.bessel_onsets`` over ``2 pi radius``.

    Parameters
    ----------
    spectra : _Spectra
        From :func:`prepare`.
    heights, orders : numpy.ndarray
        The lines of the helix (``layerlines.layer_line_heights``).
    radius : float, optional
        The outer radius, A. Without it each row is read whole and its lowest order
        decides.

    Returns
    -------
    float
        From -1 to 1: the signed strength that the prediction explains (even
        order: 0 degrees, odd order: 180), as a share of all the signed strength of
        the parts of the rows read and before them. A helix that leaves strong rows
        without a line, or gives a line the wrong parity, scores low.
    """
    ny = spectra.shape[0]
    rows = spectra.rows
    usable = (rows > 3) & (rows / (ny * spectra.apix) <= 1.0 / spectra.cutoff_res)
    if len(orders) == 0 or not usable.any():
        return 0.0
    lo, hi = _row_orders(spectra, heights, orders)
    cum = spectra.signed_cum
    k_end = cum.shape[1] - 1
    if radius is None:
        k_lo = np.where(lo < _NO_ORDER, 0, k_end)
        k_hi = np.full(len(lo), k_end)
    else:
        top = int(np.max(np.where(hi < _NO_ORDER, hi, np.where(lo < _NO_ORDER, lo, 0))))
        k_lo, k_hi = _read_columns(spectra.phase_columns(radius, top), lo, hi, k_end)
    index = np.arange(len(lo))
    before = cum[index, k_lo]
    read = cum[index, k_hi] - before
    sign = np.where((lo & 1) == 0, 1.0, -1.0)
    total = float((np.abs(read) + np.abs(before))[usable].sum())
    if total <= 0.0:
        return 0.0
    return float((sign * read.real)[usable].sum() / total)


def bessel_model(spectra, heights, orders, radius, width=3.0):
    """The model of the power of the lines of a helix, in the layout of ``rfft2``.

    Each line is a Gaussian in ``Y`` times ``J_n(2 pi R X)**2`` of its order,
    scaled to a largest value of 1 within the resolution limit, so that every
    line counts alike whatever its order.

    Parameters
    ----------
    spectra : _Spectra
    heights, orders : numpy.ndarray
        The lines of the helix (``layerlines.layer_line_heights``).
    radius : float
        A.
    width : float, optional
        Full width at half maximum of each line, in pixels of the transform.

    Returns
    -------
    numpy.ndarray
    """
    from scipy.special import jv

    ny = spectra.shape[0]
    x_max = 1.0 / spectra.cutoff_res
    sigma = width / (ny * spectra.apix) / 2.3548
    fy, fx = spectra._fy, spectra._fx
    inside = fx <= x_max
    z = 2.0 * np.pi * radius * fx
    abs_orders = np.abs(orders).astype(int)
    kinds = np.unique(abs_orders)
    profiles = np.zeros((ny, len(kinds)))
    radial = np.zeros((len(kinds), len(fx)))
    for k, n in enumerate(kinds):
        ys = heights[abs_orders == n]
        for lo in range(0, len(ys), 64):
            d = fy[:, None] - ys[None, lo : lo + 64]
            profiles[:, k] = np.maximum(
                profiles[:, k], np.exp(-0.5 * (d / sigma) ** 2).max(axis=1)
            )
        j2 = jv(int(n), z) ** 2
        peak = j2[inside].max() if inside.any() else 0.0
        radial[k] = j2 / peak if peak > 0 else 0.0
    return profiles @ radial


def parity_of(spectra, csym, twist, rise, radius):
    """The parity agreement of a helix, read at its outer radius.

    Parameters
    ----------
    spectra : _Spectra
    csym : int
    twist, rise : float
        Degrees and A.
    radius : float
        The radius of the search, A; the lines and the parities are those at the
        outer radius (:func:`_outer`).

    Returns
    -------
    float
        :func:`parity_agreement`.
    """
    from helicon.lib import layerlines

    outer = _outer(spectra, radius)
    y_max = 1.0 / spectra.cutoff_res
    heights, orders = layerlines.layer_line_heights(
        twist, rise, csym, y_max=y_max, radius=outer, x_max=y_max
    )
    return parity_agreement(spectra, heights, orders, outer)


def _first_lobe(profile, n_images):
    """The first lobe of a layer line out from the meridian.

    Parameters
    ----------
    profile : numpy.ndarray
        The excess along the line from the meridian, summed over ``n_images``.
    n_images : float
        Its noise sigma per column is ``sqrt(n_images)``.

    Returns
    -------
    tuple or None
        ``(start, end, z)``: the columns where the lobe starts and ends and its
        significance, or None for a line with no lobe. The lobe is the first run
        of two or more columns that stand :data:`LOBE_SIGMA` out of the noise
        (smoothed over 3 columns), up to where it falls to :data:`LOBE_DIP` of its
        maximum so far.
    """
    from scipy.ndimage import uniform_filter1d

    profile = np.asarray(profile, dtype=float)
    smooth = uniform_filter1d(profile, 3, mode="nearest")
    sigma = np.sqrt(n_images / 3.0)
    above = smooth >= LOBE_SIGMA * sigma
    starts = np.flatnonzero(above[:-1] & above[1:])
    if len(starts) == 0:
        return None
    start = end = peak = int(starts[0])
    while end + 1 < len(profile) and above[end + 1]:
        end += 1
        if smooth[end] > smooth[peak]:
            peak = end
        elif (
            smooth[end] < LOBE_DIP * smooth[peak]
            and smooth[peak] - smooth[end] >= 2.0 * sigma
        ):
            break
    z = profile[start : end + 1].sum() / np.sqrt((end - start + 1) * n_images)
    return start, end, float(z)


def _score(spectra, csym, twist, rise, radii, model="mask"):
    """``(score, fit, parity, radius)`` of one helix: the best over the radii.

    ``model`` says what the lines are and how a fit is measured: ``"orders"`` the
    agreement of the lowest order the helix puts on each strong line with the order
    measured there (:meth:`_Spectra.order_agreement`), which may be negative;
    ``"lines"`` every line of the lattice with its own amplitude and the ``J_n**2``
    profile of its order along X, the fit being the sum of the squares of their
    significances; ``"mask"`` the lines kept from where each order starts
    (``layerlines.layer_line_mask``) and the contrast of the transform on them;
    ``"onset"`` the same lines, and the F1 of where they are against where the
    transform is (missing and extra lines both count against); ``"bessel"`` the
    whole ``J_n**2`` profile of each line and the correlation with the transform.
    The first is quick, for the first pass over many helices.

    Parameters
    ----------
    spectra : _Spectra
        From :func:`prepare`.
    csym : int
        Rotational symmetry of the helix.
    twist : float
        Degrees.
    rise : float
        A.
    radii : sequence of float
        The radii to try, A; only the first for the models that do not use it to rank
        them.
    model : str, optional
        One of :data:`MODELS`. Defaults to ``"mask"``.

    Returns
    -------
    score : float
        ``fit * parity``; 0 for a helix whose parities disagree with the phases.
    fit : float
        How well the lines fit the transform, by ``model``.
    parity : float
        The parity agreement (:func:`parity_of`), from -1 to 1.
    radius : float
        The radius, A, at which it fitted best.
    """
    from helicon.lib import layerlines

    x_max = 1.0 / spectra.cutoff_res
    masked = model in ("mask", "onset")  # the others take every line of the lattice
    heights, orders = layerlines.layer_line_heights(
        twist,
        rise,
        csym,
        y_max=x_max,
        radius=radii[0] if masked else None,
        x_max=x_max if masked else None,
    )
    parity = parity_of(spectra, csym, twist, rise, radii[0])
    if parity < MIN_PARITY:
        return 0.0, 0.0, parity, radii[0]
    lattice = heights
    if model == "onset":
        lattice, _ = layerlines.layer_line_heights(
            twist, rise, csym, y_max=x_max, radius=None, x_max=None
        )
    best = (0.0, 0.0, parity, radii[0])
    for radius in radii if model in ("bessel", "lines") else radii[:1]:
        if model == "bessel":
            fit = spectra.contrast(bessel_model(spectra, heights, orders, radius))
        elif model == "lines":
            z = spectra.line_profiles(heights, orders, radius)
            fit = float((np.maximum(z, 0.0) ** 2).sum())
        elif model == "orders":
            fit = spectra.order_agreement(heights, orders, radius)
            return fit * parity, fit, parity, radius
        else:
            ny, nx = spectra.shape
            mask = layerlines.layer_line_mask(
                (ny, nx),
                spectra.apix,
                twist,
                rise,
                csym,
                radius,
                cutoff_res=spectra.cutoff_res,
                width=3.0,
            )
            fit = (
                spectra.onset_f1(lattice, mask)
                if model == "onset"
                else spectra.contrast(mask**2)
            )
        if fit * parity > best[0]:
            best = (fit * parity, fit, parity, radius)
    return best


def _stacked_rings(csym, twist, tolerance):
    """Whether ``csym * twist`` is a whole turn, within ``tolerance`` degrees.

    Such a helix is a stack of rings with no turn between them: its lines are all
    at ``m / rise`` and all of order 0, which the meridian and the equator of any
    helix fill, so it says nothing about the helical symmetry.

    Parameters
    ----------
    csym : int
        Rotational symmetry.
    twist : float
        Degrees.
    tolerance : float
        Degrees.

    Returns
    -------
    bool
    """
    turn = (csym * twist) % 360.0
    return min(turn, 360.0 - turn) <= tolerance


def twist_limit(csym: int) -> float:
    """The largest twist that is a helix of its own with this csym, degrees.

    With ``csym``-fold symmetry the twists ``t`` and ``t + 360 / csym`` place the
    subunits alike, and a power spectrum cannot tell ``t`` from ``-t``: the
    distinct twists run from 0 to ``180 / csym`` (180 for C1, 60 for C3).

    Parameters
    ----------
    csym : int

    Returns
    -------
    float
    """
    return 180.0 / int(csym)


def folded_twist(csym: int, twist: float) -> float:
    """The twist of the same helix between 0 and :func:`twist_limit`, degrees.

    Parameters
    ----------
    csym : int
    twist : float
        Degrees, of either hand.

    Returns
    -------
    float
        C8 at 43.5 degrees is C8 at 1.5 (43.5 - 45, of the other hand).
    """
    period = 360.0 / int(csym)
    t = float(twist) % period
    return min(t, period - t)


def _j_max_for(csym: int, radius: float, x_max: float) -> int:
    from helicon.lib import layerlines

    z_max = 2.0 * np.pi * radius * x_max
    on = layerlines.bessel_onsets(int(z_max) + 8)
    n_cap = int(np.searchsorted(on, z_max, side="right")) - 1
    n_cap = (max(n_cap, 0) // csym) * csym
    return n_cap // csym


class _MaskContrastTable:
    """Precomputed per-``(csym, radius)`` weights for evaluating ``spectra.contrast(mask**2)`` across grids."""

    def __init__(self, spectra: _Spectra, csym: int, radius: float, width: float = 3.0):
        from helicon.lib import layerlines

        ny, nx = spectra.shape
        apix = spectra.apix
        x_max = min(0.5 / apix, 1.0 / spectra.cutoff_res)
        self.csym = int(csym)
        self.x_max = float(x_max)
        self.y_max_parity = float(1.0 / spectra.cutoff_res)
        self.sigma_pix = width / 2.3548

        self.j_max_mask = _j_max_for(self.csym, radius, self.x_max)
        # the parities are read at the outer radius (parity_of)
        outer = _outer(spectra, radius)
        self.j_max_parity = _j_max_for(self.csym, outer, self.y_max_parity)
        self.n_levels_mask = self.j_max_mask + 1
        self.n_levels_parity = self.j_max_parity + 1
        self.phase_columns = spectra.phase_columns(outer, self.j_max_parity * self.csym)

        half_rows = (ny - 1) // 2
        row_has_valid = spectra.valid[1 : half_rows + 1].any(axis=1)
        self.rows_pos = (np.flatnonzero(row_has_valid) + 1).astype(np.intp)
        n_ry = len(self.rows_pos)
        self.n_ry = n_ry

        fx = spectra._fx
        levels = np.arange(self.n_levels_mask, dtype=np.intp) * self.csym
        onsets_all = layerlines.bessel_onsets(max(int(levels[-1]), 1)) / (
            2.0 * np.pi * radius
        )
        start = onsets_all[levels]
        col_level = np.clip(
            np.searchsorted(start, fx, side="right") - 1, 0, self.n_levels_mask - 1
        ).astype(np.intp)

        valid_sub = spectra.valid[self.rows_pos]
        used_levels = (
            np.unique(col_level[valid_sub.any(axis=0)])
            if n_ry > 0
            else np.empty(0, dtype=np.intp)
        )
        self.used_levels = used_levels
        n_used = len(used_levels)
        if n_ry == 0 or n_used == 0:
            self.w_num_flat = np.empty(0)
            self.w_sq_flat = np.empty(0)
            self.a_ring = np.empty((0, 0))
            self.inv_ring_count = np.empty(0)
            return

        fy = spectra._fy
        edge = 0.1 * x_max
        fy_pix = np.fft.fftfreq(ny)[:, None] * ny
        fx_pix = np.arange(nx // 2 + 1)[None, :].astype(float)
        ring_2d = np.rint(np.hypot(fy_pix, fx_pix)).astype(np.intp)

        excess_centred_2d = np.zeros_like(spectra.excess)
        excess_centred_2d[spectra.valid] = spectra._excess_centred

        active_rings = np.unique(spectra._ring)
        ring_remap = np.full(len(spectra._count), -1, dtype=np.intp)
        ring_remap[active_rings] = np.arange(len(active_rings), dtype=np.intp)
        n_rings = len(active_rings)
        self.inv_ring_count = (1.0 / spectra._count[active_rings]).astype(np.float64)

        level_remap = np.full(self.n_levels_mask, -1, dtype=np.intp)
        level_remap[used_levels] = np.arange(n_used, dtype=np.intp)

        w_num = np.zeros((n_used, n_ry), dtype=np.float64)
        w_sq = np.zeros((n_used, n_ry), dtype=np.float64)
        a_ring = np.zeros((n_used * n_ry, n_rings), dtype=np.float64)

        for ry_idx, row in enumerate(self.rows_pos):
            mirror = ny - int(row)
            cols = np.flatnonzero(spectra.valid[row])
            r_freq = np.hypot(fy[row], fx[cols])
            taper_sq = np.clip((x_max - r_freq) / edge, 0.0, 1.0) ** 2
            ul = level_remap[col_level[cols]]
            ec_sum = excess_centred_2d[row, cols] + excess_centred_2d[mirror, cols]
            np.add.at(w_num[:, ry_idx], ul, ec_sum * taper_sq)
            np.add.at(w_sq[:, ry_idx], ul, 2.0 * (taper_sq**2))
            rings_here = ring_remap[ring_2d[row, cols]]
            np.add.at(a_ring, (ul * n_ry + ry_idx, rings_here), 2.0 * taper_sq)

        self.w_num_flat = w_num.ravel()
        self.w_sq_flat = w_sq.ravel()
        self.a_ring = a_ring


def _first_pass(spectra, csym, twists, rises, radius, tolerance=0.0):
    """The first-pass scores of one symmetry over some twists and all rises (a worker's share).

    Parameters
    ----------
    spectra : _Spectra
        From :func:`prepare`.
    csym : int
        The symmetry.
    twists, rises : sequence of float
        Degrees and A.
    radius : float
        A.
    tolerance : float, optional
        Twists within this many degrees of a stack of rings (:func:`_stacked_rings`)
        are skipped. Defaults to 0.

    Returns
    -------
    list of tuple
        ``(score, contrast, csym, twist, rise)`` for each helix with a positive score.
    """
    from threadpoolctl import threadpool_limits

    rises = np.asarray(rises, dtype=np.float64)
    n_rises = len(rises)
    if n_rises == 0 or len(twists) == 0:
        return []
    table = spectra._mask_table(csym, radius, width=3.0)
    if table.n_ry == 0 or len(table.used_levels) == 0:
        return []

    csym = table.csym
    ny = spectra.shape[0]
    ny_apix = ny * spectra.apix
    y_max_p = table.y_max_parity
    x_max_m = table.x_max

    rows = spectra.rows
    usable = (rows > 3) & (rows / ny_apix <= y_max_p)
    if not usable.any() or not np.abs(spectra.signed[usable]).sum() > 0.0:
        return []
    usable_rows_max = int(rows[usable][-1])
    # parity_agreement, for all the rises of a twist at once
    use = usable[:usable_rows_max].astype(np.float64)
    cum = spectra.signed_cum[:usable_rows_max]
    k_end = cum.shape[1] - 1
    row_index = np.arange(usable_rows_max)[None, :]

    m_max_p = np.floor(y_max_p * rises).astype(np.intp) + 1
    m_max_m = np.floor(x_max_m * rises).astype(np.float64) + 1.0
    m_all_p = int(m_max_p.max())
    ms_p = np.arange(-m_all_p, m_all_p + 1, dtype=np.float64)
    abs_ms_p = np.abs(ms_p)

    ks_p = np.arange(table.n_levels_parity, dtype=np.float64)
    ks_ord_p = np.arange(table.n_levels_parity, dtype=np.intp) * csym
    odd_level = (ks_ord_p & 1) == 1
    used_levels = table.used_levels
    n_ul = len(used_levels)
    n_km = int(used_levels[-1]) + 1
    ks_m = np.arange(n_km, dtype=np.float64)

    n_ry = table.n_ry
    fy_pos = table.rows_pos.astype(np.float64) / ny_apix
    inv_sigma_pix = 1.0 / table.sigma_pix
    inv_rises = 1.0 / rises
    max_c = usable_rows_max + 1

    chunk = min(24, n_rises)
    buf_ta = np.empty((chunk, n_km, n_ry), dtype=np.float64)
    buf_m = np.empty((chunk, n_km, n_ry), dtype=np.float64)
    buf_d = np.empty((chunk, n_km, n_ry), dtype=np.float64)
    buf_c = np.empty((chunk, n_ul, n_ry), dtype=np.float64)

    found = []
    with threadpool_limits(1):
        for twist in twists:
            twist_f = float(twist)
            if _stacked_rings(csym, twist_f, tolerance):
                continue
            p = np.where(twist_f != 0.0, 360.0 * rises / abs(twist_f), rises)
            inv_p = 1.0 / np.maximum(p, 1.0)
            limit_p = y_max_p + inv_p
            limit_m = x_max_m + inv_p
            max_u_p = float((limit_p * rises).max()) + 1e-9
            alpha = (csym * abs(twist_f) / 360.0) if twist_f != 0.0 else float(csym)

            # parity agreement across all rises at once
            u_grid = np.abs(ks_p[:, None] * alpha + ms_p[None, :])
            keep_km = u_grid <= max_u_p
            keep_km[0, ms_p < 0] = False
            k_idx, m_idx = np.nonzero(keep_km)
            u_kept = u_grid[k_idx, m_idx]
            abs_m_kept = abs_ms_p[m_idx]

            y = inv_rises[:, None] * u_kept[None, :]
            valid = (abs_m_kept[None, :] <= m_max_p[:, None]) & (y <= limit_p[:, None])
            centres = np.rint(y * ny_apix).astype(np.intp)
            valid &= centres <= max_c

            r_i, p_i = np.nonzero(valid)
            c_i = centres[r_i, p_i]
            # the lowest order of each parity on each row, within a row (_row_orders)
            lowest = []
            for odd in (False, True):
                pick = odd_level[k_idx[p_i]] == odd
                at = np.full((n_rises, max_c + 2), _NO_ORDER, dtype=np.intp)
                np.minimum.at(at, (r_i[pick], c_i[pick]), ks_ord_p[k_idx[p_i[pick]]])
                lowest.append(
                    np.minimum(np.minimum(at[:, :-2], at[:, 1:-1]), at[:, 2:])[
                        :, :usable_rows_max
                    ]
                )
            lo, hi = np.minimum(*lowest), np.maximum(*lowest)
            k_lo, k_hi = _read_columns(table.phase_columns, lo, hi, k_end)
            before = cum[row_index, k_lo]
            read = cum[row_index, k_hi] - before
            sign = np.where((lo & 1) == 0, 1.0, -1.0)
            total = (use * (np.abs(read) + np.abs(before))).sum(axis=1)
            parities = np.where(
                total > 0.0,
                (use * sign * read.real).sum(axis=1) / np.maximum(total, 1e-300),
                0.0,
            )

            keep_r = np.flatnonzero(parities >= MIN_PARITY)
            if len(keep_r) == 0:
                continue

            # closed-form nearest-integer layer-line profile & precomputed ring contrast
            a = ks_m * alpha
            for start_b in range(0, len(keep_r), chunk):
                kr = keep_r[start_b : start_b + chunk]
                b = len(kr)
                rises_b = rises[kr]
                m_max_b = m_max_m[kr]
                l_b = limit_m[kr] * rises_b
                m_lo = np.maximum(
                    -m_max_b[:, None], np.ceil(-l_b[:, None] - a[None, :] - 1e-12)
                )
                m_hi = np.minimum(
                    m_max_b[:, None], np.floor(l_b[:, None] - a[None, :] + 1e-12)
                )
                has_m = m_lo <= m_hi

                t = rises_b[:, None] * fy_pos[None, :]
                neg_scale_u2 = -(((ny_apix * inv_sigma_pix) / rises_b) ** 2)

                ta = buf_ta[:b]
                mm = buf_m[:b]
                dd = buf_d[:b]
                cc = buf_c[:b]

                np.subtract(t[:, None, :], a[None, :, None], out=ta)
                np.rint(ta, out=mm)
                np.clip(mm, m_lo[:, :, None], m_hi[:, :, None], out=mm)
                np.subtract(mm, ta, out=dd)
                np.abs(dd, out=dd)

                np.negative(t[:, None, :], out=ta)
                np.subtract(ta, a[None, :, None], out=ta)
                np.rint(ta, out=mm)
                np.clip(mm, m_lo[:, :, None], m_hi[:, :, None], out=mm)
                np.subtract(mm, ta, out=ta)
                np.abs(ta, out=ta)
                np.minimum(dd, ta, out=dd)

                dd[~has_m] = 1e9
                np.minimum.accumulate(dd, axis=1, out=dd)
                np.take(dd, used_levels, axis=1, out=cc)
                np.square(cc, out=cc)
                np.multiply(cc, neg_scale_u2[:, None, None], out=cc)
                np.exp(cc, out=cc)

                c_flat = cc.reshape(b, -1)
                num = c_flat @ table.w_num_flat
                sum_m2 = (c_flat**2) @ table.w_sq_flat
                ring_sums = c_flat @ table.a_ring
                var = sum_m2 - (ring_sums**2) @ table.inv_ring_count
                scale = np.sqrt(np.maximum(var, 0.0))
                contrasts = np.where(scale >= 1e-9, num / np.maximum(scale, 1e-30), 0.0)
                scores = contrasts * parities[kr]

                for idx_in_b in np.flatnonzero(scores > 0.0):
                    ri = int(kr[idx_in_b])
                    found.append(
                        (
                            float(scores[idx_in_b]),
                            float(contrasts[idx_in_b]),
                            csym,
                            twist_f,
                            float(rises[ri]),
                        )
                    )
    return found


_WORKER_SPECTRA = []


def _pool_context():
    """The way to start worker processes: from a fork server that has this module loaded.

    Workers forked from a server process that imported this module once start in
    milliseconds, where a spawned one imports helicon (with numba) again, several
    seconds, and slower when many do it at once; and the server is a process of
    its own, so forking it is safe where forking a web server running threads is
    not. Where there is no fork server (Windows) they are spawned.

    Returns
    -------
    multiprocessing.context.BaseContext
    """
    from .pools import pool_context

    return pool_context()


def _init_worker(spectra):
    """Give a worker process the spectra once, not with every share of the work.

    Parameters
    ----------
    spectra : _Spectra
        From :func:`prepare`.
    """
    _WORKER_SPECTRA[:] = [spectra]


def _first_pass_in_worker(csym, twists, rises, radius, tolerance):
    return _first_pass(_WORKER_SPECTRA[0], csym, twists, rises, radius, tolerance)


def _run_first_pass(
    spectra, csyms, twists, rises, radius, workers, progress, step_twist=1.0
):
    """All of the first pass, in ``workers`` processes when it is worth it.

    Parameters
    ----------
    spectra : _Spectra
        From :func:`prepare`.
    csyms : list of int
        The symmetries to try.
    twists, rises : numpy.ndarray
        Degrees and A. A symmetry tries only the twists up to its
        :func:`twist_limit`: the others are the same helices again.
    radius : float
        A.
    workers : int or None
        Processes; None to time a sample and give each a few seconds of work.
    progress : callable or None
        ``progress(done, total)``, called as the shares finish.
    step_twist : float, optional
        Degrees between twists; a symmetry skips the twists within ``csym *
        step_twist`` of a stack of rings. Defaults to 1.

    Returns
    -------
    list of tuple
        The first-pass scores, as :func:`_first_pass` returns them.
    """
    import logging

    twists = np.asarray(twists, dtype=np.float64)
    twists_of = {c: twists[twists <= twist_limit(c) + 1e-9] for c in csyms}
    csyms = [c for c in csyms if len(twists_of[c])]
    n_pairs = sum(len(twists_of[c]) for c in csyms)
    if not csyms:
        return []
    estimate = None
    if workers is None:
        import time

        import helicon

        # a worker holds its own copy of the spectra and its own caches, and
        # costs something to start: time a sample here and give each worker a
        # few seconds of work rather than every CPU a sliver of it
        # the first call pays for imports and caches, which the timing should not
        _first_pass(spectra, csyms[0], twists[:1], rises[:1], radius)
        # a few (csym, twist) pairs spread over both: the cost of a candidate
        # grows with its number of lines, which falls with csym and with twist
        pairs = []
        for k in range(7):
            csym = csyms[k % len(csyms)]
            own = twists_of[csym]
            pairs.append((csym, own[(k * len(own)) // 7]))
        start = time.perf_counter()
        for csym, twist in pairs:
            _first_pass(spectra, csym, [twist], rises, radius)
        estimate = (time.perf_counter() - start) / len(pairs) * n_pairs
        workers = min(
            int(helicon.available_cpu(mem_gb_per_cpu=0.5)),
            max(1, int(estimate / SECONDS_PER_WORKER)),
        )
    # many small shares, the costly ones (low csym, many lines) first, so that the
    # pool balances itself: a slow share started last would hold up the end
    per_share = max(1, n_pairs // (8 * max(workers, 1)))
    tasks = [
        (csym, twists_of[csym][k : k + per_share])
        for csym in sorted(csyms)
        for k in range(0, len(twists_of[csym]), per_share)
    ]
    workers = max(1, min(workers, len(tasks)))
    from helicon.lib.system import has_real_threads

    if not has_real_threads():
        # e.g. Pyodide: ProcessPoolExecutor cannot fork/spawn at all
        workers = 1
    logging.getLogger(__name__).info(
        "layer-line search: %d candidates in %d shares, %d process%s%s",
        n_pairs * len(rises),
        len(tasks),
        workers,
        "" if workers == 1 else "es",
        f" (about {estimate:.0f} s of work on one)" if estimate is not None else "",
    )
    found = []
    if workers == 1:
        for k, (csym, chunk) in enumerate(tasks):
            found += _first_pass(spectra, csym, chunk, rises, radius, csym * step_twist)
            if progress is not None:
                progress(k + 1, len(tasks))
        return found
    from concurrent.futures import ProcessPoolExecutor, as_completed

    with ProcessPoolExecutor(
        workers,
        mp_context=_pool_context(),
        initializer=_init_worker,
        initargs=(spectra,),
    ) as pool:
        futures = [
            pool.submit(
                _first_pass_in_worker, csym, chunk, rises, radius, csym * step_twist
            )
            for csym, chunk in tasks
        ]
        for k, future in enumerate(as_completed(futures)):
            found += future.result()
            if progress is not None:
                progress(k + 1, len(tasks))
    return found


def _distinct_lattices(places, step_twist, step_rise, limit=None):
    """The places of the first pass that put their lines at different heights.

    Two places put their lines at the same heights when they have the same rise
    and the same ``csym * twist`` (modulo 360 degrees, of either hand), within two
    steps of the search.

    Parameters
    ----------
    places : sequence of tuple
        ``(score, contrast, csym, twist, rise)``, the best first.
    step_twist, step_rise : float
        The steps of the first pass.
    limit : int, optional
        How many to keep; all by default.

    Returns
    -------
    list of tuple
        The first place of each set of lines, in the order given.
    """

    def turn_apart(a, b):
        # degrees between two csym * twist, as layer lines see them
        return min(
            min(d % 360.0, 360.0 - d % 360.0) for d in (a - b, a + b)  # either hand
        )

    kept = []
    for place in places:
        csym, twist, rise = place[2:5]
        if any(
            abs(rise - p[4]) <= 2.0 * step_rise
            and turn_apart(csym * twist, p[2] * p[3])
            <= 2.0 * max(csym, p[2]) * step_twist
            for p in kept
        ):
            continue
        kept.append(place)
        if limit is not None and len(kept) == limit:
            break
    return kept


def index_images(
    images,
    apix,
    radius,
    cutoff_res,
    csyms=(1, 2, 3, 4, 5, 6, 8),
    twists=(2.0, 180.0),
    rises=(3.0, 40.0),
    step_twist=1.0,
    step_rise=0.5,
    top=5,
    lattices=10,
    refine=True,
    model="orders",
    workers=None,
    progress=None,
    radial_profile=False,
    pd_weight=None,
    recentre=False,
    return_spectra=False,
    outer_radius=None,
    rank_lines=None,
):
    """Search for the csym, twist and rise of a helix from its straightened images.

    Parameters
    ----------
    images : sequence of numpy.ndarray
        2D images of one helix, the same shape, the axis along the rows. Several
        images (different class averages of one helix, say) are better than one:
        their scores add.
    apix : float
        Pixel size, A.
    radius : float
        Outer radius of the helix, A, roughly: ``RADIUS_FACTORS`` times it are
        tried.
    cutoff_res : float
        Resolution limit, A.
    csyms : sequence of int, optional
        The symmetries tried.
    twists, rises : tuple of float, optional
        Ranges of the twist (degrees, positive) and the rise (A) of the first pass.
        Each csym tries the twists up to its :func:`twist_limit` (180 degrees for
        C1, 90 for C2, 22.5 for C8): beyond it are the same helices again. The
        other csyms that put their lines at the same heights are listed with their
        twist folded into that range (:func:`folded_twist`), up to the end of
        ``twists`` and, as before, also below its start (the small twists of
        amyloids). Defaults to 2 to 180 degrees and 3 to 40 A.
    step_twist, step_rise : float, optional
        Steps of the first pass.
    top : int, optional
        How many candidates to return.
    lattices : int, optional
        How many of the best places of the lines of the first pass are followed up
        by trying every symmetry that puts its lines there.
    refine : bool, optional
        Whether to place the lines of each lattice to a finer grid before the
        symmetries are ranked.
    model : {"orders", "mask", "lines", "onset", "bessel"}, optional
        How the symmetries that put their lines at the same heights are ranked.
        They differ only in the Bessel order of each line (C4, C6 and C8 at the
        same ``csym * twist`` have orders 4k, 6k and 8k on the same lines).
        ``"orders"`` (the default): the order of each strong line is read from its
        profile along X at the given radius, and a helix scores by how many of them
        equal the lowest order it puts there (:meth:`_Spectra.order_agreement`), so
        that a line it lacks or a line it has in excess counts against it. On HILL's
        default class averages and on simulated C4, C6 and C8 helices it picked the
        symmetry in 14 of 15 cases (the miss: one real class average alone), for any
        lattice within 4 degrees of ``csym * twist`` and 0.4 A of the rise. It needs
        the radius from the images (HILL's mean radius did as well as its tube);
        a radius off by the ratio of two orders swaps them, since where a line
        starts depends on ``n / radius``.
        ``"mask"``: the lines kept from where each order starts
        (``layerlines.layer_line_mask``), scored by their contrast in the transform.
        ``"lines"``, ``"onset"``, ``"bessel"``: per-line amplitudes with ``J_n**2``
        profiles, the F1 of predicted against observed lines, one ``J_n**2`` model
        for all lines; right on simulated helices, unreliable on real ones, where a
        lower symmetry can fit the profiles as well with amplitudes that leave its
        own low-order lines empty.

    workers : int, optional
        Processes for the first pass. By default a sample of it is timed and each
        process gets about :data:`SECONDS_PER_WORKER` of work, up to what
        ``helicon.available_cpu`` allows with half a GB each; the choice is logged.
        1 runs it here.
    progress : callable, optional
        ``progress(done, total)``, called as the shares of the first pass finish.
    radial_profile : bool, optional
        For the ``"orders"`` model: read the Bessel order of each strong line against
        the radial density of the helix taken from the images themselves (the axial
        average of a straightened image is the projection of its circular average:
        :func:`radial_density`), not against a single shell of the given ``radius``.
        The radius has to be estimated and decides which of C4, C6 and C8 is read
        (a radius off by the ratio of two orders swaps them), which is what this
        was to avoid. It does not help yet: on each of the 13 default class averages
        of HILL, searched alone, the radius of HILL (77.6 A) put C6 first on 10, the
        density of the image on 8 (image 11, one of the best, fell to third), and a
        single radius from the density, its centroid (80 to 86 A) on 8 and its peak
        (65 to 96 A) on 3. The density is a circular average that gives every
        layer line the same radial profile; a real helix does not. Defaults to False.

    pd_weight : {None, "image"}, optional
        Whether the coherence of the phase difference across the meridian weighs the
        images of the pooled spectra; see :func:`prepare`.
    recentre : bool, optional
        Whether each image's axis is put in the middle of its box first; see
        :func:`prepare`. Defaults to False: the images are taken as centred, as
        ``hill_compute.images_for_indexing`` gives them.
    return_spectra : bool, optional
        Also return the pooled spectra of the images, for
        :func:`layer_line_report`. Defaults to False.
    outer_radius : float, optional
        The outer edge of the helix measured on the images, A
        (``hill_compute.filament_radii``), from where the orders are read to start
        and the parities are read; kept with the spectra returned. ``radius`` is
        the radius of the bulk of the density, which decides the order of each line
        (HILL's estimate is about half the outer edge). By default
        :data:`OUTER_RADIUS_FACTOR` times ``radius``.
    rank_lines : bool, optional
        Whether the candidates are ranked by the table of layer lines
        (:func:`rank_by_lines`), over the members of at least
        :data:`LINES_LATTICES` lattices. By default, when the phases of the strong
        lines cannot tell odd orders from even ones (:func:`phases_are_clear`):
        then the search's own ranking, which rests on those parities and on the
        order read at one radius, fails. On the verticalized class averages of a
        flagellar filament (C1 65.4 degrees, 4.74 A; 7 and 13 images at about 4 A)
        the search put a sparse C8 lattice first and the right one out of its first
        40; the table put it first at 4.0 A and at 3.7 A for the 13, third at 3.7 A
        for the 7. None of the other test cases has phases that unclear.

    Returns
    -------
    list of Candidate
        The best candidates, the best first, each the best of its neighbourhood.
        Check the first few: symmetries that put their lines at the same heights
        (C4 at twist 45, C6 at 30, C8 at 22.5) score within a few per cent of each
        other. On the 13 class averages of HILL's default image, pooled in sets of
        2 to 8, the lattice was the first candidate every time and the exact answer
        was among the first three every time without added noise and in 5 of 6 runs
        of 8 images with three times the noise.

    Raises
    ------
    ValueError
        For an unknown ``model``, no images, or images of different shapes.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, not {model!r}")
    from helicon.lib import layerlines

    spectra = prepare(
        images,
        apix,
        cutoff_res,
        radial=radial_profile,
        pd_weight=pd_weight,
        recentre=recentre,
    )
    spectra.outer_radius = outer_radius
    radii = (
        [radius * f for f in RADIUS_FACTORS]
        if model in ("bessel", "lines")
        else [radius]
    )
    strong = layer_line_report(spectra, radius)
    by_lines = not phases_are_clear(strong) if rank_lines is None else bool(rank_lines)
    if by_lines:
        lattices = max(lattices, LINES_LATTICES)

    # the first pass: where are the lines
    found = _run_first_pass(
        spectra,
        list(csyms),
        np.arange(twists[0], twists[1] + 1e-9, step_twist),
        np.arange(rises[0], rises[1] + 1e-9, step_rise),
        radius,
        workers,
        progress,
        step_twist,
    )
    found.sort(reverse=True)
    places = _distinct_lattices(found, step_twist, step_rise, lattices)

    # where the lines are, to a finer grid, by the contrast of the mask
    if refine:
        for k, (score, contrast, csym, twist, rise) in enumerate(places):
            best_place = places[k]
            span = step_twist * 6.0 / csym
            ts = [float(t) for t in twist + np.linspace(-span, span, 5) if t > 0]
            rs = [
                float(r) for r in rise + np.linspace(-step_rise, step_rise, 5) if r > 0
            ]
            for cand in _first_pass(spectra, csym, ts, rs, radius):
                if cand[0] > best_place[0]:
                    best_place = cand
            places[k] = best_place
        # lattices apart before can refine to the same lines: each would list the
        # same members again
        places = _distinct_lattices(sorted(places, reverse=True), step_twist, step_rise)

    # the second: which symmetry, among those that put the lines there. The fits of
    # different lattices cannot be compared (a finer lattice has more lines), those
    # of the members of one can, so a lattice keeps its first-pass score and its
    # members share it out by their fits
    best = []
    for place_score, place_contrast, csym, twist, rise in places:

        def members_by(how, radii_used):
            found = []
            for other in csyms:
                # the same lines with another csym; its twist as that csym's own
                t = folded_twist(other, twist * csym / other)
                if not 0.0 < t <= twists[1] + 1e-9:
                    continue
                score, fit, parity, rad = _score(
                    spectra, other, t, rise, radii_used, model=how
                )
                if parity >= MIN_PARITY and (score > 0 or how == "orders"):
                    found.append((fit, other, t, parity, rad))
            return found

        members = members_by(model, radii)
        if model == "orders" and members and max(m[0] for m in members) <= 0:
            # no strong line to read an order from: rank the members by their masks
            members = members_by("mask", [radius])
        if not members:
            continue
        # the best member takes the lattice's score, the others less. Members of a
        # lattice have the same line heights and differ in the order of each line,
        # which is read from where it starts along X: what a wrong member gets
        # wrong is the strong lines it gives another order, so it loses with the
        # share of the best member's agreement it reaches, squared (none at all
        # when it disagrees with the transform on net)
        fits = np.array([m[0] for m in members])
        top_fit, spread = fits.max(), max(fits.max() - fits.min(), 1e-12)
        for fit, other, t, parity, rad in members:
            if model == "orders" and top_fit > 0:
                share = min(max(fit, 0.0) / top_fit, 1.0) ** MEMBER_POWER
            else:
                share = 1.0 - 0.5 * (top_fit - fit) / spread
            # lines it predicts where the transform has none
            lines = layerlines.layer_line_heights(
                t,
                rise,
                other,
                y_max=1.0 / cutoff_res,
                radius=rad,
                x_max=1.0 / cutoff_res,
            )
            precision = spectra.line_precision(*lines, rad) ** PRECISION_POWER
            best.append(
                Candidate(
                    other,
                    t,
                    rise,
                    place_contrast * parity * share * precision,
                    fit,
                    parity,
                    rad,
                )
            )
    best.sort(key=lambda c: -c.score)
    if by_lines:
        best = rank_by_lines(spectra, strong, best)
    return (best[:top], spectra) if return_spectra else best[:top]


def rank_by_lines(spectra, lines, candidates):
    """The candidates ranked by the table of layer lines: those whose lines agree with the images first.

    Each scores the strong lines that agree with it less those that disagree
    (:func:`check_lines`): a line it has no line for, a line whose power starts
    nearer the meridian than the lowest order it puts there can, or a line whose
    phases have the other parity; and less each line it puts where the images
    have none (:func:`missing_lines`), which a lattice denser than the images'
    would otherwise get for nothing. Of the flagellar class averages the table
    ranks, it moved the known symmetry from rank 17 to 2 and 14 to 2 (9 classes,
    limit 4.0 and 4.5 A) and 8 to 1 (13 classes stood upright by threshold), and
    kept rank 1 where it was; with the table forced on HILL's example (1 and 13
    classes), from 38 and 15 to 1. Equal counts keep the order given. This is what
    a person reads from the table, and what decides when the phases cannot tell
    odd orders from even ones: on flagellar class averages (orders n and n + 11 on
    every line) the search prefers sparse lattices that put high orders on the
    strongest lines, which the starts of those lines rule out.

    Parameters
    ----------
    spectra : _Spectra
    lines : sequence of LayerLine
        :func:`layer_line_report`.
    candidates : sequence of Candidate
        The best first, by the search's own score.

    Returns
    -------
    list of Candidate
        The same candidates, reordered, each with its ``score`` replaced by the
        lines it agrees with less those it disagrees with and those it misses
        (shifted to start at 0 for the worst), plus its share of the best search
        score of all, below 1, so that the scores still fall down the list.
    """
    candidates = list(candidates)
    if not candidates or not lines:
        return candidates
    nets = []
    for c in candidates:
        checks = [
            x["check"]
            for x in check_lines(spectra, lines, c.csym, c.twist, c.rise, c.radius)
        ]
        missing = missing_lines(spectra, lines, c.csym, c.twist, c.rise, c.radius)
        nets.append(
            sum(x == "agrees" for x in checks)
            - sum(x.startswith("disagrees") for x in checks)
            - MISSING_WEIGHT * len(missing)
        )
    top = max(max(c.score for c in candidates), 1e-30)
    worst = min(nets)
    ranked = sorted(range(len(candidates)), key=lambda i: (-nets[i], i))
    return [
        replace(
            candidates[i],
            score=float(nets[i] - worst) + 0.99 * max(candidates[i].score, 0.0) / top,
        )
        for i in ranked
    ]


# ── What the layer lines of the images say, line by line ─────────────

# a line of the report starts where its profile along X (smoothed over 3 columns)
# first reaches this share of its peak
START_FRACTION = 0.1
# below this clarity of the phase difference near the meridian, on most of the
# lines, the search cannot tell odd orders from even ones
CLEAR_PHASES = 0.3
# a helix cannot have a line that has this share of its power nearer the meridian
# than the lowest order the helix puts on it can start
FORBIDDEN_SHARE = 0.25
# nor one whose power there stands this many noise sigmas out: a separate lobe near
# the meridian (the J_1 lobe of a flagellar pitch line) is a small share of a line
# whose higher orders are far stronger, but it rules out a high order all the same.
# The known symmetries of the test cases reach 35 at most, wrong helices 100 and more
FORBIDDEN_Z = 50.0
# for that, what lies within this many 1 / (2 x outer radius) of where an order can
# start is left out: the transform of a filament of that width is smooth over
# 1 / (2 R) along X, so a strong line spreads that far before its onset
ONSET_MARGIN = 1.5
# what each line a helix puts where the images have none (missing_lines) costs it in
# the ranking by the table of layer lines, against 1 for a strong line that disagrees
MISSING_WEIGHT = 1.0


@dataclass
class LayerLine:
    """One strong layer line of the images (:func:`layer_line_report`).

    Attributes
    ----------
    row : int
        Its row of the transform.
    height : float
        ``Y``, 1/A.
    z : float
        How far it stands out of the noise, summed along X, in noise sigmas.
    start : float
        ``X`` where it starts away from the meridian, 1/A.
    max_order : int
        The highest lowest order it can have: a line of order ``n`` cannot start
        nearer the meridian than ``J_n`` allows at the outer radius.
    phase : float
        The phase difference across the meridian over its first stretch, from
        where it starts to where it first falls away, degrees from 0 (even order)
        to 180 (odd).
    clarity : float
        How much of the signal of that stretch agrees on 0 or on 180 degrees, from
        0 (random phases, or orders of both parities) to 1.
    stretch : tuple of int
        The indices of :attr:`_Spectra.signed_cum` that bound that stretch: its
        columns are ``stretch[0] + 1 .. stretch[1]``.
    """

    row: int
    height: float
    z: float
    start: float
    max_order: int
    phase: float
    clarity: float
    stretch: tuple = (0, 0)


def layer_line_report(spectra, radius, z_min=4.0):
    """The strong layer lines of the images, each with what it says of its lowest order.

    Near the meridian a line is the Bessel function of its lowest order: where it
    starts bounds that order (``J_n`` starts farther out the larger ``n``), and the
    phase difference across the meridian there is 0 degrees for an even order and
    180 for an odd one. These are what tell apart helices that put their lines at
    the same heights, so they are what to look at when the search cannot (lines
    where orders of both parities meet, rises finer than the resolution limit).

    Parameters
    ----------
    spectra : _Spectra
        From :func:`prepare` (or ``index_images(return_spectra=True)``).
    radius : float
        The radius of the search, A; the orders are bounded at the outer radius
        (:func:`_outer`).
    z_min : float, optional
        A row is a line if its excess, with its mirror row, summed along X stands
        this many noise sigmas out, and no less than the rows next to it.

    Returns
    -------
    list of LayerLine
        From the equator out.
    """
    from scipy import ndimage

    ny, nx = spectra.shape
    n_columns = int(
        np.searchsorted(spectra._fx, 1.0 / spectra.cutoff_res, side="right")
    )
    last_row = min(int(ny * spectra.apix / spectra.cutoff_res), ny // 2 - 1)
    found = []
    for row in range(4, last_row + 1):
        profile = spectra.excess[row, :n_columns] + spectra.excess[ny - row, :n_columns]
        z = profile.sum() / np.sqrt(2.0 * n_columns * spectra.n_images)
        if z >= z_min:
            found.append((row, float(z), profile))
    found = [
        line
        for line in found
        if all(line[1] >= o[1] for o in found if abs(o[0] - line[0]) == 1)
    ]
    outer = _outer(spectra, radius)
    onsets = spectra.onset_pixels(
        outer, int(2.0 * np.pi * outer / spectra.cutoff_res) + 8
    )
    k_end = spectra.signed_cum.shape[1] - 1
    lines = []
    for row, z, profile in found:
        smooth = ndimage.uniform_filter1d(profile, 3, mode="nearest")
        above = smooth >= START_FRACTION * smooth.max()
        start = int(np.argmax(above))
        end = start
        while end < n_columns and above[end]:
            end += 1
        # the columns start .. end - 1 (signed_cum sums the columns from 1)
        k_lo, k_hi = min(max(start, 1) - 1, k_end), min(end - 1, k_end)
        signed = spectra.signed_cum[row - 1, k_hi] - spectra.signed_cum[row - 1, k_lo]
        weight = spectra.weight_cum[row - 1, k_hi] - spectra.weight_cum[row - 1, k_lo]
        lines.append(
            LayerLine(
                row=row,
                height=row / (ny * spectra.apix),
                z=z,
                start=start / (nx * spectra.apix),
                max_order=int(np.searchsorted(onsets, start + 1.0, side="right")) - 1,
                phase=float(np.degrees(np.abs(np.angle(signed)))),
                clarity=float(abs(signed.real) / weight) if weight > 0 else 0.0,
                stretch=(k_lo, k_hi),
            )
        )
    return lines


def phases_are_clear(lines):
    """Whether the phases near the meridian tell odd orders from even ones on the lines.

    Parameters
    ----------
    lines : sequence of LayerLine
        :func:`layer_line_report`.

    Returns
    -------
    bool
        Whether the clarity of the lines, each weighted by the square root of its
        strength, averages :data:`CLEAR_PHASES` or more; True for no line.
    """
    if not lines:
        return True
    w = np.sqrt([line.z for line in lines])
    return float(np.dot(w, [line.clarity for line in lines]) / w.sum()) >= CLEAR_PHASES


def check_lines(spectra, lines, csym, twist, rise, radius):
    """What a helix puts on each strong layer line, and whether the line agrees.

    For each line of :func:`layer_line_report`: the lowest order the helix puts
    within a row of it, and the lowest of the other parity; whether that order can
    start where the line starts (at the outer radius); and the parity agreement of
    the part of the line where its lowest order is alone (as :func:`parity_agreement`
    reads it), which cannot be read where an order of the other parity starts as
    soon. Of that part, the stretch where the line starts is read (as a person
    reads the PD of a line), if it is within it: farther out, the higher orders of
    the same parity may be stronger, and their phases less clean. A line disagrees when the helix has no line within a row of it, when
    :data:`FORBIDDEN_SHARE` or more of its power lies nearer the meridian than its
    lowest order can start, or what lies there out of the spread of the line along
    X (:data:`ONSET_MARGIN`) stands :data:`FORBIDDEN_Z` noise sigmas out, or when
    its phases have the other parity.

    Parameters
    ----------
    spectra : _Spectra
    lines : sequence of LayerLine
    csym : int
    twist, rise : float
        Degrees and A.
    radius : float
        The radius of the search, A.

    Returns
    -------
    list of dict
        Per line: ``orders`` (tuple: the lowest order, and that of the other parity;
        empty for no line), ``before`` (the share of the power of the line nearer
        the meridian than that order can start), ``before_z`` (the significance,
        in noise sigmas, of what lies there out of the spread of the line),
        ``parity`` (from -1 to 1, or None where it cannot be read) and
        ``check`` (``"agrees"``, or ``"disagrees: ..."`` or ``"unclear: ..."`` with
        the reason).
    """
    from helicon.lib import layerlines

    outer = _outer(spectra, radius)
    y_max = 1.0 / spectra.cutoff_res
    heights, orders = layerlines.layer_line_heights(
        twist, rise, csym, y_max=y_max, radius=outer, x_max=y_max
    )
    lo, hi = _row_orders(spectra, heights, orders)
    top = int(np.max(np.where(hi < _NO_ORDER, hi, np.where(lo < _NO_ORDER, lo, 0))))
    k_end = spectra.signed_cum.shape[1] - 1
    k_lo, k_hi = _read_columns(spectra.phase_columns(outer, top), lo, hi, k_end)
    ny, nx = spectra.shape
    onsets = spectra.onset_pixels(outer, top)
    # the spread of a line along X, in columns
    spread = ONSET_MARGIN * nx * spectra.apix / (2.0 * outer)
    n_columns = int(
        np.searchsorted(spectra._fx, 1.0 / spectra.cutoff_res, side="right")
    )
    out = []
    for line in lines:
        i = line.row - 1
        if lo[i] >= _NO_ORDER:
            out.append(
                dict(
                    orders=(),
                    before=1.0,
                    before_z=0.0,
                    parity=None,
                    check="disagrees: no line",
                )
            )
            continue
        here = (int(lo[i]),) + ((int(hi[i]),) if hi[i] < _NO_ORDER else ())
        excess = (
            spectra.excess[line.row, :n_columns]
            + spectra.excess[ny - line.row, :n_columns]
        )
        power = np.maximum(excess, 0.0)
        k = int(np.ceil(onsets[lo[i]]))
        before = float(power[:k].sum() / max(power.sum(), 1e-30))
        # its significance, out of the spread of the line itself; the noise sigma
        # of a column of the two rows is sqrt(2 n_images)
        k = max(int(np.ceil(onsets[lo[i]] - spread)), 0)
        before_z = (
            float(excess[:k].sum() / np.sqrt(2.0 * k * spectra.n_images))
            if k > 0
            else 0.0
        )
        a, b = k_lo[i], k_hi[i]
        if max(a, line.stretch[0]) < min(b, line.stretch[1]):
            a, b = max(a, line.stretch[0]), min(b, line.stretch[1])
        weight = spectra.weight_cum[i, b] - spectra.weight_cum[i, a]
        signed = spectra.signed_cum[i, b] - spectra.signed_cum[i, a]
        sign = 1.0 if lo[i] % 2 == 0 else -1.0
        parity = float(sign * signed.real / weight) if weight > 0 else None
        if before >= FORBIDDEN_SHARE or before_z >= FORBIDDEN_Z:
            check = "disagrees: starts too far out"
        elif parity is None:
            check = "unclear: mixed parities"
        elif parity >= MIN_PARITY:
            check = "agrees"
        elif parity <= -MIN_PARITY:
            check = "disagrees: PD is " + ("odd" if sign > 0 else "even")
        else:
            check = "unclear: PD"
        out.append(
            dict(
                orders=here,
                before=before,
                before_z=before_z,
                parity=parity,
                check=check,
            )
        )
    return out


def missing_lines(spectra, lines, csym, twist, rise, radius):
    """The lines a helix puts where the images have none.

    :func:`check_lines` goes through the strong lines of the images, so a helix is
    not asked about the lines it predicts between them. These are they: each row
    from the equator to the last strong line (the highest resolution the images
    show lines to) where the helix puts a line whose order can start within the
    resolution limit (at the outer radius), and that is more than a row from every
    strong line. How weak the row is does not matter: a row that is not a strong
    line is empty. Beyond the last strong line the lines may only have faded, so
    those rows are not asked about. Lines within a row of each other are one line,
    as :func:`check_lines` takes them: rows that close cannot be told apart, and a
    lattice with lines on three neighbouring rows has not missed three lines.

    The right helix can miss a line too, one too weak to be seen (its subunits
    scatter little there): helices that share it miss it alike, so it does not
    change their order in :func:`rank_by_lines`.

    Parameters
    ----------
    spectra : _Spectra
    lines : sequence of LayerLine
        :func:`layer_line_report`.
    csym : int
    twist, rise : float
        Degrees and A.
    radius : float
        The radius of the search, A.

    Returns
    -------
    list of dict
        From the equator out, one per line: ``row`` and ``height`` (1/A) of its
        lowest order, ``order`` (the lowest the helix puts there) and ``z`` (the
        strength of its strongest row, in noise sigmas, as
        :func:`layer_line_report` reads a row).
    """
    from helicon.lib import layerlines

    if not len(lines):
        return []
    ny = spectra.shape[0]
    y_max = 1.0 / spectra.cutoff_res
    heights, orders = layerlines.layer_line_heights(
        twist, rise, csym, y_max=y_max, radius=_outer(spectra, radius), x_max=y_max
    )
    keep = (heights > 0) & (heights <= y_max)
    heights, orders = heights[keep], np.abs(np.asarray(orders)[keep])
    rows = np.rint(heights * ny * spectra.apix).astype(int)
    strong = np.array([line.row for line in lines], dtype=int)
    lowest = {}
    for height, order, row in zip(heights, orders, rows):
        if row < 4 or row > strong.max() or np.abs(strong - row).min() <= 1:
            continue
        if row not in lowest or order < lowest[row][1]:
            lowest[row] = (float(height), int(order))
    if not lowest:
        return []
    found = sorted(lowest.items())
    # the strength of each row as layer_line_report reads it, with its mirror row
    n_columns = int(
        np.searchsorted(spectra._fx, 1.0 / spectra.cutoff_res, side="right")
    )
    found_rows = np.array([row for row, _ in found])
    sums = spectra.excess[found_rows, :n_columns].sum(axis=1)
    sums += spectra.excess[ny - found_rows, :n_columns].sum(axis=1)
    z = sums / np.sqrt(2.0 * n_columns * spectra.n_images)
    # one line per group of rows spanning three (a row and those next to it)
    out = []
    k = 0
    while k < len(found):
        end = k + 1
        while end < len(found) and found[end][0] - found[k][0] <= 2:
            end += 1
        row, (height, order) = min(found[k:end], key=lambda f: f[1][1])
        out.append(
            dict(row=int(row), height=height, order=order, z=float(z[k:end].max()))
        )
        k = end
    return out
