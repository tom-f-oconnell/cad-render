"""Tiny software renderer (numpy only) for headless pictures of build123d parts.

No OpenGL, no display: triangles are sampled densely, resolved through a
z-buffer and flat shaded, then outlined where depth or surface direction
jumps.  Good enough to check a design by eye and to illustrate a README.

:func:`tessellate` (or :func:`mesh_of`) turns a build123d shape into a
:class:`Mesh`; :func:`render` draws a list of meshes.  Meshes are expected to
be closed solids with outward winding, as :func:`tessellate` makes them.

``render(..., dimensions=True)`` adds dimension lines for the overall size
along x, y and z; an :class:`Extent` dimensions something else instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Mesh:
    vertices: np.ndarray  # (n, 3)
    triangles: np.ndarray  # (m, 3) int
    color: tuple[float, float, float] = (0.7, 0.7, 0.72)


@dataclass
class Extent:
    """A box to put dimension lines on: its low and high corner, the axes to
    show, and a name written before each size."""

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    axes: str = "xyz"
    label: str = ""


def extent_of(meshes: list[Mesh], axes: str = "xyz", label: str = "") -> Extent:
    """The box around some meshes, to pass as ``render(..., dimensions=...)``."""
    pts = np.vstack([m.vertices for m in meshes])
    return Extent(tuple(pts.min(axis=0)), tuple(pts.max(axis=0)), axes, label)


def tessellate(shape, tolerance: float = 0.08, angular: float = 0.35):
    """Triangulate a shape: (vertices, triangles) with outward-facing winding.

    Unlike ``Shape.tessellate`` this skips the odd face that OpenCascade
    declines to mesh (sliver faces left by a boolean) instead of failing.
    """
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(shape.wrapped, tolerance, False, angular, True)
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    for face in shape.faces():
        loc = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, loc)
        if poly is None:
            continue
        trsf = loc.Transformation()
        base = len(verts)
        for i in range(1, poly.NbNodes() + 1):
            pnt = poly.Node(i).Transformed(trsf)
            verts.append((pnt.X(), pnt.Y(), pnt.Z()))
        flip = face.wrapped.Orientation() == TopAbs_REVERSED
        for i in range(1, poly.NbTriangles() + 1):
            a, b, c = poly.Triangle(i).Get()
            if flip:
                a, b = b, a
            tris.append((base + a - 1, base + b - 1, base + c - 1))
    return (
        np.array(verts, dtype=float).reshape(-1, 3),
        np.array(tris, dtype=np.int64).reshape(-1, 3),
    )


def mesh_of(shape, color=(0.7, 0.7, 0.72), tolerance: float = 0.08, angular: float = 0.35) -> Mesh:
    v, t = tessellate(shape, tolerance, angular)
    return Mesh(v, t, color)


def _basis(view_dir, up=(0, 0, 1)):
    d = np.asarray(view_dir, float)
    d /= np.linalg.norm(d)
    up = np.asarray(up, float)
    right = np.cross(d, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(d, (0, 1, 0))
    right /= np.linalg.norm(right)
    true_up = np.cross(right, d)
    return right, true_up, d


def render(
    meshes: list[Mesh],
    view_dir=(-1.0, 1.4, -0.8),
    up=(0, 0, 1),
    size=(1100, 900),
    margin: float = 0.06,
    background=(1.0, 1.0, 1.0),
    supersample: int = 2,
    scale: float | None = None,
    clip: tuple | None = None,
    dimensions=None,
    units: str = "mm",
) -> Image.Image:
    """Orthographic picture looking along ``view_dir``.

    ``clip = (point, normal)`` hides everything on the normal's side of a
    plane, which gives a (hollow) section view.

    ``dimensions`` adds dimension lines outside the picture, which is drawn
    smaller to make room.  ``True`` gives the size of everything drawn along
    x, y and z.  To dimension something else (the part of an assembly that
    stays put, say), pass its meshes, an :class:`Extent`, or a list of
    either: each gets its own lines, the later ones further out.  An axis
    that points along the view has no length in the picture, so its size is
    written in the corner instead.  Sizes are in the model's units, with
    ``units`` written after them.
    """
    right, true_up, d = _basis(view_dir, up)
    w, h = size[0] * supersample, size[1] * supersample

    pts = np.vstack([m.vertices for m in meshes])
    u_all, v_all = pts @ right, pts @ true_up
    u0, u1, v0, v1 = u_all.min(), u_all.max(), v_all.min(), v_all.max()
    extents = _extents(dimensions, meshes)
    font_px = max(12, round(min(size) / 42))
    room = _DIM_GAP + (len(extents) - 1) * (font_px + _DIM_STEP) + 1.2 * font_px if extents else 0.0
    room *= supersample  # pixels kept free on every side for the lines
    fit = min((w * (1 - 2 * margin) - 2 * room) / max(u1 - u0, 1e-9), (h * (1 - 2 * margin) - 2 * room) / max(v1 - v0, 1e-9))
    if fit <= 0:
        raise ValueError(f"a picture of {size[0]} x {size[1]} is too small for its dimension lines")
    px = fit if scale is None else scale * supersample
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2

    zbuf = np.full(w * h, np.inf)
    col = np.tile(np.asarray(background, float), (w * h, 1))
    nbuf = np.zeros((w * h, 3))

    light = -d + 0.35 * true_up - 0.25 * right
    light /= np.linalg.norm(light)

    for m in meshes:
        if len(m.triangles) == 0:
            continue
        tri = m.vertices[m.triangles]  # (T, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1)
        keep = ln > 1e-12
        tri, n = tri[keep], n[keep] / ln[keep, None]
        if clip is None:
            # The meshes are closed solids, so a triangle facing away is always
            # hidden behind one facing the viewer (unless a section opens them).
            front = n @ d < 0
            tri, n = tri[front], n[front]
        side = None
        if clip is not None:
            side = (tri - np.asarray(clip[0], float)) @ np.asarray(clip[1], float)
        # Screen coordinates (pixels) and depth along the view direction.
        sx = (tri @ right - cu) * px + w / 2
        sy = h / 2 - (tri @ true_up - cv) * px
        sz = tri @ d
        shade = np.abs(n @ light)
        shade = 0.38 + 0.62 * shade
        # Sample each triangle on a barycentric grid finer than a pixel.
        e = np.stack([sx, sy], axis=-1)
        edge = np.max(
            [
                np.linalg.norm(e[:, 0] - e[:, 1], axis=1),
                np.linalg.norm(e[:, 1] - e[:, 2], axis=1),
                np.linalg.norm(e[:, 2] - e[:, 0], axis=1),
            ],
            axis=0,
        )
        steps = np.ceil(edge * 1.6).astype(int) + 1
        for k in np.unique(steps):
            sel = np.nonzero(steps == k)[0]
            i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
            ok = (i + j) <= k
            b0 = (i[ok] / k).astype(float)
            b1 = (j[ok] / k).astype(float)
            b2 = 1.0 - b0 - b1
            bary = np.stack([b0, b1, b2], axis=1)  # (K, 3)
            # Chunk so a huge group never allocates gigabytes.
            chunk = max(1, int(4_000_000 // len(bary)))
            for s in range(0, len(sel), chunk):
                idx = sel[s : s + chunk]
                x = (sx[idx] @ bary.T).ravel()
                y = (sy[idx] @ bary.T).ravel()
                z = (sz[idx] @ bary.T).ravel()
                tid = np.repeat(idx, len(bary))
                xi = np.floor(x).astype(np.int64)
                yi = np.floor(y).astype(np.int64)
                inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
                if side is not None:
                    inside &= (side[idx] @ bary.T).ravel() <= 0
                xi, yi, z, tid = xi[inside], yi[inside], z[inside], tid[inside]
                flat = yi * w + xi
                near = z < zbuf[flat]
                flat, z, tid = flat[near], z[near], tid[near]
                order = np.argsort(-z, kind="stable")  # nearest written last
                flat, z, tid = flat[order], z[order], tid[order]
                zbuf[flat] = z
                col[flat] = np.asarray(m.color)[None, :] * shade[tid, None]
                nbuf[flat] = n[tid]

    zimg = zbuf.reshape(h, w)
    img = col.reshape(h, w, 3)
    nimg = nbuf.reshape(h, w, 3)

    # Outlines: where depth jumps or the surface turns sharply.
    hit = np.isfinite(zimg)
    zf = np.where(hit, zimg, 1e9)
    edge = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = zf[: h - dy, : w - dx]
        b = zf[dy:, dx:]
        jump = np.abs(a - b) > (1.2 / px * 3 + 0.6)
        na = nimg[: h - dy, : w - dx]
        nb = nimg[dy:, dx:]
        crease = (np.einsum("ijk,ijk->ij", na, nb) < 0.55) & hit[: h - dy, : w - dx] & hit[dy:, dx:]
        e2 = jump | crease
        edge[: h - dy, : w - dx] |= e2
        edge[dy:, dx:] |= e2
    img[edge] *= 0.25

    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    if supersample > 1:
        out = out.resize(size, Image.LANCZOS)
    if extents:
        k = px / supersample

        def to_px(p):
            p = np.asarray(p, float)
            return np.array([(p @ right - cu) * k + size[0] / 2, size[1] / 2 - (p @ true_up - cv) * k])

        _draw_dimensions(out, extents, pts, right, true_up, to_px, font_px, units)
    return out


_DIM_GAP, _DIM_STEP = 16.0, 14.0  # pixels from the picture to the first line, and between lines (plus the text)
_DIM_INK = (70, 70, 70)
_ALONG = 0.45  # an axis that projects shorter than this (of its length) is taken to point along the view


def _extents(dimensions, meshes) -> list[Extent]:
    """What ``render`` was asked to dimension, as a list of :class:`Extent`."""
    if dimensions is None or dimensions is False:
        return []
    if dimensions is True:
        return [extent_of(meshes)]
    if isinstance(dimensions, Extent):
        return [dimensions]
    items = list(dimensions)
    if items and all(isinstance(m, Mesh) for m in items):
        return [extent_of(items)]
    return [e if isinstance(e, Extent) else extent_of(list(e)) for e in items]


def _font(px: int):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:  # Pillow before 10.1 only has its small bitmap font
        return ImageFont.load_default()


def _size_text(value: float) -> str:
    return f"{value:.0f}" if value >= 100 else f"{value:.1f}".rstrip("0").rstrip(".")


def dimension_lines(extents: list[Extent], points, right, true_up) -> tuple[list[dict], list[str]]:
    """Where the dimension lines of ``extents`` go, in the picture's plane.

    Returns the lines and the notes.  A line is a dict: ``a`` and ``b`` (the
    3D ends of the box's edge it measures), ``normal`` (the 2D direction, x
    right and y up, in which the line is moved out of the picture), ``out``
    (how far, in model units, to clear everything drawn), ``level`` (lines on
    the same side stack) and ``text``.  A note is for an axis that points
    along the view: its text, and what to write after the units.
    """
    points = np.asarray(points, float)
    plane = np.stack([np.asarray(right, float), np.asarray(true_up, float)])  # (2, 3)
    flat = points @ plane.T
    lines, notes, used = [], [], {}  # a note is (text, what to write after the units)
    for e in extents:
        lo, hi = np.asarray(e.lo, float), np.asarray(e.hi, float)
        name = f"{e.label} " if e.label else ""
        for axis in e.axes:
            i = "xyz".index(axis)
            length = hi[i] - lo[i]
            text = f"{name}{axis} {_size_text(length)}"
            along = plane[:, i]  # the axis as drawn, per unit of length
            if np.linalg.norm(along) < _ALONG or length <= 0:
                notes.append((text, "(along the view)"))
                continue
            t = along / np.linalg.norm(along)
            normal = np.array([t[1], -t[0]])
            # level lines go below the picture, upright ones to its right
            if (abs(t[0]) >= abs(t[1]) and normal[1] > 0) or (abs(t[0]) < abs(t[1]) and normal[0] < 0):
                normal = -normal
            # of the box's four edges along this axis, the one furthest that way
            j, k = [n for n in range(3) if n != i]
            best = None
            for vj in (lo[j], hi[j]):
                for vk in (lo[k], hi[k]):
                    a, b = lo.copy(), hi.copy()
                    a[j] = b[j] = vj
                    a[k] = b[k] = vk
                    reach = ((a + b) / 2) @ plane.T @ normal
                    if best is None or reach > best[0]:
                        best = (reach, a, b)
            reach, a, b = best
            side = (round(float(normal[0]), 2), round(float(normal[1]), 2))
            level = used.get(side, 0)
            used[side] = level + 1
            lines.append({"a": a, "b": b, "normal": normal, "out": max(float((flat @ normal).max() - reach), 0.0), "level": level, "text": text})
    return lines, notes


def _draw_dimensions(img: Image.Image, extents, points, right, true_up, to_px, font_px: int, units: str) -> None:
    draw = ImageDraw.Draw(img)
    font = _font(font_px)
    width = max(1, round(font_px / 12))
    head = 0.75 * font_px
    k = float(np.linalg.norm(to_px(right) - to_px((0, 0, 0))))  # pixels per unit of length
    lines, notes = dimension_lines(extents, points, right, true_up)
    taken: list[tuple[float, float, float, float]] = []
    for ln in lines:
        n = np.array([ln["normal"][0], -ln["normal"][1]])  # the picture's y runs down
        shift = n * (ln["out"] * k + _DIM_GAP + ln["level"] * (font_px + _DIM_STEP))
        a, b = to_px(ln["a"]), to_px(ln["b"])
        p, q = a + shift, b + shift
        for start, end in ((a, p), (b, q)):  # extension lines, from just off the edge to just past the line
            draw.line([tuple(start + n * 3), tuple(end + n * 5)], fill=_DIM_INK, width=width)
        draw.line([tuple(p), tuple(q)], fill=_DIM_INK, width=width)
        long = float(np.linalg.norm(q - p))
        t = (q - p) / max(long, 1e-9)
        across = np.array([-t[1], t[0]])
        text = f"{ln['text']} {units}"
        tw = draw.textlength(text, font=font)
        inside = long >= tw + 3 * head  # room for the arrows and the text between the extension lines
        for tip, back in ((p, t), (q, -t)):
            if not inside:  # arrows from outside, pointing in
                back = -back
                draw.line([tuple(tip), tuple(tip + back * 2 * head)], fill=_DIM_INK, width=width)
            draw.polygon([tuple(tip), tuple(tip + back * head + across * head * 0.3), tuple(tip + back * head - across * head * 0.3)], fill=_DIM_INK)
        centre = (p + q) / 2 if inside else q + t * (2 * head + 6 + tw / 2) + np.array([0.0, 0.0])
        _label(draw, centre, text, font, img.size, taken)
    for row, (text, after) in enumerate(notes):
        draw.text((8, img.size[1] - (len(notes) - row) * (font_px + 4) - 4), f"{text} {units} {after}", fill=_DIM_INK, font=font)


def _label(draw, centre, text: str, font, size, taken: list) -> None:
    """Text on a white patch, centred on its dimension line, kept inside the
    picture and off the labels already there (``taken``, which it adds to)."""
    x0, y0, x1, y1 = draw.textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0
    x = min(max(centre[0] - tw / 2, 3), size[0] - tw - 3)
    y = min(max(centre[1] - th / 2, 3), size[1] - th - 3)
    for _ in range(6):  # move down past a label that is in the way
        hit = [b for b in taken if x < b[2] + 4 and b[0] < x + tw + 4 and y < b[3] + 2 and b[1] < y + th + 2]
        if not hit or max(b[3] for b in hit) + 4 + th > size[1] - 3:
            break
        y = max(b[3] for b in hit) + 4
    taken.append((x, y, x + tw, y + th))
    draw.rectangle([x - 3, y - 2, x + tw + 3, y + th + 2], fill=(255, 255, 255))
    draw.text((x - x0, y - y0), text, fill=_DIM_INK, font=font)


def contact_sheet(images: list[Image.Image], labels: list[str], columns: int = 2) -> Image.Image:
    """Tile pictures in a grid with a caption under each."""
    w, h = images[0].size
    rows = (len(images) + columns - 1) // columns
    pad = 34
    sheet = Image.new("RGB", (columns * w, rows * (h + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (im, label) in enumerate(zip(images, labels)):
        x, y = (k % columns) * w, (k // columns) * (h + pad)
        sheet.paste(im, (x, y))
        draw.text((x + 14, y + h + 8), label, fill=(20, 20, 20))
    return sheet


def save(img: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
