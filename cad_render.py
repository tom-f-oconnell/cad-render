"""Tiny software renderer (numpy only) for headless pictures of build123d parts.

No OpenGL, no display: triangles are sampled densely, resolved through a
z-buffer and flat shaded, then outlined where depth or surface direction
jumps.  Good enough to check a design by eye and to illustrate a README.

:func:`tessellate` (or :func:`mesh_of`) turns a build123d shape into a
:class:`Mesh`; :func:`render` draws a list of meshes.  Meshes are expected to
be closed solids with outward winding, as :func:`tessellate` makes them.

``render(..., dimensions=True)`` adds dimension lines for the overall size
along x, y and z; an :class:`Extent` dimensions something else instead.

A :class:`Shot` frames several poses of a scene alike, and draws each with a
title and with callouts: texts in the margins, each with a line to a point of
the model.  :func:`contact_sheet` tiles such pictures, and :func:`animation`
(GIF) and :func:`movie` (MP4) show them one after the other; :meth:`Mesh.moved`
and :func:`tween` make the poses in between.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Mesh:
    vertices: np.ndarray  # (n, 3)
    triangles: np.ndarray  # (m, 3) int
    color: tuple[float, float, float] = (0.7, 0.7, 0.72)

    def moved(self, location) -> "Mesh":
        """This mesh at a build123d ``Location``, or moved by a 4x4 matrix.

        An animation then meshes each part once and only moves it."""
        if hasattr(location, "wrapped"):
            t = location.wrapped.Transformation()
            location = [[t.Value(r, c) for c in range(1, 5)] for r in range(1, 4)]
        m = np.asarray(location, float)
        return Mesh(self.vertices @ m[:3, :3].T + m[:3, 3], self.triangles, self.color)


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
        # A sliver (a long flat strip meshes into them) is sampled as a fan from the corner opposite its shortest
        # side, with few samples across: on the full grid nearly all would land on pixels already sampled.
        sides = np.stack([np.linalg.norm(e[:, (c + 1) % 3] - e[:, (c + 2) % 3], axis=1) for c in range(3)], axis=1)
        apex = sides.argmin(axis=1)
        across = np.ceil(sides.min(axis=1) * 1.6).astype(int) + 1
        thin = 2 * across < steps
        across = np.where(thin, 2 ** np.ceil(np.log2(across)).astype(int), 0)  # rounded up, for fewer groups
        steps = np.where(thin & (steps > 16), np.ceil(steps / 8).astype(int) * 8, steps)
        for k, ka, corner in np.unique(np.stack([steps, across, np.where(thin, apex, 0)], axis=1), axis=0):
            sel = np.nonzero((steps == k) & (across == ka) & (~thin | (apex == corner)))[0]
            if ka:
                i, j = np.meshgrid(np.arange(k + 1) / k, np.arange(ka + 1) / ka, indexing="ij")
                bary = np.zeros((i.size, 3))  # (K, 3)
                bary[:, corner] = 1 - i.ravel()
                bary[:, (corner + 1) % 3] = (i * (1 - j)).ravel()
                bary[:, (corner + 2) % 3] = (i * j).ravel()
            else:
                i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
                ok = (i + j) <= k
                b0 = (i[ok] / k).astype(float)
                b1 = (j[ok] / k).astype(float)
                bary = np.stack([b0, b1, 1.0 - b0 - b1], axis=1)  # (K, 3)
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


_INK = (55, 55, 60)  # callouts, unless they are given a colour
_TITLE_INK = (20, 20, 20)


class Shot:
    """How a scene is framed, so that every pose of it is drawn at the same
    place and scale, with room above the drawing for a title and beside it for
    callouts.

        poses = [[mesh_of(part, colour) for part in scene(lift)] for lift in (0, 30)]
        shot = Shot(poses, view_dir=(-0.5, 1, -0.45))
        frames = [shot.draw(pose, "The lift", f"Step {i + 1}", [("the bar", (0, 0, 80))]) for i, pose in enumerate(poses)]

    Args:
        poses: the meshes of every pose that will be drawn.  The frame is the
            box around all of them, so nothing moves out of the picture.
        size: of a finished picture, in pixels.
        top: pixels kept free above the drawing.
        side: pixels kept free on each side of it.
    """

    def __init__(self, poses: list[list[Mesh]], view_dir=(-1.0, 1.4, -0.8), size=(1300, 960), top: int = 120, side: int = 285, up=(0, 0, 1)):
        self.view_dir, self.up_dir, self.size, self.top = view_dir, up, size, top
        pts = np.vstack([m.vertices for pose in poses for m in pose])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        self.right, self.up, _ = _basis(view_dir, up)
        u, v = corners @ self.right, corners @ self.up
        self.cu, self.cv = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        self.w, self.h = size[0], size[1] - top
        if self.w <= 2 * side or self.h <= 24:
            raise ValueError(f"a picture of {size[0]} x {size[1]} leaves no room for the drawing")
        self.scale = min((self.w - 2 * side) / max(u.max() - u.min(), 1e-9), (self.h - 24) / max(v.max() - v.min(), 1e-9))
        # a mesh without triangles: it is not drawn, but keeps render's frame where this one is
        self.anchor = Mesh(corners, np.zeros((0, 3), dtype=np.int64))

    def px(self, point) -> tuple[float, float]:
        """Where a point of the model is in a finished picture."""
        p = np.asarray(point, float)
        return (float((p @ self.right - self.cu) * self.scale + self.w / 2), float(self.h / 2 - (p @ self.up - self.cv) * self.scale + self.top))

    def render(self, meshes: list[Mesh], **kw) -> Image.Image:
        """Only the drawing, without the room above it: ``size[0]`` wide and ``size[1] - top`` high."""
        return render(list(meshes) + [self.anchor], view_dir=self.view_dir, up=self.up_dir, size=(self.w, self.h), scale=self.scale, **kw)

    def draw(self, meshes: list[Mesh], title: str = "", text: str = "", callouts=()) -> Image.Image:
        """A picture of one pose.

        Args:
            title: one line, top left.
            text: under it, in smaller type; may have several lines.
            callouts: ``(text, point)`` or ``(text, point, colour)`` each,
                with the point in the model's coordinates and the colour as
                red, green and blue up to 255.
        """
        img = Image.new("RGB", self.size, "white")
        img.paste(self.render(meshes), (0, self.top))
        d = ImageDraw.Draw(img)
        if title:
            d.text((18, 12), title, fill=_TITLE_INK, font=_font(27))
        if text:
            d.multiline_text((18, 52), text, fill=_TITLE_INK, font=_font(21), spacing=5)
        draw_callouts(img, [(c[0], self.px(c[1]), c[2] if len(c) > 2 else _INK) for c in callouts], top=self.top)
        return img


def draw_callouts(img: Image.Image, marks, top: int = 0, font_px: int = 19) -> None:
    """Write each text in the margin nearest its point, with a line to the point.

    Args:
        marks: ``(text, (x, y), colour)`` each, the point in pixels of ``img``.
        top: pixels at the top of the picture to keep clear.

    Texts on one side are kept in the order of their points and off each
    other; if there are more than fit, the lowest ones are moved up.
    """
    d = ImageDraw.Draw(img)
    size, font = img.size, _font(font_px)
    for left in (True, False):
        mine = sorted((m for m in marks if (m[1][0] < size[0] / 2) == left), key=lambda m: m[1][1])
        placed, y_min = [], top + 6.0
        for text, at, ink in mine:
            x0, y0, x1, y1 = d.multiline_textbbox((0, 0), text, font=font, spacing=3)
            tw, th = x1 - x0, y1 - y0
            y = max(at[1] - th / 2, y_min)
            placed.append([text, at, ink, tw, th, y])
            y_min = y + th + 14
        over = y_min - 14 - (size[1] - 8)  # past the bottom: move the last ones up
        for row in reversed(placed):
            if over <= 0:
                break
            row[5] -= over
        for i in range(len(placed) - 1, 0, -1):
            placed[i - 1][5] = min(placed[i - 1][5], placed[i][5] - placed[i - 1][4] - 14)
        for text, at, ink, tw, th, y in placed:
            x = 14 if left else size[0] - 14 - tw
            d.multiline_text((x, y), text, fill=ink, font=font, spacing=3, align="left" if left else "right")
            d.line([(x + tw + 7 if left else x - 7, y + th / 2 + 3), at], fill=ink, width=2)
            d.ellipse([at[0] - 4, at[1] - 4, at[0] + 4, at[1] + 4], fill=ink)


def contact_sheet(images: list[Image.Image], labels: list[str] | None = None, columns: int = 2, frame: bool = False) -> Image.Image:
    """Tile pictures in a grid, with a caption under each if ``labels`` are
    given, and a thin line around each if ``frame``."""
    w, h = images[0].size
    rows = (len(images) + columns - 1) // columns
    pad = 34 if labels else 0
    sheet = Image.new("RGB", (columns * w, rows * (h + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for k, im in enumerate(images):
        x, y = (k % columns) * w, (k // columns) * (h + pad)
        sheet.paste(im, (x, y))
        if labels:
            draw.text((x + 14, y + h + 8), labels[k], fill=(20, 20, 20))
        if frame:
            draw.rectangle([x, y, x + w - 1, y + h - 1], outline=(200, 200, 205))
    return sheet


def ease(t: float) -> float:
    """0..1 to 0..1, slow at both ends: how a mechanism starts and stops."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def tween(a, b, t: float):
    """Between two states of a scene, ``t`` from 0 to 1.

    The states are numbers, or tuples, lists, dicts or dataclasses of them.
    What isn't a number (a name, None, a flag, an int that counts something)
    stays as in ``a`` until ``t`` is 1."""
    if t >= 1.0:
        return b
    if isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
        return a + (b - a) * t
    if is_dataclass(a) and type(a) is type(b):
        return replace(a, **{f.name: tween(getattr(a, f.name), getattr(b, f.name), t) for f in fields(a) if f.init})
    if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
        return {k: tween(a[k], b[k], t) for k in a}
    if isinstance(a, (tuple, list)) and type(a) is type(b) and len(a) == len(b):
        return type(a)(tween(x, y, t) for x, y in zip(a, b))
    return a


def movie(images, path: str | Path, fps: float = 20.0, seconds: list[float] | None = None) -> Path:
    """Write pictures as an MP4, with ffmpeg: smaller and smoother than a GIF for motion.

    Args:
        images: a list, or a generator so that they need not all be kept.
        seconds: how long to show each; one frame each if not given.
    """
    import subprocess

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = None
    for i, im in enumerate(images):
        im = im.convert("RGB")
        if proc is None:
            w, h = im.width // 2 * 2, im.height // 2 * 2  # what H.264 takes
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-"]
            cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(path)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        raw = im.crop((0, 0, w, h)).tobytes()
        for _ in range(max(1, round(seconds[i] * fps)) if seconds else 1):
            proc.stdin.write(raw)
    if proc is None:
        raise ValueError("no pictures")
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg could not write the movie")
    return path


def animation(images: list[Image.Image], path: str | Path, seconds: float | list[float] = 3.5, last: float = 2.0, scale: float = 1.0) -> Path:
    """Write pictures as a GIF that shows each for ``seconds``, the final one
    ``last`` times as long, and then starts again.

    Args:
        seconds: for all, or a list with one for each picture (``last`` is then not used).
        scale: of the GIF against the pictures; under 1 for a smaller file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for im in images:
        if scale != 1.0:
            im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        frames.append(im.quantize(128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    if isinstance(seconds, (int, float)):
        seconds = [seconds] * (len(frames) - 1) + [seconds * last]
    ms = [int(round(s * 1000)) for s in seconds]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=ms, loop=0)
    return path


def save(img: Image.Image, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
