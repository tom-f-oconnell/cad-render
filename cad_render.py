"""Tiny software renderer (numpy only) for headless pictures of build123d parts.

No OpenGL, no display: triangles are sampled densely, resolved through a
z-buffer and flat shaded, then outlined where depth or surface direction
jumps.  Good enough to check a design by eye and to illustrate a README.

:func:`tessellate` (or :func:`mesh_of`) turns a build123d shape into a
:class:`Mesh`; :func:`render` draws a list of meshes.  Meshes are expected to
be closed solids with outward winding, as :func:`tessellate` makes them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Mesh:
    vertices: np.ndarray  # (n, 3)
    triangles: np.ndarray  # (m, 3) int
    color: tuple[float, float, float] = (0.7, 0.7, 0.72)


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
) -> Image.Image:
    """Orthographic picture looking along ``view_dir``.

    ``clip = (point, normal)`` hides everything on the normal's side of a
    plane, which gives a (hollow) section view.
    """
    right, true_up, d = _basis(view_dir, up)
    w, h = size[0] * supersample, size[1] * supersample

    pts = np.vstack([m.vertices for m in meshes])
    u_all, v_all = pts @ right, pts @ true_up
    u0, u1, v0, v1 = u_all.min(), u_all.max(), v_all.min(), v_all.max()
    fit = min(w * (1 - 2 * margin) / max(u1 - u0, 1e-9), h * (1 - 2 * margin) / max(v1 - v0, 1e-9))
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
    return out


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
