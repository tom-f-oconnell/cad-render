import numpy as np
import pytest
from build123d import Box, Plane, Pos

import cad_render as cr

WHITE = (255, 255, 255)


def signed_volume(mesh):
    tri = mesh.vertices[mesh.triangles]
    return np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6


def test_tessellate_box_is_closed_and_outward():
    v, t = cr.tessellate(Box(10, 20, 30))
    assert len(t) == 12
    # outward winding gives the solid's volume, inward its negative
    assert signed_volume(cr.Mesh(v, t)) == pytest.approx(6000.0)


def test_mirrored_part_keeps_outward_winding():
    part = (Pos(20, 0, 0) * Box(10, 20, 30)).mirror(Plane.YZ)
    assert signed_volume(cr.mesh_of(part)) == pytest.approx(6000.0)


@pytest.mark.parametrize("view_dir", [(-1, 1.4, -0.8), (1, -1, 0.5), (0, 0, -1)])
def test_render_draws_a_box_from_any_side(view_dir):
    img = cr.render([cr.mesh_of(Box(10, 10, 10), (0.9, 0.5, 0.2))], view_dir=view_dir, size=(120, 100))
    px = np.asarray(img)
    assert img.size == (120, 100)
    assert tuple(px[50, 60]) != WHITE  # the box covers the middle
    assert tuple(px[1, 1]) == WHITE  # and leaves the margin blank
    assert (px.sum(axis=2) < 200).any()  # outlined


def test_pocket_seen_from_its_open_side():
    # seen from above, the pocket's rim is outlined; a renderer that kept the
    # faces pointing away instead would show the plain bottom face
    part = Box(20, 20, 10) - Pos(0, 0, 3) * Box(8, 8, 5)
    px = np.asarray(cr.render([cr.mesh_of(part)], view_dir=(0, 0, -1), size=(100, 100))).sum(axis=2)
    assert (px[20:80, 20:80] < 200).sum() > 40


def test_clip_shows_the_inside_of_a_hollow_part():
    hollow = Box(20, 20, 20) - Box(16, 16, 16)
    outside = cr.render([cr.mesh_of(hollow)], view_dir=(0, 1, 0), size=(100, 100))
    cut = cr.render([cr.mesh_of(hollow)], view_dir=(0, 1, 0), size=(100, 100), clip=((0, 0, 0), (0, -1, 0)))
    # the far inner wall is seen face on and lit the same, but the cut adds
    # outlines where the walls are sliced
    a, b = np.asarray(outside).sum(axis=2), np.asarray(cut).sum(axis=2)
    assert (b < 200).sum() > (a < 200).sum()
