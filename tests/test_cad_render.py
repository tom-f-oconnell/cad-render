import numpy as np
import pytest
from build123d import Box, Plane, Pos
from PIL import Image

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


def ink(img, box):
    """How many pixels in ``box`` (x0, y0, x1, y1) are neither white nor the part's colour."""
    px = np.asarray(img.crop(box)).astype(int)
    return int(((np.abs(px - 255).sum(axis=2) > 60) & (px.max(axis=2) - px.min(axis=2) < 30)).sum())


def test_dimension_lines_measure_the_box_they_are_given():
    body = cr.mesh_of(Box(120, 60, 200))
    arm = cr.mesh_of(Pos(110, 0, 20) * Box(100, 12, 12))
    right, up, _ = cr._basis((0, 1, 0))
    extents = [cr.extent_of([body]), cr.extent_of([arm], "x", "arm")]
    lines, notes = cr.dimension_lines(extents, np.vstack([body.vertices, arm.vertices]), right, up)
    assert [ln["text"] for ln in lines] == ["x 120", "z 200", "arm x 100"]
    assert notes == [("y 60", "(along the view)")]  # seen from the front, y has no length to draw
    for ln, axis, length in zip(lines, "xzx", (120, 200, 100)):
        assert abs(ln["b"] - ln["a"])["xyz".index(axis)] == pytest.approx(length)
    x, z, arm_x = lines
    # level sizes go below the picture and upright ones beside it, clear of everything drawn
    assert x["normal"] == pytest.approx([0, -1]) and z["normal"][1] == pytest.approx(0) and abs(z["normal"][0]) == pytest.approx(1)
    assert x["out"] == pytest.approx(0) and z["out"] == pytest.approx(100)  # past the arm, which sticks out 100
    assert (x["level"], arm_x["level"], z["level"]) == (0, 1, 0)  # the second line on a side goes further out


def test_dimensions_true_is_the_extent_of_everything():
    meshes = [cr.mesh_of(Box(10, 20, 30)), cr.mesh_of(Pos(40, 0, 0) * Box(10, 10, 10))]
    right, up, _ = cr._basis((-1, 1.4, -0.8))
    lines, notes = cr.dimension_lines(cr._extents(True, meshes), np.vstack([m.vertices for m in meshes]), right, up)
    assert sorted(ln["text"] for ln in lines) == ["x 50", "y 20", "z 30"] and notes == []
    assert cr._extents(None, meshes) == [] and cr._extents(meshes[:1], meshes)[0].hi == pytest.approx((5, 10, 15))
    assert cr._size_text(12.5) == "12.5" and cr._size_text(12.0) == "12" and cr._size_text(368.4) == "368"


def test_render_draws_dimension_lines_outside_the_part():
    box = [cr.mesh_of(Box(100, 40, 60), (0.9, 0.5, 0.2))]
    plain = cr.render(box, view_dir=(0, 1, 0), size=(400, 300))
    with_dims = cr.render(box, view_dir=(0, 1, 0), size=(400, 300), dimensions=True)
    assert with_dims.size == (400, 300)
    part = lambda img: (np.asarray(img).astype(int).max(axis=2) - np.asarray(img).astype(int).min(axis=2) > 60)  # noqa: E731
    rows, cols = np.nonzero(part(with_dims))
    # the part is drawn smaller, to make room
    assert cols.max() - cols.min() < np.nonzero(part(plain))[1].max() - np.nonzero(part(plain))[1].min()
    # grey ink below it (x) and beside it (z), and none in a picture without dimensions
    below, beside = (0, rows.max() + 4, 400, 300), (0, 0, cols.min() - 4, 300)
    other = (cols.max() + 4, 0, 400, 300)
    assert ink(with_dims, below) > 150 and max(ink(with_dims, beside), ink(with_dims, other)) > 100
    assert ink(plain, (0, 0, 400, 300)) < 5 * 400  # only the part's outline
    with pytest.raises(ValueError, match="too small"):
        cr.render(box, size=(60, 40), dimensions=True)


def block(z=0.0):
    return [cr.mesh_of(Pos(50, 20, 30 + z) * Box(100, 40, 60), (0.9, 0.5, 0.2))]


def test_shot_frames_every_pose_alike():
    low, high = block(), block(40.0)
    shot = cr.Shot([low, high], view_dir=(0, 1, 0), size=(500, 400), top=60, side=110)
    # the frame is the box around both poses: 100 wide and 100 high, seen from the front
    assert shot.scale == pytest.approx(min((500 - 220) / 100, (340 - 24) / 100))
    assert shot.px((50, 20, 50)) == pytest.approx((250, 60 + 170))
    a, b = np.asarray(shot.render(low)), np.asarray(shot.render(high))
    assert a.shape == b.shape == (340, 500, 3)

    def rows(px):
        hit = np.nonzero((px != WHITE).any(axis=2).any(axis=1))[0]
        return hit.min(), hit.max()

    # the same block, drawn 40 units higher: at the same scale, and not centred anew (its outline adds a few pixels)
    assert rows(a)[1] - rows(a)[0] == pytest.approx(60 * shot.scale, abs=8)
    assert rows(a)[0] - rows(b)[0] == pytest.approx(40 * shot.scale, abs=2) and rows(a)[1] - rows(b)[1] == pytest.approx(40 * shot.scale, abs=2)
    assert rows(a)[1] == pytest.approx(shot.px((0, 0, 0))[1] - 60, abs=5)
    with pytest.raises(ValueError, match="no room"):
        cr.Shot([low], size=(200, 400), side=110)


def test_shot_draws_title_text_and_callouts_in_the_margins():
    scene = block()
    shot = cr.Shot([scene], view_dir=(0, 1, 0), size=(500, 400), top=60, side=110)
    blue, orange = (30, 100, 195), (200, 95, 10)
    marks = [("one", (0, 0, 60), blue), ("two\nlines", (0, 0, 50), orange), ("three", (100, 40, 0))]
    img = np.asarray(shot.draw(scene, "Title", "What is done", marks))
    assert img.shape == (400, 500, 3)
    plain = np.asarray(shot.draw(scene))
    assert (plain[:60] == WHITE).all() and not (img[:60] == WHITE).all()  # title and text are above the drawing
    for colour in (blue, orange, (55, 55, 60)):  # each text and its line, in its colour
        assert (img == np.array(colour)).all(axis=2).sum() > 50
    # blue and orange are left of the part, where their points are; the third is right of it
    left, right = img[:, :110], img[:, 390:]
    assert (left == np.array(blue)).all(axis=2).any() and (left == np.array(orange)).all(axis=2).any()
    assert (right == np.array((55, 55, 60))).all(axis=2).any() and not (right == np.array(blue)).all(axis=2).any()
    # the two on the left do not overlap: blue's rows end before orange's begin, in the margin's first columns
    rows = lambda c: np.nonzero((img[:, :60] == np.array(c)).all(axis=2).any(axis=1))[0]  # noqa: E731
    assert rows(blue).max() < rows(orange).min()


def test_callouts_that_do_not_fit_move_up():
    img = Image.new("RGB", (400, 120), "white")
    marks = [(f"text {i}", (10.0, 110.0), (200, 0, 0)) for i in range(4)]
    cr.draw_callouts(img, marks)
    px = np.asarray(img)
    rows = np.nonzero((px[:, :80] == np.array((200, 0, 0))).all(axis=2).any(axis=1))[0]
    assert rows.max() <= 119 and rows.min() < 60  # all four are in the picture, stacked upwards from its bottom


def test_contact_sheet_with_and_without_captions():
    a, b, c = (Image.new("RGB", (40, 30), colour) for colour in ("red", "green", "blue"))
    assert cr.contact_sheet([a, b, c], ["a", "b", "c"]).size == (80, 2 * (30 + 34))
    plain = cr.contact_sheet([a, b, c])
    assert plain.size == (80, 60)
    assert plain.getpixel((20, 15)) == (255, 0, 0) and plain.getpixel((60, 15)) == (0, 128, 0) and plain.getpixel((20, 45)) == (0, 0, 255)
    assert plain.getpixel((60, 45)) == WHITE  # the empty place
    framed = cr.contact_sheet([a, b, c], frame=True, columns=3)
    assert framed.size == (120, 30) and framed.getpixel((0, 0)) == (200, 200, 205) and framed.getpixel((20, 15)) == (255, 0, 0)


def test_animation_shows_each_picture_in_turn(tmp_path):
    frames = [Image.new("RGB", (40, 30), colour) for colour in ("red", "green", "blue")]
    path = cr.animation(frames, tmp_path / "sub" / "steps.gif", seconds=1.5, last=2.0, scale=0.5)
    assert path == tmp_path / "sub" / "steps.gif"
    gif = Image.open(path)
    assert gif.n_frames == 3 and gif.size == (20, 15) and gif.info["loop"] == 0
    seen = []
    for k in range(3):
        gif.seek(k)
        seen.append((gif.info["duration"], gif.convert("RGB").getpixel((10, 7))))
    assert seen == [(1500, (255, 0, 0)), (1500, (0, 128, 0)), (3000, (0, 0, 255))]


def test_a_long_sliver_costs_its_area_and_leaves_no_gaps():
    """A 1 mm x 1000 mm strip: solid along its whole length, from few samples."""
    along, across = cr._steps(np.array([1000.0]))[0], cr._steps(np.array([1.0]))[0]
    assert len(cr._rows(along, across)) < 10 * along  # along * along / 2 before
    strip = cr.mesh_of(Box(1000, 8, 8))
    img = np.asarray(cr.render([strip], view_dir=(0, 1, 0), size=(1100, 60), supersample=1).convert("L"))
    row = img[30]
    drawn = np.nonzero(row < 250)[0]
    assert len(drawn) > 900 and np.array_equal(drawn, np.arange(drawn[0], drawn[-1] + 1))


def test_rows_cover_the_triangle():
    b = cr._rows(40, 12)
    assert np.allclose(b.sum(axis=1), 1) and b.min() >= 0
    for corner in np.eye(3):
        assert np.isclose(np.abs(b - corner).sum(axis=1).min(), 0)


def test_read_stl_and_moved(tmp_path):
    box = cr.mesh_of(Box(10, 20, 30))
    rec = np.zeros(len(box.triangles), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["v"] = box.vertices[box.triangles] / 1000
    path = tmp_path / "box.stl"
    path.write_bytes(bytes(80) + np.uint32(len(rec)).tobytes() + rec.tobytes())
    mesh = cr.read_stl(path, color=(1, 0, 0), scale=1000)
    assert mesh.color == (1, 0, 0)
    assert np.allclose(np.ptp(mesh.vertices, axis=0), (10, 20, 30), atol=1e-3)
    quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moved = mesh.moved((100, 0, 0), quarter)
    assert np.allclose(np.ptp(moved.vertices, axis=0), (20, 10, 30), atol=1e-3)
    assert np.allclose(moved.vertices.mean(axis=0)[0], 100, atol=1e-3)
    with pytest.raises(ValueError):
        path.write_bytes(b"solid box\nendsolid\n" * 10)
        cr.read_stl(path)


def test_shot_draws_dimensions_of_the_pose():
    small, large = [cr.mesh_of(Box(10, 10, 10))], [cr.mesh_of(Box(40, 40, 40))]
    shot = cr.Shot([small, large], size=(700, 500), side=120, top=60)
    plain, lines = shot.draw(small), shot.draw(small, dimensions=True)
    assert plain.size == lines.size == (700, 500)
    assert np.any(np.asarray(plain) != np.asarray(lines))


def test_a_surface_seen_almost_edge_on_is_not_all_outline():
    slab = [cr.mesh_of(Box(300, 300, 10), color=(1, 1, 1))]
    img = np.asarray(cr.render(slab, view_dir=(-0.12, 1, -0.05), size=(600, 200)).convert("L")).astype(float)
    top = img[90:98, 250:350]  # the top face, a band some 25 pixels high
    assert top.mean() > 90


def test_shot_keeps_room_below():
    cube = [cr.mesh_of(Box(40, 40, 40))]
    shot = cr.Shot([cube], view_dir=(0, 1, 0), size=(700, 500), side=100, top=0, bottom=100)
    assert shot.px((0, 0, -20))[1] <= 400
    drawn = np.nonzero(np.asarray(shot.draw(cube).convert("L")).min(axis=1) < 250)[0]
    assert drawn.max() <= 401
    assert abs(drawn.max() - shot.px((0, 0, -20))[1]) < 3


def test_see_through_mesh_tints_what_is_behind_it():
    red = cr.mesh_of(Box(20, 20, 20), color=(1, 0, 0))
    pane = cr.mesh_of(Box(60, 2, 60), color=(0, 0, 1)).moved((0, -40, 0))
    kw = dict(view_dir=(0, 1, 0), size=(300, 300), dimensions=None)

    def middle(alpha):
        pane.alpha = alpha
        return np.asarray(cr.render([red, pane], **kw))[150, 150].astype(int)

    solid, clear = middle(1.0), middle(0.25)
    assert solid[0] < 10 < solid[2]
    assert clear[0] > 3 * clear[2] > 30  # mostly red, tinted blue
    behind = cr.render([red, pane.moved((0, 80, 0))], **kw)  # a pane behind the box doesn't tint it
    assert np.asarray(behind)[150, 150][2] < 5
    assert pane.moved((1, 0, 0)).alpha == 0.25
