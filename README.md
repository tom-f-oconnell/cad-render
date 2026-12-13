# cad-render

Headless pictures of [build123d](https://github.com/gumyr/build123d) parts,
drawn with numpy alone: no OpenGL and no display, so it runs anywhere a CAD
build does. It is the preview renderer shared by
[pet-running-wheel](https://github.com/tom-f-oconnell/pet-running-wheel) and
[phone-pole-mount](https://github.com/tom-f-oconnell/phone-pole-mount).

## Use

Add it to a project's `requirements.txt`, pinned to a tag:

```
cad-render @ git+https://github.com/tom-f-oconnell/cad-render@v0.1.0
```

```python
import cad_render as cr
from build123d import Box

img = cr.render([cr.mesh_of(Box(10, 20, 30), color=(0.93, 0.55, 0.20))], view_dir=(-1, 1.4, -0.8))
cr.save(img, "out/box.png")
```

* `tessellate(shape, tolerance, angular)` meshes a shape, and `mesh_of` wraps
  that in a coloured `Mesh`.
* `render(meshes, view_dir, size, clip=...)` draws an orthographic picture:
  flat shaded, outlined where depth or surface direction jumps.
  `clip=(point, normal)` cuts away everything on the normal's side, for a
  section view.
* `contact_sheet` tiles pictures with captions, and `save` writes one,
  making folders as needed.

Meshes must be closed solids with outward winding, which is what
`tessellate` makes. Except in section views, triangles facing away from the
viewer are skipped.

Each picture takes seconds to a minute. The time grows with how much of the
picture the triangles cover, not with how many there are.

## Development

```sh
python3 -m venv venv
venv/bin/pip install -r requirements.txt -e .
venv/bin/python -m pytest
```

`requirements.txt` pins the same CAD stack as the two projects above. To
change the renderer, tag a new version, then update the tag in their
`requirements.txt`.
