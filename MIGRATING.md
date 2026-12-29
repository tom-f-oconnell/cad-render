# Migrating between versions

Only what can break code that worked before is listed. Pin a tag or a commit in
`requirements.txt`, and read the entries between your version and the new one.

## 0.3.0 to 0.4.0

* `Shot.anchor` is gone. If you passed it to `render` yourself to keep the frame
  of a shot, pass the middle of the frame instead:

  ```python
  # before
  cr.render(meshes + [shot.anchor], view_dir=shot.view_dir, size=(shot.w, shot.h), scale=shot.scale)
  # after
  cr.render(meshes, view_dir=shot.view_dir, size=(shot.w, shot.h), scale=shot.scale, centre=shot.centre)
  ```

  `Shot.render` and `Shot.draw` are called as before.
* Pictures are not identical to those of 0.3.0, pixel for pixel: triangles are
  sampled differently, and surfaces seen almost edge on are no longer filled
  with outline colour. Regenerate any pictures that a test compares exactly.
