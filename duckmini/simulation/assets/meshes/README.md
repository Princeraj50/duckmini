# Duckmini mesh assets

Place exported robot mesh files here. Supported formats: `.stl`, `.obj`, `.dae`.

Suggested layout:
```
meshes/
  chassis/        # torso, pelvis link meshes
  limbs/          # thigh, shin, foot, upper-arm, fore-arm, hand meshes
  head/           # head, visor, sensor meshes
  balls/          # red_ball, blue_ball, yellow_ball (optional, spheres can be primitives)
```

Naming convention (matches the MJCF `<mesh name="...">` targets):
- `torso.stl` / `torso.obj`
- `left_thigh.stl`, `left_shin.stl`, `left_foot.stl`
- `right_thigh.stl`, `right_shin.stl`, `right_foot.stl`
- `left_upper_arm.stl`, `left_forearm.stl`, `left_hand.stl`
- `right_upper_arm.stl`, `right_forearm.stl`, `right_hand.stl`
- `head.stl`, `visor.stl`

Important: mesh `<file>` paths in the MJCF are resolved **relative to the XML file's directory** (or absolute). If your XML lives in `assets/`, use `meshes/limbs/left_thigh.stl`.

Texture/albedo maps belong in `textures/`; PBR material parameters live in `<material>` tags inside the MJCF `<asset>` block.