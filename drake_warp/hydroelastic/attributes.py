"""The `drake:hydroelastic_*` per-shape attributes."""

from __future__ import annotations

import warp as wp
from newton import Model, ModelBuilder

HYDROELASTIC_ATTRIBUTES = (
    # name, dtype, default
    ("hydroelastic_modulus", wp.float32, -1.0),
    ("hydroelastic_resolution_hint", wp.float32, -1.0),
    ("hydroelastic_margin", wp.float32, 0.0),
    ("hydroelastic_tessellation_strategy", wp.int32, 0),
)


def register_hydroelastic_attributes(builder: ModelBuilder) -> None:
    """Register the `drake:hydroelastic_*` shape attributes on a builder.

    Call before adding shapes. The attributes are:

    - `drake:hydroelastic_modulus` [Pa]: the hydroelastic modulus E. A
      positive value makes a BOX, SPHERE, or CAPSULE shape compliant; the
      default -1 leaves the shape out of hydroelastic contact. PLANE shapes
      are rigid half-spaces and must keep the default.
    - `drake:hydroelastic_resolution_hint` [m]: the target edge length of a
      sphere's or capsule's mesh; -1 (default) uses the radius. Boxes use
      Drake's medial-axis mesh and ignore it.
    - `drake:hydroelastic_margin` [m]: the margin δ, default 0.
    - `drake:hydroelastic_tessellation_strategy`: 0 (default) for a single
      interior vertex, 1 for dense interior vertices; spheres only.

    Registering twice is harmless.

    Args:
        builder: The Newton model builder.
    """
    for name, dtype, default in HYDROELASTIC_ATTRIBUTES:
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name=name,
                namespace="drake",
                dtype=dtype,
                frequency=Model.AttributeFrequency.SHAPE,
                default=default,
                usd_attribute_name=f"drake:{name}",
            )
        )


__all__ = ["HYDROELASTIC_ATTRIBUTES", "register_hydroelastic_attributes"]
