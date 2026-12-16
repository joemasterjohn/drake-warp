"""The `drake:hydroelastic_*` per-shape attributes."""

from __future__ import annotations

import warp as wp
from newton import Model, ModelBuilder

HYDROELASTIC_ATTRIBUTES = (
    # name, dtype, default
    ("hydroelastic_modulus", wp.float32, -1.0),
    ("hydroelastic_resolution_hint", wp.float32, -1.0),
    ("hydroelastic_rigid", wp.bool, False),
    ("hydroelastic_slab_thickness", wp.float32, -1.0),
    ("hydroelastic_margin", wp.float32, 0.0),
    ("hydroelastic_tessellation_strategy", wp.int32, 0),
)


def register_hydroelastic_attributes(builder: ModelBuilder) -> None:
    """Register the `drake:hydroelastic_*` shape attributes on a builder.

    Call before adding shapes. The attributes are:

    - `drake:hydroelastic_modulus` [Pa]: a positive value specifies a
      compliant pressure field. The default is -1.
    - `drake:hydroelastic_rigid`: opt a finite rigid surface into
      surface-only contact. Planes are rigid by default.
    - `drake:hydroelastic_slab_thickness` [m]: positive depth at which
      a compliant plane reaches its modulus. Required for compliant planes.
    - `drake:hydroelastic_resolution_hint` [m]: target edge length for
      curved primitives. The default uses the radius or largest semiaxis.
    - `drake:hydroelastic_margin` [m]: the margin δ, default 0.
    - `drake:hydroelastic_tessellation_strategy`: 0 (default) for a single
      interior vertex, 1 for dense interior vertices; spheres and ellipsoids.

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
