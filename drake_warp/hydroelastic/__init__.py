"""Drake's volumetric hydroelastic contact model for Newton primitives.

A compliant hydroelastic geometry is a tetrahedral mesh of the shape with a
piecewise-linear pressure field p(x) [Pa] that is zero on the surface and
grows to the hydroelastic modulus E on the medial axis. Where two compliant
geometries M and N overlap, the contact surface is the set where
p_M = p_N; against a rigid shape it is the part of the rigid surface
inside the compliant domain. Each convex polygon belongs to one
intersecting element pair and becomes one contact of the
solver's contact constraint (`constraints/contact/`).

Following Drake (`geometry/proximity/field_intersection.cc` and
`multibody/plant/discrete_update_manager.cc`), with the symbols of the
contact package and the base glossary:

    M, N         the two geometries; frame M is the compliant shape's frame
                 (Newton's shape frame) and all intersection math is done
                 there. Body A carries M and body B carries N.
    p_M, p_N     their pressure fields [Pa]; ∇p is constant on each
                 tetrahedron and p(Mo) denotes a tetrahedron's linear
                 function evaluated at the frame origin.
    n̂_BA_W       the face normal, out of N and into M, along
                 (∇p_M − ∇p_N); n̂_AB_W = −n̂_BA_W is the contact normal n̂.
    A_e, C       a face's area [m²] and centroid; C is the contact point.
    p₀           the pressure at C [Pa].
    g_M, g_N     the pressure gradients along n̂_BA_W, positive into each
                 body [Pa/m]: g_M = ∇p_M·n̂_BA_W and g_N = −∇p_N·n̂_BA_W; a
                 rigid half-space has g_N = ∞.
    g            the effective gradient 1/(1/g_M + 1/g_N) [Pa/m].

Each face is one contact with k_s = A_e g, f_e0 = A_e p₀ and
φ = −p₀/g, so that f_e0 = −k_s φ as in the contact law. Dissipation follows
Drake's modulus-weighted mixing (`pipeline.py`); friction uses the shapes'
`shape_material_mu` through the contact constraint.

Primitives follow Drake's generators (`meshes.py`): boxes use the
medial-axis mesh with four triangles per face, spheres a refined octahedron
sized by a resolution hint, and capsules a medial-axis mesh with a
resolution hint on the rim. A margin δ inflates the primitive while keeping
the zero pressure level set on the original surface. Shapes opt in through
the `drake:hydroelastic_*` attributes (`attributes.py`); `PLANE` shapes are
rigid or compliant half-spaces.

The public API is `HydroelasticPipeline`, `HydroelasticConfig`, and
`register_hydroelastic_attributes`.
"""

from drake_warp.hydroelastic.attributes import register_hydroelastic_attributes
from drake_warp.hydroelastic.geometry import HydroelasticMesh
from drake_warp.hydroelastic.pipeline import (
    HydroelasticConfig,
    HydroelasticPipeline,
)

__all__ = [
    "HydroelasticConfig",
    "HydroelasticMesh",
    "HydroelasticPipeline",
    "register_hydroelastic_attributes",
]
