"""Hydroelastic contact surfaces and discrete contact pairs for Newton.

Bodies A and B carry geometries M and N, respectively. M is compliant.
A finite compliant geometry carries a continuous, piecewise-linear pressure
field p [Pa] on tetrahedra. A compliant half-space has an analytic linear
field. Where two compliant tetrahedra overlap, their equilibrium surface
satisfies p_M(x) = p_N(x). Against a rigid geometry the contact face lies
on its boundary inside the compliant domain.

Per-face quantities follow Drake's
`AppendDiscreteContactPairsForHydroelasticContact`:

    C, A_e       area centroid and area [m²] of one polygonal face.
    p₀           pressure at C [Pa]. Its product with A_e integrates the
                 affine pressure exactly over the planar face.
    n̂_BA_M       unit normal directed out of N into M, expressed in M.
                 For two compliant elements it is parallel to ∇p_M − ∇p_N
                 after both gradients have been expressed in M.
    g_M, g_N     inward normal pressure derivatives [Pa/m]. In frame M,
                 g_M = n̂_BA_M·∇p_M and g_N = −n̂_BA_M·∇p_N.
    g            effective normal gradient [Pa/m], 1/g = 1/g_M + 1/g_N.
                 A rigid partner contributes zero reciprocal gradient.
    f_e0, k_s    input-state elastic normal force A_e p₀ [N] and face
                 stiffness A_e g [N/m], Drake's `fn0` and `stiffness`.
    φ₀           signed separation −p₀/g [m], negative in compression.

Newton stores n̂_AB_W = −R_WM n̂_BA_M and two body-frame witness points.
Their world midpoint is C and their signed separation along n̂_AB_W is φ₀.
The solver uses f_e0 = −k_s φ₀ in its contact law.

`HydroelasticMesh` preserves authored tetrahedra for compliant mesh
geometry. `register_hydroelastic_attributes` declares the per-shape
properties. `HydroelasticPipeline` and `HydroelasticConfig` control
collision and optional point-contact fallback.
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
