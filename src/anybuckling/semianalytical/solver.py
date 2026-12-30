"""Reduced semi-analytical PULS S3/U3 panel calculations.

This module is a first physics milestone for regular stiffened S3 panels and
unstiffened U3 panels.  It keeps the PULS CSV files as benchmark data and does
not fit corrections from them.  The implementation follows the direct
semi-analytical shape described in DNV-CG-0128 Sec.4:

* panel deflections are represented with Rayleigh-Ritz sine modes,
* a nonlinear equilibrium residual is traced along a proportional in-plane
  load path while lateral pressure remains fixed,
* elastic mode factors and a major-yield collapse check are reported as
  usage factors.

The production PULS code uses a richer element library and element validity
manual than the public guideline.  The result diagnostics therefore name the
covered assumptions instead of presenting this reduced model as PULS parity.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import hashlib
import math
import random
import statistics
import warnings
from dataclasses import asdict, dataclass, field, fields, replace
from collections import OrderedDict
from functools import cached_property, lru_cache
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, MutableMapping, NamedTuple, Sequence

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dgetrf, dgetrs, dposv, dpotrf

try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(func=None, **kwargs):
        if func is not None:
            return func
        return lambda wrapped: wrapped


EPS = 1.0e-12
# Elastic factor of a panel that has no stable state, or whose factor could not be found.
UNDETERMINED_FACTOR = 2.0 * EPS
SUPPORTED_IN_PLANE_SUPPORTS = {
    "Integrated": "method-a",
    "Girder - long": "method-b-long",
    "Girder - trans": "method-b-trans",
}
SUPPORTED_STIFFENER_TYPES = {"T-bar", "L-bulb", "Angle", "Flatbar"}
SUPPORTED_STIFFENER_BOUNDARIES = {"Cont", "Sniped"}
SNIPED_STRESS_CONVENTIONS = ("puls", "mechanical")
PRESSURE_SIDE_SIGNS = {"plate": (1.0,), "stiffener": (-1.0,), "both": (1.0, -1.0)}
SUPPORTED_ROTATIONAL_SUPPORTS = {"SS", "CL", "FS", ""}
# Rotational support codes are recognised but the U3 Ritz basis is simply
# supported on every edge: "CL" (clamped) is analysed as simply supported
# (conservative, reported in diagnostics) and "FS" (free edge) is rejected
# because a free edge analysed as simply supported is unconservative.
CLAMPED_ROTATIONAL_SUPPORT = "CL"
FREE_EDGE_ROTATIONAL_SUPPORT = "FS"
CSV_SAMPLE_METHOD_FIRST_N = "first-n"
CSV_SAMPLE_METHOD_STRATIFIED = "stratified-shuffle"
CSV_SAMPLE_METHOD_FULL = "full"
DEFAULT_CSV_SAMPLE_SIZE = 1200
DEFAULT_CSV_FIXTURE_SAMPLE_SIZE = 64
DEFAULT_CSV_SAMPLE_SEED = 128
DEFAULT_CSV_MODE_CONVERGENCE_SAMPLE_SIZE = 200
CSV_STRATIFICATION_KEYS = (
    "target_validity",
    "stiffener_type",
    "support",
    "stiffener_boundary",
    "pressure_state",
    "pressure_band",
    "usage_region",
)
DEFAULT_SHIP_SECTION_INPUTS = (
    r"C:\Github\ANYstructure\anystruct\ship_section_example.txt",
    r"C:\Users\AudunArnesenNyhus\OneDrive - Cefront\Documents\OKEA side section.txt",
    r"C:\Users\AudunArnesenNyhus\OneDrive - Cefront\Documents\OKEA mid section.txt",
    r"C:\Users\AudunArnesenNyhus\OneDrive - Cefront\Documents\OKEA transversal section.txt",
)
DEFAULT_RELIABILITY_BASELINE = Path("reports/puls_reliability_baseline.json")
DEFAULT_CSR_SP_TRAINING_CSV = Path("Processed CSV 20211019-113209_SP_inc_CSR.csv")
DEFAULT_CSR_UP_TRAINING_CSV = Path("Processed CSV 20211019-133434_UP_inc_CSR.csv")
PULS_MANUAL_S3_LIMITS = {
    "source": r"C:\Program Files\DNV\NauticusHull 20.36.2508\Manuals\UserManual PULS.pdf",
    "manual_file_date": "2025-08-05",
    "plate_slenderness_max": 200.0,
    "aspect_ratio_min": 0.17,
    "aspect_ratio_max": 20.0,
    "flatbar_web_slenderness_max": 35.0,
    "open_profile_web_slenderness_max": 90.0,
    "free_flange_slenderness_max": 15.0,
    "min_flange_width_to_web_height": 0.22,
}
PULS_MANUAL_U3_LIMITS = {
    "source": PULS_MANUAL_S3_LIMITS["source"],
    "manual_file_date": PULS_MANUAL_S3_LIMITS["manual_file_date"],
    "plate_slenderness_max": 200.0,
    "long_to_short_aspect_ratio_max": 20.0,
}
CSR_RULE_REFERENCE = {
    "source": (
        r"C:\Users\AudunArnesenNyhus\OneDrive - Cefront\Desktop\Rules and standards"
        r"\Common Structural Rules.pdf"
    ),
    "edition": "Rules for the Classification of Steel Ships 2014, Pt 12 Common Structural Rules",
    "proportions_clause": "Sec 10/2.2.1 and Table 10.2.1",
    "advanced_buckling_clause": "Sec 10/4 and Appendix D",
}
CSR_PLATE_SLENDERNESS_COEFFICIENTS = {
    "hull_envelope_or_tank_boundary": 100.0,
    "other_structure": 125.0,
}
CSR_STIFFENER_WEB_COEFFICIENTS = {
    "T-bar": 75.0,
    "Angle": 75.0,
    "L-bulb": 41.0,
    "Flatbar": 22.0,
}
CSR_FLANGE_OUTSTAND_COEFFICIENT = 12.0
CSR_MIN_TOTAL_FLANGE_WIDTH_TO_WEB_HEIGHT = 0.25
DEFAULT_ANYSTRUCTURE_CSR_CORROSION_ADDITION_MM = 2.0


@dataclass(frozen=True)
class S3PanelInput:
    """Input surface for the regular stiffened S3 panel milestone.

    Geometric dimensions are millimetres and stresses/pressure are MPa.  CSV
    PULS exports use positive in-plane normal stress for compression; the
    helper functions in this module preserve that sign convention.

    Coordinates: x runs along the stiffener (``length``), y across the plate
    between stiffeners (``stiffener_spacing``).  ``axial_stress`` is the
    uniform longitudinal stress sigma_x.  ``transverse_stress_1`` and
    ``transverse_stress_2`` are sigma_y at the two ends of the panel,
    x = 0 and x = length, varying linearly along the stiffener (DNV-RP-C201
    Sec 6.8 / Fig 6-6, as in the RP-C201 path of this package).  The elastic
    buckling driver uses the RP-C201 Sec 6.8 design value; the yield checks
    use the linear distribution.

    ``pressure_side`` is the side the lateral pressure acts on: ``"plate"``,
    ``"stiffener"`` or ``"both"`` (either may occur, the worse one counts).  It
    sets the sign of the pressure bending moment of sniped stiffeners.
    Continuous stiffeners are checked for pressure on both sides, whatever
    this setting is.
    """

    length: float
    stiffener_spacing: float
    plate_thickness: float
    stiffener_type: str
    stiffener_boundary: str
    stiffener_height: float
    web_thickness: float
    flange_width: float
    flange_thickness: float
    yield_stress_plate: float
    yield_stress_stiffener: float
    axial_stress: float
    transverse_stress_1: float
    transverse_stress_2: float
    shear_stress: float
    pressure: float
    in_plane_support: str
    elastic_modulus: float = 210000.0
    poisson_ratio: float = 0.3
    plate_corrosion_addition: float = 0.0
    web_corrosion_addition: float = 0.0
    flange_corrosion_addition: float = 0.0
    pressure_side: str = "plate"

    @property
    def width(self) -> float:
        return self.stiffener_spacing

    @property
    def mean_transverse_stress(self) -> float:
        return 0.5 * (self.transverse_stress_1 + self.transverse_stress_2)


@dataclass(frozen=True)
class U3PanelInput:
    """Input surface for the regular unstiffened U3 plate milestone.

    Geometric dimensions are millimetres and stresses/pressure are MPa.  The
    ANYstructure/PULS exports use two edge values for the longitudinal and
    the transverse stress (compression positive).  Coordinates: x along
    ``length``, y across ``width``.

    * ``axial_stress_1`` / ``axial_stress_2`` are sigma_x at the longitudinal
      edges y = 0 and y = width: sigma_x varies linearly across the width
      (in-plane bending, DNV-RP-C201 Sec 6.6 / Fig 6-5, stress ratio psi).
    * ``transverse_stress_1`` / ``transverse_stress_2`` are sigma_y at the ends
      x = 0 and x = length: sigma_y varies linearly along the length
      (DNV-RP-C201 Sec 6.8 / Fig 6-6).

    This is the only orientation that satisfies in-plane equilibrium without
    shear.  The elastic buckling drivers use the RP-C201 equivalent values
    (Sec 6.6 k_sigma(psi) for sigma_x, Sec 6.8 for sigma_y); the yield checks
    use the linear distributions.  ``axial_stress`` and
    ``mean_transverse_stress`` are the edge means (diagnostics only).
    """

    length: float
    width: float
    plate_thickness: float
    yield_stress_plate: float
    axial_stress_1: float
    axial_stress_2: float
    transverse_stress_1: float
    transverse_stress_2: float
    shear_stress: float
    pressure: float
    in_plane_support: str
    rotational_support_1: str = "SS"
    rotational_support_2: str = "SS"
    elastic_modulus: float = 210000.0
    poisson_ratio: float = 0.3
    plate_corrosion_addition: float = 0.0

    @property
    def axial_stress(self) -> float:
        return 0.5 * (self.axial_stress_1 + self.axial_stress_2)

    @property
    def mean_transverse_stress(self) -> float:
        return 0.5 * (self.transverse_stress_1 + self.transverse_stress_2)


# Controls of the former load stepping.
UNUSED_CONFIG_FIELDS = frozenset({
    "min_load_step",
    "load_step_cutback",
    "max_load_step_cutbacks",
    "use_accelerated_s3_continuation",
    "continuation_refinement_tolerance",
    "continuation_refinement_max_iterations",
})


# Numbers that may be zero; the others must be positive.
ZERO_CONFIG_FIELDS = frozenset({
    "plate_imperfection_breadth_fraction",
    "stiffener_imperfection_length_fraction",
    "nonlinear_membrane_factor",
    "web_local_sniped_eccentricity_factor",
    "torsional_imperfection_scale",
    "pressure_local_share",
    "pressure_global_share",
    "pressure_dominated_yield_preload_ratio",
    "min_aspect_ratio",
    "max_load_step_cutbacks",
    "continuation_refinement_max_iterations",
    "high_confidence_drift_limit",
    "medium_confidence_drift_limit",
})


@lru_cache(maxsize=1)
def _config_rules() -> tuple[tuple[str, str, float], ...]:
    """Return name, type and whether zero is allowed (0.0) or not (EPS) of every numerical setting."""

    return tuple(
        (item.name, str(item.type), 0.0 if item.name in ZERO_CONFIG_FIELDS else EPS)
        for item in fields(S3SolverConfig)
        if item.type != "str"
    )


def _checked_setting(value: Any, kind: str, lowest: float) -> Any:
    """Return a setting, sequences as tuples; the error text of a refused one completes "must be"."""

    if kind == "bool":
        if isinstance(value, (bool, np.bool_)):
            return value
        raise TypeError("True or False")
    if kind.startswith("tuple"):
        integers = kind.startswith("tuple[int")
        wanted = "different positive whole numbers" if integers else "numbers from 0 to 1"
        if not isinstance(value, (tuple, list, np.ndarray)) or len(value) == 0:
            raise TypeError(f"a tuple of {wanted}")
        for item in value:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral if integers else Real):
                raise TypeError(f"a tuple of {wanted}")
            if not (item >= 1 if integers else 0.0 <= item <= 1.0):
                raise ValueError(f"a tuple of {wanted}")
        if integers and len(set(value)) < len(value):
            raise ValueError(f"a tuple of {wanted}")
        return value if isinstance(value, tuple) else tuple(value)
    if value is None and kind.endswith("| None"):
        return value
    whole = kind == "int"
    wanted = f"a finite {'whole ' if whole else ''}number, {'zero or more' if lowest == 0.0 else 'more than zero'}"
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral if whole else Real):
        raise TypeError(wanted)
    if not (math.isfinite(value) and value >= lowest):
        raise ValueError(wanted)
    return value


def _usable_factor_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the elastic candidates; one without a positive finite factor stays, as almost zero, and refuses the panel.

    What does not buckle under the loads is no candidate at all, so a factor
    that is missing, infinite, zero, negative or not a number tells nothing.
    """

    return [
        row
        if row["factor"] is not None and EPS < row["factor"] < math.inf
        else {**row, "factor": UNDETERMINED_FACTOR, "raw_factor": UNDETERMINED_FACTOR}
        for row in rows
    ]


def _is_undetermined(buckling: Mapping[str, Any]) -> bool:
    """Return whether an elastic candidate of the panel has no value, see :func:`_usable_factor_rows`."""

    families = [row["critical_factor"] for row in buckling["modeled_failure_families"].values()]
    if buckling["critical_factor"] is None and not families:
        return False  # nothing buckles under these loads
    return not all(
        factor is not None and UNDETERMINED_FACTOR < factor < math.inf
        for factor in (buckling["critical_factor"], *families)
    )


@dataclass(frozen=True, kw_only=True)
class S3SolverConfig:
    """Numerical and covered-domain controls for the reduced S3 solver.

    The fields are keyword-only, so that a new one never shifts the others.
    """

    longitudinal_modes: tuple[int, ...] = (1, 2, 3)
    transverse_modes: tuple[int, ...] = (1, 2)
    web_longitudinal_modes: tuple[int, ...] = (1, 2, 3)
    web_depth_modes: tuple[int, ...] = (1, 2)
    # Production-tolerance model imperfections per DNV-CG-0128 Sec.6 (based on
    # IACS Rec.47): plate imperfection b/200 of the plate breadth and stiffener
    # imperfection L/1000 of the stiffener length, applied to the critical mode
    # shape of each Ritz family.
    # Zero means almost flat, see ``PERFECT_PLATE_IMPERFECTION``.
    plate_imperfection_breadth_fraction: float = 1.0 / 200.0
    stiffener_imperfection_length_fraction: float = 1.0 / 1000.0
    nonlinear_membrane_factor: float = 0.75
    global_stiffened_strip_capacity_factor: float | None = None
    web_shear_interaction_exponent: float = 1.0
    local_plate_web_interaction_exponent: float = 1.20
    flanged_local_plate_restraint_factor: float = 1.10
    s3_shear_buckling_capacity_factor: float = 0.75
    use_effective_stiffener_width: bool = False
    web_local_sniped_eccentricity_factor: float = 1.0
    torsional_imperfection_scale: float = 1.0
    torsional_restraint_factor: float = 1.0
    pressure_local_share: float = 0.0
    pressure_global_share: float = 1.0
    use_separate_s3_pressure_modes: bool = True
    s3_pressure_mode_stiffness_factor: float = 5.0
    # The buckling-strength usage factor includes the ultimate capacity, so it
    # is never below the ultimate usage factor (as in U3, and as the
    # ``max_uf_order_violations`` gate requires).  False excludes a
    # pressure-dominated first yield from the buckling-strength envelope (a
    # PULS-style convention where plate yield under lateral pressure is checked
    # by the rule scantling formulas); the excluded value is reported in
    # ``excluded_component_capacity_factors``.
    include_pressure_dominated_yield_in_buckling_strength: bool = True
    # The Perry-type stiffener lateral-deformation amplification (assumed bow
    # L/1000 per DNV-CG-0128 Sec.6) is part of the PULS stiffener limit
    # states, so it participates in the ultimate yield path by default.
    include_lateral_deformation_in_ultimate_yield: bool = True
    include_global_curvature_in_plate_yield: bool = False
    pressure_dominated_yield_preload_ratio: float = 0.05
    s3_major_yield_reserve_factor: float = 1.0
    yield_utilization_limit: float = 1.0
    pressure_yield_limit: float = 1.0
    max_load_factor: float = 100.0
    # Load-factor step; the continuation also limits every step relative to the
    # local elastic factor and the current load, see ``_next_load_step``.
    initial_load_step: float = 0.5
    load_step_growth: float = 2.0
    max_load_step: float | None = None
    # Without effect since the load path chooses its steps itself; still
    # accepted, see ``__post_init__``.
    min_load_step: float = 1.0e-4
    load_step_cutback: float = 0.5
    max_load_step_cutbacks: int = 12
    use_accelerated_s3_continuation: bool = False
    continuation_refinement_tolerance: float = 1.0e-5
    continuation_refinement_max_iterations: int = 10
    newton_max_iterations: int = 40
    newton_tolerance: float = 1.0e-7
    min_aspect_ratio: float = 0.15
    max_aspect_ratio: float = 12.0
    max_plate_slenderness: float = 250.0
    max_web_slenderness: float = 180.0
    max_flange_slenderness: float = 45.0
    max_web_to_flange_ratio: float = 5.0
    hot_spot_grid: tuple[float, ...] = (0.125, 0.25, 0.5, 0.75, 0.875)
    membrane_hot_spot_fractions: tuple[float, ...] = (
        0.0,
        0.125,
        0.25,
        0.375,
        0.5,
        0.625,
        0.75,
        0.875,
        1.0,
    )
    check_mode_convergence: bool = False
    medium_longitudinal_modes: tuple[int, ...] = (1, 2, 3, 4)
    medium_transverse_modes: tuple[int, ...] = (1, 2, 3)
    high_longitudinal_modes: tuple[int, ...] = (1, 2, 3, 4, 5)
    high_transverse_modes: tuple[int, ...] = (1, 2, 3, 4)
    high_confidence_drift_limit: float = 0.05
    medium_confidence_drift_limit: float = 0.12
    include_solver_diagnostics: bool = True
    # Plate buckling under longitudinal compression needs about a/b
    # half-waves, and the first-yield ultimate about twice as many.  With
    # ``auto_mode_count`` the S3 local-plate family and the U3 plate use
    # longitudinal half-waves 1..max(3, ceil(2 a/b) + 1) together with
    # ``longitudinal_modes``; plates wider than long (b > a) also use
    # transverse half-waves 1..max(2, ceil(2 b/a) + 1) together with
    # ``transverse_modes``.  The S3 global families keep the configured tuples.
    # Set it to False to use exactly the configured mode tuples (faster, but
    # the ultimate is then not converged for a/b > 1).
    auto_mode_count: bool = True
    # Sniped stiffeners: "mechanical" uses the applied stresses; "puls" multiplies
    # the transverse and shear stress by A / A_plate in the ultimate capacity, as
    # PULS does.  See ``_ultimate_load_panel``.  The check of the plate
    # between the stiffeners always uses the applied stresses; with
    # "mechanical" it counts the bending of the buckles as well.
    sniped_stress_convention: str = "mechanical"
    # Continuous stiffeners, lateral pressure: "both" checks either side in
    # every span; "panel" uses ``pressure_side`` of the panel, as for sniped
    # stiffeners (the pressure may still be absent from the span).
    continuous_pressure_side: str = "both"
    # Continuous stiffeners, bow: "global" amplifies it up to the global
    # elastic factor of all stresses; "stiffener" by the axial force in the
    # stiffener with its plating alone, as for sniped stiffeners.
    continuous_bow_amplification: str = "global"

    def __post_init__(self) -> None:
        for name, kind, lowest in _config_rules():
            value = getattr(self, name)
            try:
                checked = _checked_setting(value, kind, lowest)
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"S3SolverConfig: {name} must be {error}, got {value!r}") from None
            if checked is not value:
                object.__setattr__(self, name, checked)
        for name, allowed in (
            ("continuous_pressure_side", ("both", "panel")),
            ("continuous_bow_amplification", ("global", "stiffener")),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        unused = [
            item.name for item in fields(self)
            if item.name in UNUSED_CONFIG_FIELDS and getattr(self, item.name) != item.default
        ]
        if unused:
            # Level 3: the caller of the generated __init__.
            warnings.warn(
                f"S3SolverConfig: {', '.join(unused)} without effect; the load path chooses its steps itself",
                DeprecationWarning,
                stacklevel=3,
            )


@dataclass(frozen=True)
class S3SectionProperties:
    area: float
    centroid_from_plate_midplane: float
    inertia_x: float
    top_distance: float
    bottom_distance: float
    plate_area: float
    stiffener_area: float

    @property
    def section_modulus(self) -> float:
        return self.inertia_x / max(self.top_distance, self.bottom_distance, EPS)

    @property
    def top_section_modulus(self) -> float:
        return self.inertia_x / max(self.top_distance, EPS)

    @property
    def attached_plate_section_modulus(self) -> float:
        return self.inertia_x / max(self.bottom_distance, EPS)


@dataclass(frozen=True)
class OrthotropicStiffness:
    d11: float
    d12: float
    d22: float
    d66: float
    membrane_thickness: float


@dataclass(frozen=True)
class RitzMode:
    family: str
    m: int
    n: int
    kx: float
    ky: float
    linear_stiffness: float
    geometric_stiffness: float
    pressure_force: float
    imperfection: float
    nonlinear_stiffness: float

    @property
    def label(self) -> str:
        return f"{self.family}:{self.m},{self.n}"


@dataclass(frozen=True)
class MembraneField:
    """Second-order von Karman/Marguerre membrane stress field for a sine basis.

    For an added deflection ``w = sum_i q_i sin(kx_i x) sin(ky_i y)`` and an
    initial deflection ``w0`` in the same basis, the Marguerre compatibility
    equation gives the Airy stress function as a finite cosine-harmonic series

        nabla^4 F = E [ L(w + w0, w + w0) - L(w0, w0) ]

    with ``L(u, v) = u_xy v_xy - (u_xx v_yy + u_yy v_xx) / 2``.  Each harmonic
    ``h`` with wave numbers ``P = p pi / a`` and ``Q = q pi / b`` carries the
    quadratic amplitude

        A_h = (q + q0)^T G_h (q + q0) - q0^T G_h q0

    and the exact particular solution
    ``F_h = E A_h cos(P x) cos(Q y) / (P^2 + Q^2)^2``.  Both the redistributed
    membrane stresses and the membrane strain energy follow analytically from
    this solution with no empirical coefficients.  Stresses are stored in the
    compression-positive convention used by the panel inputs.
    """

    elastic_modulus: float
    thickness: float
    imperfection_offset: np.ndarray
    energy_matrix: np.ndarray
    # Harmonic numbers p, q, parity (True for cos*cos) and the stations of the
    # stress check, which form a rectangular grid: x repeats, y runs fastest.
    p_counts: np.ndarray
    q_counts: np.ndarray
    is_cos_cos: np.ndarray
    sigma_x_factors: np.ndarray
    sigma_y_factors: np.ndarray
    tau_factors: np.ndarray
    grid_x_fractions: np.ndarray
    grid_y_fractions: np.ndarray
    x_shapes: tuple[np.ndarray, np.ndarray]
    y_shapes: tuple[np.ndarray, np.ndarray]
    edge_mean_axial_factors: np.ndarray
    # The coupling tensor C (harmonics x modes x modes) and E are about 1 %
    # non-zero and stored sparse: C as rows (h, i) x j, and flattened as
    # (i, j) x h.
    coupling_shape: tuple[int, int, int]
    coupling_rows: Any
    coupling_flat_transposed: Any
    energy_sparse: Any
    # Reflection classes of the modes and the harmonics, see :class:`_MembraneView`.
    mode_classes: np.ndarray
    harmonic_classes: np.ndarray
    # Views, shared by all initial deflections, and the last amplitudes with their stresses, of this one.
    views: dict[Any, Any] = field(default_factory=dict, repr=False, compare=False)
    recent: list[Any] = field(default_factory=list, repr=False, compare=False)

    @cached_property
    def offset_classes(self) -> int:
        """Return the classes of the harmonics that the initial deflection has, one bit each."""

        return _present_classes(self.harmonic_classes, self.imperfection_offset)

    @property
    def coupling(self) -> np.ndarray:
        """Return the dense coupling tensor (large; for inspection only)."""

        return self.coupling_rows.toarray().reshape(self.coupling_shape)

    @cached_property
    def _sigma_shape(self) -> np.ndarray:
        x_cos, _ = self.x_shapes
        y_cos, y_sin = self.y_shapes
        p, q = self.p_counts, self.q_counts
        shape = np.where(self.is_cos_cos, y_cos[:, q], y_sin[:, q])
        return (x_cos[:, None, p] * shape[None, :, :]).reshape(-1, len(p))

    @cached_property
    def sigma_x_grid(self) -> np.ndarray:
        """Return sigma_x per unit harmonic amplitude at the stations."""

        return self._sigma_shape * self.sigma_x_factors

    @cached_property
    def sigma_y_grid(self) -> np.ndarray:
        """Return sigma_y per unit harmonic amplitude at the stations."""

        return self._sigma_shape * self.sigma_y_factors

    @cached_property
    def tau_grid(self) -> np.ndarray:
        """Return tau per unit harmonic amplitude at the stations."""

        _, x_sin = self.x_shapes
        y_cos, y_sin = self.y_shapes
        p, q = self.p_counts, self.q_counts
        shape = np.where(self.is_cos_cos, y_sin[:, q], -y_cos[:, q])
        return (x_sin[:, None, p] * shape[None, :, :]).reshape(-1, len(p)) * self.tau_factors


@dataclass(frozen=True)
class RitzRuntime:
    modes: Sequence[RitzMode]
    linear: np.ndarray
    geometric: np.ndarray
    nonlinear: np.ndarray
    pressure: np.ndarray
    imperfection: np.ndarray
    max_delta: np.ndarray
    geometric_coupling: dict[str, Any]
    global_centerline_d2x: np.ndarray
    membrane: MembraneField | None = None
    # (amplitudes, load factor, tangent) of the last converged Newton solution,
    # reused by the stability checks of the same state.
    converged_state: list[Any] = field(default_factory=list)

    @cached_property
    def geometric_classes(self) -> int:
        """Return the differences of reflection class that the geometric stiffness couples, one bit each."""

        classes = self.membrane.mode_classes
        rows, columns = np.nonzero(self.geometric)
        return _class_bits(classes[rows] ^ classes[columns])


@dataclass
class S3Result:
    buckling_usage_factor: float | None
    ultimate_usage_factor: float | None
    valid: bool
    elastic_buckling_usage_factor: float | None = None
    invalid_reason: str | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    covered_domain_notes: list[str] = field(default_factory=list)
    confidence: str = "low"
    confidence_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "buckling_usage_factor": self.buckling_usage_factor,
            "ultimate_usage_factor": self.ultimate_usage_factor,
            "elastic_buckling_usage_factor": self.elastic_buckling_usage_factor,
            "valid": self.valid,
            "invalid_reason": self.invalid_reason,
            "diagnostics": self.diagnostics,
            "covered_domain_notes": list(self.covered_domain_notes),
            "confidence": self.confidence,
            "confidence_reasons": list(self.confidence_reasons),
        }


@dataclass(frozen=True)
class _Rectangle:
    area: float
    centroid: float
    height: float

    @property
    def local_inertia_x(self) -> float:
        return self.area * self.height * self.height / 12.0


def _float_from_row(row: Mapping[str, Any], key: str) -> float:
    value = row.get(key, "")
    if value is None:
        raise ValueError(f"Missing numeric value for {key}")
    text = str(value).strip()
    if text == "":
        raise ValueError(f"Missing numeric value for {key}")
    return float(text)


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    if math.isnan(parsed):
        return None
    return parsed


def row_to_s3_input(row: Mapping[str, Any]) -> S3PanelInput:
    """Map a PULS stiffened-panel CSV row into the solver input type."""

    elastic_modulus = _optional_float(row.get("Modulus of elasticity"))
    poisson_ratio = _optional_float(row.get("Poisson's ratio"))
    if poisson_ratio is None:
        poisson_ratio = _optional_float(row.get("Poisson ratio"))
    return S3PanelInput(
        length=_float_from_row(row, "Length of panel"),
        stiffener_spacing=_float_from_row(row, "Stiffener spacing"),
        plate_thickness=_float_from_row(row, "Plate thick."),
        stiffener_type=str(row.get("Stiffener type", "")).strip(),
        stiffener_boundary=str(row.get("Stiffener boundary", "")).strip(),
        stiffener_height=_float_from_row(row, "Stiff. Height"),
        web_thickness=_float_from_row(row, "Web thick."),
        flange_width=_float_from_row(row, "Flange width"),
        flange_thickness=_float_from_row(row, "Flange thick."),
        yield_stress_plate=_float_from_row(row, "Yield stress plate"),
        yield_stress_stiffener=_float_from_row(row, "Yield stress stiffener"),
        axial_stress=_float_from_row(row, "Axial stress"),
        transverse_stress_1=_float_from_row(row, "Trans. stress 1"),
        transverse_stress_2=_float_from_row(row, "Trans. stress 2"),
        shear_stress=_float_from_row(row, "Shear stress"),
        pressure=_float_from_row(row, "Pressure (fixed)"),
        in_plane_support=str(row.get("In-plane support", "")).strip(),
        elastic_modulus=(
            elastic_modulus
            if elastic_modulus is not None
            else S3PanelInput.__dataclass_fields__["elastic_modulus"].default
        ),
        poisson_ratio=(
            poisson_ratio
            if poisson_ratio is not None
            else S3PanelInput.__dataclass_fields__["poisson_ratio"].default
        ),
    )


def row_to_u3_input(row: Mapping[str, Any]) -> U3PanelInput:
    """Map a PULS unstiffened-panel row/export into the solver input type."""

    elastic_modulus = _optional_float(row.get("Modulus of elasticity"))
    poisson_ratio = _optional_float(row.get("Poisson's ratio"))
    if poisson_ratio is None:
        poisson_ratio = _optional_float(row.get("Poisson ratio"))
    axial_1 = _float_from_row(row, "Axial stress")
    axial_2 = _optional_float(row.get("Axial stress 2"))
    transverse_1 = _optional_float(row.get("Trans. stress 1"))
    if transverse_1 is None:
        transverse_1 = _optional_float(row.get("Trans. Stress"))
    if transverse_1 is None:
        transverse_1 = _optional_float(row.get("Trans. stress"))
    if transverse_1 is None:
        raise ValueError("Missing numeric value for Trans. stress 1")
    transverse_2 = _optional_float(row.get("Trans. stress 2"))
    if transverse_2 is None:
        transverse_2 = _optional_float(row.get("Trans. Stress 2"))
    if transverse_2 is None:
        transverse_2 = transverse_1
    return U3PanelInput(
        length=_float_from_row(row, "Plate length"),
        width=_float_from_row(row, "Plate width"),
        plate_thickness=_float_from_row(row, "Plate thick."),
        yield_stress_plate=_float_from_row(row, "Yield stress plate"),
        axial_stress_1=axial_1,
        axial_stress_2=axial_1 if axial_2 is None else axial_2,
        transverse_stress_1=transverse_1,
        transverse_stress_2=transverse_2,
        shear_stress=_float_from_row(row, "Shear stress"),
        pressure=_float_from_row(row, "Pressure (fixed)"),
        in_plane_support=str(row.get("In-plane support", "")).strip(),
        rotational_support_1=str(row.get("Rotational support", "SS") or "SS").strip(),
        rotational_support_2=str(row.get("Rotational support 2", "SS") or "SS").strip(),
        elastic_modulus=(
            elastic_modulus
            if elastic_modulus is not None
            else U3PanelInput.__dataclass_fields__["elastic_modulus"].default
        ),
        poisson_ratio=(
            poisson_ratio
            if poisson_ratio is not None
            else U3PanelInput.__dataclass_fields__["poisson_ratio"].default
        ),
    )


_MISSING = object()


def _ship_section_value(section: Mapping[str, Any], key: str, default: Any = _MISSING) -> Any:
    if key in section:
        value = section[key]
    elif default is not _MISSING:
        value = default
    else:
        value = section[key]
    if isinstance(value, (list, tuple)):
        return value[0]
    return value


def _ship_section_optional_value(
    section: Mapping[str, Any],
    *keys: str,
    default: Any = "",
) -> Any:
    for key in keys:
        if key in section:
            return _ship_section_value(section, key)
    return default


def ship_section_record_to_csv_row(record: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one ANYstructure ship-section PULS result record to CSV-like S3 fields."""

    plate = record["Plate geometry"]
    stiffener = record["Primary stiffeners"]
    material = record["Material"]
    loads = record["Applied loads"]
    support = record.get("Bound cond.", {})
    buckling = record.get("Buckling strength", {})
    ultimate = record.get("Ultimate capacity", {})
    global_elastic = record.get("Global elastic buckling", {})
    local_elastic = record.get("Local elastic buckling", {})
    failure_modes = record.get("Failure modes", {})
    transverse_stress = _ship_section_value(loads, "Trans. stress")

    return {
        "_ship_line": record.get("Identification", ""),
        "Length of panel": _ship_section_value(plate, "Length of panel"),
        "Stiffener spacing": _ship_section_value(plate, "Stiffener spacing"),
        "Plate thick.": _ship_section_value(plate, "Plate thick."),
        "Stiffener type": _ship_section_value(stiffener, "Stiffener type"),
        "Stiffener boundary": _ship_section_value(stiffener, "Stiffener boundary"),
        "Stiff. Height": _ship_section_value(stiffener, "Stiff. Height"),
        "Web thick.": _ship_section_value(stiffener, "Web thick."),
        "Flange width": _ship_section_value(stiffener, "Flange width"),
        "Flange thick.": _ship_section_value(stiffener, "Flange thick."),
        "Yield stress plate": _ship_section_value(material, "Yield stress plate"),
        "Yield stress stiffener": _ship_section_value(material, "Yield stress stiffener"),
        "Modulus of elasticity": _ship_section_value(material, "Modulus of elasticity"),
        "Poisson's ratio": _ship_section_value(material, "Poisson's ratio"),
        "Axial stress": _ship_section_value(loads, "Axial stress"),
        "Trans. stress 1": transverse_stress,
        "Trans. stress 2": _ship_section_value(loads, "Trans. stress 2", transverse_stress),
        "Shear stress": _ship_section_value(loads, "Shear stress"),
        "Pressure (fixed)": _ship_section_value(loads, "Pressure (fixed)"),
        "In-plane support": _ship_section_value(support, "In-plane support") if support else "",
        "Buckling Actual usage Factor inc NaN": (
            _ship_section_value(buckling, "Actual usage Factor") if buckling else ""
        ),
        "Ultimate Actual usage Factor inc NaN": (
            _ship_section_value(ultimate, "Actual usage Factor") if ultimate else ""
        ),
        "output cl str buc": _ship_section_value(buckling, "Status") if buckling else "",
        "PULS global axial stress": _ship_section_optional_value(
            global_elastic,
            "Axial stress",
        ),
        "PULS global trans stress": _ship_section_optional_value(
            global_elastic,
            "Trans. Stress",
            "Trans. stress",
        ),
        "PULS global shear stress": _ship_section_optional_value(
            global_elastic,
            "Shear stress",
        ),
        "PULS local axial stress": _ship_section_optional_value(
            local_elastic,
            "Axial stress",
        ),
        "PULS local trans stress": _ship_section_optional_value(
            local_elastic,
            "Trans. Stress",
            "Trans. stress",
        ),
        "PULS local shear stress": _ship_section_optional_value(
            local_elastic,
            "Shear stress",
        ),
        "PULS failure plate buckling percent": _ship_section_optional_value(
            failure_modes,
            "Plate buckling",
        ),
        "PULS failure global stiffener buckling percent": _ship_section_optional_value(
            failure_modes,
            "Global stiffener buckling",
        ),
        "PULS failure torsional stiffener buckling percent": _ship_section_optional_value(
            failure_modes,
            "Torsional stiffener buckling",
        ),
        "PULS failure web stiffener buckling percent": _ship_section_optional_value(
            failure_modes,
            "Web stiffener buckling",
        ),
    }


def ship_section_record_to_u3_row(record: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten one ANYstructure ship-section PULS result record to CSV-like U3 fields."""

    plate = record["Geometry"]
    material = record["Material"]
    loads = record["Applied loads"]
    support = record.get("Boundary conditions", record.get("Bound cond.", {}))
    buckling = record.get("Buckling strength", {})
    ultimate = record.get("Ultimate capacity", {})
    transverse_stress = _ship_section_value(loads, "Trans. Stress", _ship_section_value(loads, "Trans. stress", 0.0))

    return {
        "_ship_line": record.get("Identification", ""),
        "Panel family": "U3",
        "Plate length": _ship_section_value(plate, "Plate length"),
        "Plate width": _ship_section_value(plate, "Plate width"),
        "Plate thick.": _ship_section_value(plate, "Plate thick."),
        "Yield stress plate": _ship_section_value(material, "Yield st. plate", _ship_section_value(material, "Yield stress plate", "")),
        "Modulus of elasticity": _ship_section_value(material, "Modulus of elasticity"),
        "Poisson's ratio": _ship_section_value(material, "Poisson's ratio"),
        "Axial stress": _ship_section_value(loads, "Axial stress"),
        "Axial stress 2": _ship_section_value(loads, "Axial stress 2", _ship_section_value(loads, "Axial stress")),
        "Trans. stress 1": transverse_stress,
        "Trans. stress 2": _ship_section_value(loads, "Trans. Stress 2", transverse_stress),
        "Shear stress": _ship_section_value(loads, "Shear stress"),
        "Pressure (fixed)": _ship_section_value(loads, "Pressure (fixed)"),
        "In-plane support": _ship_section_value(support, "In-plane support") if support else "",
        "Rotational support": _ship_section_value(support, "Rotational support", "SS") if support else "SS",
        "Rotational support 2": _ship_section_value(support, "Rotational support 2", "SS") if support else "SS",
        "Buckling Actual usage Factor inc NaN": (
            _ship_section_value(buckling, "Actual usage Factor") if buckling else ""
        ),
        "Ultimate Actual usage Factor inc NaN": (
            _ship_section_value(ultimate, "Actual usage Factor") if ultimate else ""
        ),
        "output cl str buc": _ship_section_value(buckling, "Status") if buckling else "",
    }


def _anystructure_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _anystructure_stiffener_type(value: Any) -> str:
    return {
        "T": "T-bar",
        "T-bar": "T-bar",
        "L": "Angle",
        "Angle": "Angle",
        "L-bulb": "L-bulb",
        "FB": "Flatbar",
        "F": "Flatbar",
        "Flatbar": "Flatbar",
    }.get(str(value), str(value))


def _anystructure_stiffener_boundary(value: Any) -> str:
    return {
        "C": "Cont",
        "Cont": "Cont",
        "Continuous": "Cont",
        "S": "Sniped",
        "Sniped": "Sniped",
    }.get(str(value), str(value))


def _anystructure_in_plane_support(value: Any) -> str:
    text = str(value or "").strip()
    normalized = text.lower().replace("_", " ").replace("  ", " ")
    return {
        "Int": "Integrated",
        "int": "Integrated",
        "Integrated": "Integrated",
        "integrated": "Integrated",
        "GL": "Girder - long",
        "gl": "Girder - long",
        "Girder - long": "Girder - long",
        "girder - long": "Girder - long",
        "girder long": "Girder - long",
        "GT": "Girder - trans",
        "gt": "Girder - trans",
        "Girder - trans": "Girder - trans",
        "girder - trans": "Girder - trans",
        "girder trans": "Girder - trans",
    }.get(text, {
        "int": "Integrated",
        "integrated": "Integrated",
        "gl": "Girder - long",
        "girder - long": "Girder - long",
        "girder long": "Girder - long",
        "gt": "Girder - trans",
        "girder - trans": "Girder - trans",
        "girder trans": "Girder - trans",
    }.get(normalized, text))


def _anystructure_up_boundary_edges(value: Any) -> tuple[str, str, str, str]:
    """Return UP rotational support codes for left, right, upper, lower edges."""

    text = str(value or "SSSS").strip().upper().replace("-", "").replace(" ", "")
    if text in {"CCCC", "CLCL", "CC", "CL"}:
        return "CL", "CL", "CL", "CL"
    if text in {"SSSS", "SS"}:
        return "SS", "SS", "SS", "SS"
    if text in {"FSFS", "FFFF", "FS"}:
        return "FS", "FS", "FS", "FS"
    if len(text) != 4:
        text = "SSSS"

    edges: list[str] = []
    for letter in text:
        if letter == "C":
            edges.append("CL")
        elif letter == "F":
            edges.append("FS")
        else:
            edges.append("SS")
    return edges[0], edges[1], edges[2], edges[3]


def _anystructure_rotational_supports(value: Any) -> tuple[str, str]:
    left, right, upper, lower = _anystructure_up_boundary_edges(value)

    def paired(first: str, second: str) -> str:
        # A single free edge must not disappear into "SS" (unconservative);
        # it is carried as "FS", which the U3 validation rejects.  Mixed
        # clamped/simply supported pairs are analysed as SS (conservative).
        if FREE_EDGE_ROTATIONAL_SUPPORT in (first, second):
            return FREE_EDGE_ROTATIONAL_SUPPORT
        if first == second == CLAMPED_ROTATIONAL_SUPPORT:
            return CLAMPED_ROTATIONAL_SUPPORT
        return "SS"

    return paired(left, right), paired(upper, lower)


def _anystructure_selected_method(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"1", "buckling"}:
        return "buckling"
    if text in {"2", "ultimate"}:
        return "ultimate"
    return text


def _selected_anystructure_method(calc_object: Any, selected_method: Any = None) -> str:
    """Return the PULS result branch requested by ANYstructure optimization."""

    if selected_method is not None:
        return _anystructure_selected_method(selected_method)
    all_structure = calc_object[0] if isinstance(calc_object, (list, tuple)) else calc_object
    try:
        return _anystructure_selected_method(all_structure.Plate.get_puls_method())
    except Exception:
        return ""


def _anystructure_material_factor(all_structure: Any) -> float | None:
    for candidate in (
        getattr(all_structure, "Plate", None),
        getattr(all_structure, "Stiffener", None),
        all_structure,
    ):
        if candidate is None:
            continue
        for name in ("mat_factor", "_mat_factor"):
            try:
                value = getattr(candidate, name)
            except Exception:
                continue
            parsed = _optional_float(value)
            if parsed is not None and parsed > EPS:
                return parsed
    return None


def _main_dict_value(candidate: Any, names: Sequence[str]) -> float | None:
    try:
        main_dict = getattr(candidate, "_main_dict")
    except Exception:
        main_dict = None
    if not isinstance(main_dict, Mapping):
        return None
    normalized = {str(key).strip().lower(): value for key, value in main_dict.items()}
    for name in names:
        value = normalized.get(name.strip().lower())
        if isinstance(value, (list, tuple)) and value:
            value = value[0]
        parsed = _optional_float(value)
        if parsed is not None:
            return parsed
    return None


def _anystructure_corrosion_addition_mm(
    *candidates: Any,
    default_mm: float = DEFAULT_ANYSTRUCTURE_CSR_CORROSION_ADDITION_MM,
) -> float:
    """Return a full local CSR corrosion addition in mm.

    ANYstructure currently stores plate/stiffener geometry as gross scantlings.
    If a project object exposes an explicit corrosion addition, use it.  Values
    less than 0.05 are treated as metres; larger values are treated as mm.
    """

    names = (
        "corrosion_addition_mm",
        "corrosion_addition",
        "tcorr",
        "t_corr",
        "corr_add",
        "cor_add",
        "tk",
        "plate corrosion addition",
        "corrosion addition",
    )
    for candidate in candidates:
        if candidate is None:
            continue
        for name in names:
            try:
                parsed = _optional_float(getattr(candidate, name))
            except Exception:
                parsed = None
            if parsed is not None:
                if parsed <= EPS:
                    return 0.0
                return parsed * 1000.0 if parsed < 0.05 else parsed
        parsed = _main_dict_value(candidate, names)
        if parsed is not None:
            if parsed <= EPS:
                return 0.0
            return parsed * 1000.0 if parsed < 0.05 else parsed
    return max(float(default_mm), 0.0)


# A stiffener spacing / plate width below this value (mm) cannot occur in a
# real plate field.  It identifies a duck-typed object whose scantlings are
# stored in metres (the ANYstructure ``CalcScantlings`` private fields use
# metres; its public properties return mm).
_ANYSTRUCTURE_METRE_SCALED_SPACING_LIMIT_MM = 10.0


def _anystructure_csr_panel_input(panel: S3PanelInput | U3PanelInput) -> S3PanelInput | U3PanelInput:
    """Return the CSR-check panel for the ANYstructure adapters.

    :func:`anystructure_panel_input` already returns millimetres (the
    ``CalcScantlings`` properties return spacing and scantlings in mm and the
    span, given in m, is converted), so the panel is used unchanged.  The
    former per-value rule (multiply every value below 10 by 1000) read common
    8 mm plates as 8000 mm and made the CSR plate check always pass.

    The only conversion left is for a whole duck-typed object whose spacing is
    below 10 mm, which is impossible in mm: all of its scantlings are then in
    metres and are converted together, never value by value.  The length is
    built from the span in metres by the adapter and is already in mm.
    """

    if isinstance(panel, S3PanelInput):
        if panel.stiffener_spacing >= _ANYSTRUCTURE_METRE_SCALED_SPACING_LIMIT_MM:
            return panel
        return replace(
            panel,
            stiffener_spacing=panel.stiffener_spacing * 1000.0,
            plate_thickness=panel.plate_thickness * 1000.0,
            stiffener_height=panel.stiffener_height * 1000.0,
            web_thickness=panel.web_thickness * 1000.0,
            flange_width=panel.flange_width * 1000.0,
            flange_thickness=panel.flange_thickness * 1000.0,
        )
    if panel.width >= _ANYSTRUCTURE_METRE_SCALED_SPACING_LIMIT_MM:
        return panel
    return replace(
        panel,
        width=panel.width * 1000.0,
        plate_thickness=panel.plate_thickness * 1000.0,
    )


def _anystructure_csr_requirement(panel: S3PanelInput | U3PanelInput) -> dict[str, Any]:
    csr_panel = _anystructure_csr_panel_input(panel)
    requirement = calculate_csr_requirement(csr_panel)
    if csr_panel is not panel:
        requirement["notes"] = list(requirement["notes"]) + [
            "the input object stores its scantlings in metres (spacing below 10 mm); all "
            "scantlings were converted to mm together for the CSR check"
        ]
    return requirement


def _anystructure_axial_end_stresses(sigma_x1: float, sigma_x2: float) -> list[tuple[str, float]]:
    """Return the S3 axial design stress(es) to solve, labelled by end.

    The reduced S3 input carries one axial stress.  Equal ends give one value.
    Unequal ends are both solved and the envelope is reported, because neither
    end bounds the other: the von Mises stress is largest at the end with the
    smaller axial stress when the transverse stress has the same sign, and a
    large tension end yields before a small compression end buckles.  The first
    entry is the end with the larger magnitude, or the compression end when
    the signs differ.
    """

    if sigma_x1 == sigma_x2:
        return [("single", sigma_x1)]
    high, low = max(sigma_x1, sigma_x2), min(sigma_x1, sigma_x2)
    if sigma_x1 * sigma_x2 < 0:
        return [("compression-end", high), ("tension-end", low)]
    ends = [("more-compressed-end", high), ("less-compressed-end", low)]
    return ends if abs(high) >= abs(low) else ends[::-1]


def _anystructure_load_factor(all_structure: Any, name: str) -> float:
    """Return an AllStructure load factor, 1.0 when it is missing.

    One that is not a finite number gives NaN, and the panel is refused.
    """

    try:
        value = getattr(all_structure, name)
    except Exception:
        return 1.0
    if value is None:
        return 1.0
    parsed = _optional_float(value)
    return parsed if parsed is not None and math.isfinite(parsed) else math.nan


def _s3_pressure_side(overpressure_side: str | None) -> str:
    """Return the S3 ``pressure_side`` of an ``_overpressure_side`` setting.

    A missing or unknown setting means both sides, as in the RP-C201 path.
    """

    text = (overpressure_side or "").lower()
    return {"plate side": "plate", "plate": "plate", "stiffener side": "stiffener", "stiffener": "stiffener"}.get(
        text, "both"
    )


def _anystructure_overpressure_side(all_structure: Any) -> str | None:
    try:
        value = getattr(all_structure, "_overpressure_side")
    except Exception:
        return None
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def anystructure_solver_config(calc_object: Any, config: S3SolverConfig | None = None) -> S3SolverConfig:
    """Return the config with the sniped stress convention set on the structure, if any."""

    config = config or S3SolverConfig()
    all_structure = calc_object[0] if isinstance(calc_object, (list, tuple)) else calc_object
    convention = getattr(
        getattr(all_structure, "Plate", None), "_puls_sniped_stress_convention", None
    )
    return config if convention is None else replace(config, sniped_stress_convention=convention)


def anystructure_adapter_diagnostics(calc_object: Any, lat_press: float = 0.0) -> dict[str, Any]:
    """Return the load-factor / pressure-side record of the ANYstructure adapter.

    The RP-C201 path multiplies every in-plane stress by ``_stress_load_factor``
    and the lateral pressure by ``_lat_load_factor``; the SemiAnalytical
    adapter applies the same factors.  The ``_overpressure_side`` setting is
    used for sniped stiffeners; continuous stiffeners and unstiffened plates
    give the same result for every side.
    """

    all_structure = calc_object[0] if isinstance(calc_object, (list, tuple)) else calc_object
    stress_factor = _anystructure_load_factor(all_structure, "_stress_load_factor")
    pressure_factor = _anystructure_load_factor(all_structure, "_lat_load_factor")
    pressure_side = _anystructure_overpressure_side(all_structure)
    unfactored_kpa = _anystructure_float(lat_press)
    notes = [
        "in-plane stresses are multiplied by the AllStructure stress load factor and the lateral "
        "pressure by the pressure load factor, as in the DNV-RP-C201 path",
        "the overpressure side (plate side, stiffener side or both sides) sets the sign of the pressure "
        "moment of sniped stiffeners; continuous stiffeners are checked for the support moment on the "
        "stiffener flange whatever the side",
    ]
    return {
        "stress_load_factor": stress_factor,
        "pressure_load_factor": pressure_factor,
        "unfactored_lateral_pressure_kpa": unfactored_kpa,
        "design_lateral_pressure_mpa": unfactored_kpa * pressure_factor / 1000.0,
        "overpressure_side": pressure_side,
        "pressure_side_modelled": _s3_pressure_side(pressure_side),
        "notes": notes,
    }


def anystructure_panel_inputs(
    calc_object: Any,
    lat_press: float = 0.0,
) -> list[tuple[str, S3PanelInput | U3PanelInput]]:
    """Return every S3/U3 input the ANYstructure adapters must solve.

    One labelled input is returned for U3 panels and for S3 panels with equal
    axial end stresses.  S3 panels with unequal axial end stresses return one
    input per end; the adapters report the envelope (maximum usage factor) of
    both solves.  An end without any in-plane stress is left out.
    """

    all_structure = calc_object[0] if isinstance(calc_object, (list, tuple)) else calc_object
    plate = getattr(all_structure, "Plate", None)
    stiffener = getattr(all_structure, "Stiffener", None)
    if plate is None:
        return []

    sp_or_up = str(plate.get_puls_sp_or_up()).strip().upper()
    stress_factor = _anystructure_load_factor(all_structure, "_stress_load_factor")
    pressure_factor = _anystructure_load_factor(all_structure, "_lat_load_factor")
    pressure_mpa = _anystructure_float(lat_press) * pressure_factor / 1000.0
    elastic_modulus = _anystructure_float(getattr(all_structure, "E", None), 210000.0e6) / 1.0e6
    poisson_ratio = _anystructure_float(getattr(all_structure, "v", None), 0.3)
    plate_corrosion = _anystructure_corrosion_addition_mm(plate, all_structure)

    if sp_or_up == "SP" and stiffener is not None:
        puls_boundary = stiffener.get_puls_boundary()
        in_plane_support = _anystructure_in_plane_support(puls_boundary)
        stiffener_corrosion = _anystructure_corrosion_addition_mm(stiffener, all_structure)
        panels: list[tuple[str, S3PanelInput | U3PanelInput]] = []
        axial_ends = (
            [("single", 0.0)]
            if in_plane_support == "Girder - trans"
            else _anystructure_axial_end_stresses(
                stiffener.sigma_x1 * stress_factor,
                stiffener.sigma_x2 * stress_factor,
            )
        )
        if len(axial_ends) > 1 and not any(
            (stiffener.sigma_y1, stiffener.sigma_y2, stiffener.tau_xy)
        ):
            axial_ends = [end for end in axial_ends if end[1] != 0.0]
        for label, sigxd in axial_ends:
            panels.append(
                (
                    label,
                    S3PanelInput(
                        length=stiffener.span * 1000.0,
                        stiffener_spacing=stiffener.spacing,
                        plate_thickness=stiffener.t,
                        stiffener_type=_anystructure_stiffener_type(stiffener.get_stiffener_type()),
                        stiffener_boundary=_anystructure_stiffener_boundary(stiffener.get_puls_stf_end()),
                        stiffener_height=stiffener.hw,
                        web_thickness=stiffener.tw,
                        flange_width=stiffener.b,
                        flange_thickness=stiffener.tf,
                        yield_stress_plate=stiffener.mat_yield / 1.0e6,
                        yield_stress_stiffener=stiffener.mat_yield / 1.0e6,
                        axial_stress=0.0 if in_plane_support == "Girder - trans" else sigxd,
                        transverse_stress_1=(
                            0.0
                            if in_plane_support == "Girder - long"
                            else stiffener.sigma_y1 * stress_factor
                        ),
                        transverse_stress_2=(
                            0.0
                            if in_plane_support == "Girder - long"
                            else stiffener.sigma_y2 * stress_factor
                        ),
                        shear_stress=stiffener.tau_xy * stress_factor,
                        pressure=pressure_mpa,
                        in_plane_support=in_plane_support,
                        elastic_modulus=elastic_modulus,
                        poisson_ratio=poisson_ratio,
                        plate_corrosion_addition=plate_corrosion,
                        web_corrosion_addition=stiffener_corrosion,
                        flange_corrosion_addition=stiffener_corrosion,
                        pressure_side=_s3_pressure_side(_anystructure_overpressure_side(all_structure)),
                    ),
                )
            )
        return panels

    up_boundary = plate.get_puls_up_boundary() if hasattr(plate, "get_puls_up_boundary") else "SSSS"
    rotational_1, rotational_2 = _anystructure_rotational_supports(up_boundary)
    puls_boundary = plate.get_puls_boundary() if hasattr(plate, "get_puls_boundary") else "GL"
    in_plane_support = _anystructure_in_plane_support(puls_boundary)
    return [
        (
            "single",
            U3PanelInput(
                length=plate.span * 1000.0,
                width=plate.spacing,
                plate_thickness=plate.t,
                yield_stress_plate=plate.mat_yield / 1.0e6,
                axial_stress_1=0.0 if in_plane_support == "Girder - trans" else plate.sigma_x1 * stress_factor,
                axial_stress_2=0.0 if in_plane_support == "Girder - trans" else plate.sigma_x2 * stress_factor,
                transverse_stress_1=0.0 if in_plane_support == "Girder - long" else plate.sigma_y1 * stress_factor,
                transverse_stress_2=0.0 if in_plane_support == "Girder - long" else plate.sigma_y2 * stress_factor,
                shear_stress=plate.tau_xy * stress_factor,
                pressure=pressure_mpa,
                in_plane_support=in_plane_support,
                rotational_support_1=rotational_1,
                rotational_support_2=rotational_2,
                elastic_modulus=elastic_modulus,
                poisson_ratio=poisson_ratio,
                plate_corrosion_addition=plate_corrosion,
            ),
        )
    ]


def anystructure_panel_input(calc_object: Any, lat_press: float = 0.0) -> S3PanelInput | U3PanelInput | None:
    """Build an S3/U3 input from an ANYstructure AllStructure-like object.

    This is intentionally duck-typed so ANYstructure can call it without making
    this repository import ANYstructure.  The `lat_press` convention follows
    ANYstructure optimization: kPa in, MPa on the solver input surface.
    Dimensions are taken in mm (``CalcScantlings`` exposes spacing and
    scantlings in mm and the span in m).  The AllStructure stress and pressure
    load factors are applied.  For S3 panels with unequal axial end stresses
    this returns the first end; :func:`anystructure_panel_inputs` returns both
    ends, which the SemiAnalytical adapters solve.
    """

    panels = anystructure_panel_inputs(calc_object, lat_press)
    if not panels:
        return None
    return panels[0][1]


_CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}


def _solve_panel(panel: S3PanelInput | U3PanelInput, config: S3SolverConfig) -> S3Result:
    return solve_s3_panel(panel, config) if isinstance(panel, S3PanelInput) else solve_u3_panel(panel, config)


def _anystructure_envelope_result(
    solved_ends: Sequence[tuple[str, S3PanelInput | U3PanelInput, S3Result]],
) -> S3Result:
    """Combine the per-end solves of an S3 input with unequal ends into one result.

    A single solve is returned unchanged.  For two ends the reported usage
    factors are the maxima over the ends; the result is valid only when every
    end is valid (fail closed), and the confidence is the lowest of the ends.

    One exception: an end that does not collapse within ``max_load_factor`` is
    not a failed solve.  Its ultimate usage factor is below
    ``1 / max_load_factor``, so it is entered with that bound, and with its
    elastic buckling usage factor when that is larger.  At least one end must
    be solved.

    The ``buckling`` and ``buckling_strength`` diagnostics are taken from the
    end that governs the buckling usage factor; all other diagnostics come
    from the end that governs the ultimate usage factor.
    """

    if len(solved_ends) == 1:
        return solved_ends[0][2]

    bounded_ends = {
        label: 1.0 / max(float(result.diagnostics.get("max_load_factor") or 0.0), EPS)
        for label, _, result in solved_ends
        if not result.valid
        and result.invalid_reason == "no-collapse-within-load-range"
        and float(result.diagnostics.get("max_load_factor") or 0.0) > EPS
    }
    if len(bounded_ends) == len(solved_ends):
        bounded_ends = {}
    bounded_elastic = [
        1.0 / factor
        for label, _, result in solved_ends
        if label in bounded_ends
        and (factor := _optional_float((result.diagnostics.get("buckling") or {}).get("critical_factor")))
        and factor > EPS
    ]
    end_rows = [
        {
            "end": label,
            "axial_stress": getattr(panel, "axial_stress", None),
            "valid": result.valid,
            "invalid_reason": result.invalid_reason,
            "buckling_usage_factor": result.buckling_usage_factor,
            "ultimate_usage_factor": result.ultimate_usage_factor,
            "elastic_buckling_usage_factor": result.elastic_buckling_usage_factor,
            "usage_factor_bound": bounded_ends.get(label),
            "confidence": result.confidence,
        }
        for label, panel, result in solved_ends
    ]
    envelope_note = (
        "unequal axial end stresses: both ends are solved separately and the reported "
        "usage factors are the envelope (maximum) of both"
    )
    bound_notes = [
        f"{label} does not collapse within the load range: entered in the envelope with the "
        f"usage factor bound {bound:.4g} (1 / max_load_factor)"
        for label, bound in bounded_ends.items()
    ]
    usage_floor = max(bounded_ends.values(), default=0.0)
    solved_ends = [item for item in solved_ends if item[0] not in bounded_ends]
    invalid = [(label, result) for label, _, result in solved_ends if not result.valid]
    if invalid:
        label, result = invalid[0]
        diagnostics = dict(result.diagnostics)
        diagnostics["axial_stress_envelope"] = {
            "ends": end_rows,
            "invalid_end": label,
            "note": envelope_note,
        }
        return S3Result(
            buckling_usage_factor=None,
            ultimate_usage_factor=None,
            valid=False,
            elastic_buckling_usage_factor=None,
            invalid_reason=result.invalid_reason,
            diagnostics=diagnostics,
            covered_domain_notes=list(result.covered_domain_notes) + [envelope_note],
            confidence="low",
            confidence_reasons=[f"{label}:{reason}" for reason in result.confidence_reasons]
            or [f"{label}:invalid:{result.invalid_reason}"],
        )

    def governing(key: str) -> tuple[str, S3Result]:
        label, _, result = max(
            solved_ends,
            key=lambda item: float(getattr(item[2], key) or 0.0),
        )
        return label, result

    buckling_end, buckling_result = governing("buckling_usage_factor")
    ultimate_end, ultimate_result = governing("ultimate_usage_factor")
    elastic_values = [
        float(result.elastic_buckling_usage_factor)
        for _, _, result in solved_ends
        if result.elastic_buckling_usage_factor is not None
    ] + bounded_elastic
    confidence = min(
        (result.confidence for _, _, result in solved_ends),
        key=lambda value: _CONFIDENCE_RANK.get(value, 0),
    )
    confidence_reasons: list[str] = ["axial-stress-envelope:unequal-ends"]
    for label, _, result in solved_ends:
        confidence_reasons.extend(f"{label}:{reason}" for reason in result.confidence_reasons)
    diagnostics = dict(ultimate_result.diagnostics)
    for key in ("buckling", "buckling_strength"):
        if key in buckling_result.diagnostics:
            diagnostics[key] = buckling_result.diagnostics[key]
    diagnostics["axial_stress_envelope"] = {
        "ends": end_rows,
        "governing_buckling_end": buckling_end,
        "governing_ultimate_end": ultimate_end,
        "diagnostics_end": {
            "buckling": buckling_end,
            "buckling_strength": buckling_end,
            "other": ultimate_end,
        },
        "note": envelope_note,
        "bound_notes": bound_notes,
    }
    return S3Result(
        buckling_usage_factor=max(
            [float(buckling_result.buckling_usage_factor), usage_floor] + bounded_elastic
        ),
        ultimate_usage_factor=max(float(ultimate_result.ultimate_usage_factor), usage_floor),
        valid=True,
        elastic_buckling_usage_factor=max(elastic_values) if elastic_values else None,
        invalid_reason=None,
        diagnostics=diagnostics,
        covered_domain_notes=list(ultimate_result.covered_domain_notes) + [envelope_note] + bound_notes,
        confidence=confidence,
        confidence_reasons=confidence_reasons,
    )


def solve_anystructure_panel(
    calc_object: Any,
    lat_press: float = 0.0,
    config: S3SolverConfig | None = None,
) -> dict[str, Any]:
    """Return an ANYstructure-friendly SemiAnalytical result dictionary.

    S3 panels with unequal axial end stresses are solved at both ends and
    the envelope is reported (see :func:`anystructure_panel_inputs`).
    """

    config = anystructure_solver_config(calc_object, config)
    all_structure = calc_object[0] if isinstance(calc_object, (list, tuple)) else calc_object
    material_factor = _anystructure_material_factor(all_structure)
    acceptance_limit = None if material_factor is None else 1.0 / material_factor
    panels = anystructure_panel_inputs(calc_object, lat_press)
    panel = panels[0][1] if panels else None
    if panel is None:
        return {
            "panel_family": None,
            "buckling_usage_factor": None,
            "ultimate_usage_factor": None,
            "material_factor": material_factor,
            "acceptance_limit": acceptance_limit,
            "valid": False,
            "available": False,
            "valid_prediction": 0,
            "valid_label": "SemiAnalytical S3/U3 unsupported or invalid",
            "invalid_reason": "unsupported-anystructure-input",
            "confidence": "low",
            "confidence_reasons": ["unsupported-anystructure-input"],
            "diagnostics": {},
        }

    panel_family = "S3" if isinstance(panel, S3PanelInput) else "U3"
    solved = _anystructure_envelope_result(
        [(label, end_panel, _solve_panel(end_panel, config)) for label, end_panel in panels]
    )
    solved.diagnostics = {
        **solved.diagnostics,
        "anystructure_adapter": anystructure_adapter_diagnostics(calc_object, lat_press),
    }
    csr_requirement = _anystructure_csr_requirement(panel)
    valid_prediction = (
        solved.valid
        and solved.buckling_usage_factor is not None
        and solved.ultimate_usage_factor is not None
    )
    valid_label = (
        f"valid SemiAnalytical {panel_family} UF predicted ({solved.confidence} confidence)"
        if valid_prediction
        else f"SemiAnalytical {panel_family} unsupported or invalid"
    )
    return {
        "panel_family": panel_family,
        "buckling_usage_factor": solved.buckling_usage_factor,
        "ultimate_usage_factor": solved.ultimate_usage_factor,
        "elastic_buckling_usage_factor": solved.elastic_buckling_usage_factor,
        "material_factor": material_factor,
        "acceptance_limit": acceptance_limit,
        "valid": solved.valid,
        "available": bool(valid_prediction),
        "valid_prediction": 1 if valid_prediction else 0,
        "valid_label": valid_label,
        "invalid_reason": solved.invalid_reason,
        "confidence": solved.confidence,
        "confidence_reasons": list(solved.confidence_reasons),
        "csr_requirement": csr_requirement,
        "csr_vector": csr_requirement["csr_vector"],
        "csr_color": "green" if csr_requirement["within_csr_proportions"] else "red",
        "diagnostics": solved.diagnostics,
        "result": solved.to_dict(),
    }


def predict_anystructure_csr_requirement(
    calc_object: Any,
    lat_press: float = 0.0,
) -> tuple[list[float | int], str, dict[str, Any]]:
    """Return equation-based CSR flags for ANYstructure without running ML."""

    panel = anystructure_panel_input(calc_object, lat_press)
    if panel is None:
        diagnostics = {
            "within_csr_proportions": False,
            "csr_vector": [0, 0, 0, 0],
            "failed": ["unsupported-anystructure-input"],
            "unknown": [],
        }
        return [0, 0, 0, 0], "red", diagnostics
    diagnostics = _anystructure_csr_requirement(panel)
    color = "green" if diagnostics["within_csr_proportions"] else "red"
    return list(diagnostics["csr_vector"]), color, diagnostics


def _anystructure_fast_solver_config(config: S3SolverConfig | None) -> S3SolverConfig:
    base = config or S3SolverConfig()
    return replace(
        base,
        check_mode_convergence=False,
        include_solver_diagnostics=False,
    )


def _predict_anystructure_uf_core(
    calc_object: Any,
    lat_press: float,
    config: S3SolverConfig | None,
    selected_method: Any = None,
    default_acceptance: float = 0.87,
    cache: MutableMapping[Any, np.ndarray] | None = None,
) -> tuple[float, float, float, float | None]:
    all_structure = calc_object[0] if isinstance(calc_object, (list, tuple)) else calc_object
    material_factor = _anystructure_material_factor(all_structure)
    fallback_acceptance = _optional_float(default_acceptance)
    if fallback_acceptance is None:
        fallback_acceptance = 0.87
    acceptance_limit = fallback_acceptance if material_factor is None else 1.0 / material_factor
    panels = anystructure_panel_inputs(calc_object, lat_press)
    if not panels:
        return float("inf"), float("inf"), 0.0, acceptance_limit
    panel = panels[0][1]

    fast_config = _anystructure_fast_solver_config(anystructure_solver_config(calc_object, config))
    method = _selected_anystructure_method(calc_object, selected_method)
    cache_key = None
    if cache is not None:
        cache_key = tuple(
            _anystructure_optimization_cache_key(
                end_panel,
                method,
                acceptance_limit,
                fast_config,
            )
            for _, end_panel in panels
        )
        cached = cache.get(cache_key)
        if cached is not None:
            return float(cached[0]), float(cached[1]), float(cached[2]), float(cached[3])

    if method == "buckling" and isinstance(panel, S3PanelInput):
        # One-way filter on the first (single or most stressed) input: the
        # envelope buckling usage can only be larger, so a rejection holds.
        prefilter = _s3_buckling_early_reject_vector(
            panel,
            fast_config,
            acceptance_limit,
        )
        if prefilter is not None:
            if cache is not None and cache_key is not None:
                cache[cache_key] = prefilter.copy()
            return (
                float(prefilter[0]),
                float(prefilter[1]),
                float(prefilter[2]),
                float(prefilter[3]),
            )

    solved = _anystructure_envelope_result(
        [(label, end_panel, _solve_panel(end_panel, fast_config)) for label, end_panel in panels]
    )
    usage = _usage_factors(solved)
    if (
        usage is not None
        and 0.0 < acceptance_limit < 1.0
        and min(usage) <= acceptance_limit
        and any(end_panel.pressure > 0.0 for _, end_panel in panels)
    ):
        usage = _design_yield_usage(panels, fast_config, acceptance_limit, usage)
    vector = np.array(
        [float("inf"), float("inf"), 0.0, float(acceptance_limit)]
        if usage is None
        else [*usage, 1.0, float(acceptance_limit)],
        dtype=float,
    )
    if cache is not None and cache_key is not None:
        cache[cache_key] = vector.copy()
    return float(vector[0]), float(vector[1]), float(vector[2]), acceptance_limit


def _usage_factors(solved: S3Result) -> tuple[float, float] | None:
    if not solved.valid or solved.buckling_usage_factor is None or solved.ultimate_usage_factor is None:
        return None
    return float(solved.buckling_usage_factor), float(solved.ultimate_usage_factor)


def _design_yield_usage(
    panels: Sequence[tuple[str, S3PanelInput | U3PanelInput]],
    config: S3SolverConfig,
    acceptance_limit: float,
    usage: tuple[float, float],
) -> tuple[float, float] | None:
    """Return usage factors that may be compared with ``acceptance_limit`` = 1 / gamma_M under pressure.

    The solver scales the in-plane stresses and holds the lateral pressure.
    ``UF gamma_M <= 1`` is therefore the design check only without pressure.
    With pressure the design usage factor is solved with ``fy / gamma_M``;
    divided by gamma_M it is on the scale of the other one, and the larger
    of both counts.  None (refused) when that panel cannot be solved.

    The yield stress does not act on tripping, which the pressure also
    drives.  There the stiffness is divided by gamma_M, which is the same as
    ``gamma_M`` times the pressure and a factor of at least gamma_M on the
    other stresses.
    """

    solved_ends = []
    for label, panel in panels:
        yields = {
            name: getattr(panel, name) * acceptance_limit
            for name in ("yield_stress_plate", "yield_stress_stiffener")
            if hasattr(panel, name)
        }
        panel = replace(panel, **yields)
        solved_ends.append((label, panel, _solve_panel(panel, config)))
    design = _usage_factors(_anystructure_envelope_result(solved_ends))
    if design is None:
        return None
    tripping = _largest_ratio(
        0.0, *(_design_tripping_usage(panel, config, acceptance_limit) for _, panel in panels if isinstance(panel, S3PanelInput))
    )
    if not all(0.0 <= value < math.inf for value in (*design, tripping)):
        return None
    return (
        max(usage[0], design[0] * acceptance_limit, tripping),
        max(usage[1], design[1] * acceptance_limit, tripping),
    )


def _design_tripping_usage(panel: S3PanelInput, config: S3SolverConfig, acceptance_limit: float) -> float:
    """Return the usage factor of tripping with the lateral pressure divided by ``acceptance_limit``."""

    panel = replace(panel, pressure=panel.pressure / acceptance_limit)
    loaded = {panel, _ultimate_load_panel(panel, build_section_properties(panel), config)[0]}
    candidates = [_stiffener_torsional_buckling(item, config) for item in loaded]
    return _largest_ratio(0.0, *(1.0 / item["factor"] for item in candidates if item is not None))


def predict_anystructure_uf(
    calc_object: Any,
    lat_press: float = 0.0,
    config: S3SolverConfig | None = None,
    selected_method: Any = None,
    cache: MutableMapping[Any, np.ndarray] | None = None,
) -> np.ndarray:
    """Return legacy ANYstructure vector [buckling UF, ultimate UF, valid].

    The factors are returned without the material factor: ANYstructure compares
    them with a separate acceptance limit, 1 / material factor.  With lateral
    pressure they are raised to the value for which that comparison is right,
    see :func:`_design_yield_usage`.
    """

    buckling, ultimate, valid, _ = _predict_anystructure_uf_core(
        calc_object,
        lat_press,
        config,
        selected_method=selected_method,
        cache=cache,
    )
    return np.array([buckling, ultimate, valid], dtype=float)


def predict_anystructure_uf_with_acceptance(
    calc_object: Any,
    lat_press: float = 0.0,
    config: S3SolverConfig | None = None,
    default_acceptance: float = 0.87,
    selected_method: Any = None,
    cache: MutableMapping[Any, np.ndarray] | None = None,
) -> np.ndarray:
    """Return [buckling UF, ultimate UF, valid, acceptance limit] for ANYstructure.

    A candidate is accepted when its usage factor is not above the limit, also
    with lateral pressure (:func:`_design_yield_usage`).  A candidate rejected
    with the nominal yield stress keeps that value.

    The vector has no place for the confidence: a candidate with low confidence
    (pressure above the measured range, wider than long, very slender) looks like
    any other.  Solve the chosen panel to read ``confidence_reasons``.
    """

    buckling, ultimate, valid, acceptance = _predict_anystructure_uf_core(
        calc_object,
        lat_press,
        config,
        selected_method=selected_method,
        default_acceptance=default_acceptance,
        cache=cache,
    )
    vector = np.array([float("inf"), float("inf"), 0.0, acceptance], dtype=float)
    if valid:
        vector[0] = buckling
        vector[1] = ultimate
        vector[2] = valid
    return vector


def predict_anystructure_uf_batch(
    items: Iterable[Any],
    config: S3SolverConfig | None = None,
    default_acceptance: float = 0.87,
    selected_method: Any = None,
    cache: MutableMapping[Any, np.ndarray] | None = None,
) -> np.ndarray:
    """Return optimization vectors for multiple ANYstructure candidates.

    Each item may be `(calc_object, lat_press)` or the optimization tuple
    `(calc_object, x, lat_press)`.  The returned columns are
    `[buckling_uf, ultimate_uf, valid_prediction, acceptance]`.
    """

    rows = list(items)
    result = np.full((len(rows), 4), float("inf"), dtype=float)
    fallback_acceptance = _optional_float(default_acceptance)
    if fallback_acceptance is None:
        fallback_acceptance = 0.87
    result[:, 2] = 0.0
    result[:, 3] = float(fallback_acceptance)
    local_cache: MutableMapping[Any, np.ndarray] = {} if cache is None else cache
    predictor = predict_anystructure_uf_with_acceptance
    for index, item in enumerate(rows):
        try:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                calc_object = item[0]
                lat_press = item[2]
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                calc_object = item[0]
                lat_press = item[1]
            else:
                calc_object = item
                lat_press = 0.0
            result[index] = predictor(
                calc_object,
                lat_press,
                config=config,
                default_acceptance=fallback_acceptance,
                selected_method=selected_method,
                cache=local_cache,
            )
        except Exception:
            result[index, 2] = 0.0
            result[index, 3] = float(fallback_acceptance)
    return result


def _hashable_float(value: Any, digits: int = 9) -> float | str:
    parsed = _optional_float(value)
    if parsed is None:
        return str(value)
    if not math.isfinite(parsed):
        return str(parsed)
    return round(parsed, digits)


def _anystructure_optimization_cache_key(
    panel: S3PanelInput | U3PanelInput,
    selected_method: str,
    acceptance_limit: float,
    config: S3SolverConfig,
) -> tuple[Any, ...]:
    return (
        type(panel).__name__,
        tuple(
            (name, _hashable_float(value) if isinstance(value, (int, float)) else str(value))
            for name, value in panel.__dict__.items()
        ),
        selected_method,
        _hashable_float(acceptance_limit),
        # The whole configuration: a caller may use one cache for different settings.
        config,
    )


def _s3_buckling_early_reject_vector(
    panel: S3PanelInput,
    config: S3SolverConfig,
    acceptance_limit: float,
) -> np.ndarray | None:
    """Return an optimization rejection vector when elastic buckling already fails.

    This is intentionally a one-way filter.  It never accepts a candidate and it
    never changes public solver results; it only skips continuation for
    buckling-method optimization candidates whose elastic buckling envelope is
    already above the PULS acceptance limit.
    """

    validation_reasons = collect_s3_validation_reasons(panel, config)
    if validation_reasons:
        return np.array([float("inf"), float("inf"), 0.0, float(acceptance_limit)], dtype=float)
    if not _has_variable_load(panel):
        return np.array([float("inf"), float("inf"), 0.0, float(acceptance_limit)], dtype=float)

    section = build_section_properties(panel)
    stiffener_section, _ = build_effective_stiffener_section(panel, config)
    modes = build_ritz_modes(panel, section, config)
    runtime = _build_ritz_runtime(panel, modes, config)
    amplitudes, pressure_converged, _ = _solve_stable_equilibrium(
        panel,
        modes,
        0.0,
        [0.0 for _ in modes],
        config,
        runtime,
    )
    if not pressure_converged:
        return np.array([float("inf"), float("inf"), 0.0, float(acceptance_limit)], dtype=float)

    pressure_yield = yield_utilization(
        panel,
        section,
        stiffener_section,
        modes,
        amplitudes,
        0.0,
        config,
        runtime=runtime,
    )
    if (
        not panel.pressure <= s3_pressure_capacity_limits(panel, section)["minimum"]
        or not pressure_yield["max"] < config.pressure_yield_limit
    ):
        return np.array([float("inf"), float("inf"), 0.0, float(acceptance_limit)], dtype=float)

    buckling = elastic_buckling_factors(panel, section, modes, config, stiffener_section)
    buckling_factor = buckling["critical_factor"]
    if buckling_factor is None or buckling_factor <= EPS:
        return None
    elastic_usage = 1.0 / max(float(buckling_factor), EPS)
    if elastic_usage >= float(acceptance_limit):
        return np.array([elastic_usage, float("inf"), 1.0, float(acceptance_limit)], dtype=float)
    return None


def dnv_rp_c201_plate_buckling_coefficient(psi: float) -> float | None:
    """Return k_sigma(psi) of DNV-RP-C201 (Oct 2010) Sec 6.6 for an internal plate.

    ``psi = sigma_2 / sigma_1`` with sigma_1 the larger compressive edge
    stress.  The standard covers -2 <= psi <= 1; ``None`` outside.
    """

    if 0.0 <= psi <= 1.0:
        return 8.2 / (1.05 + psi)
    if -1.0 <= psi < 0.0:
        return 7.81 - 6.29 * psi + 9.78 * psi * psi
    if -2.0 <= psi < -1.0:
        return 5.98 * (1.0 - psi) ** 2
    return None


def _uniform_compression_plate_coefficient(loaded_length: float, width: float) -> float:
    """Return the classical SS plate coefficient k = min_m (m b / a + a / (m b))^2."""

    alpha = loaded_length / max(width, EPS)
    if not math.isfinite(alpha) or alpha <= EPS:
        return 4.0
    lower = max(1, int(math.floor(alpha)))
    return min((m / alpha + alpha / m) ** 2 for m in (lower, lower + 1))


def _axial_edge_stresses(panel: S3PanelInput | U3PanelInput) -> tuple[float, float]:
    if isinstance(panel, U3PanelInput):
        return panel.axial_stress_1, panel.axial_stress_2
    return panel.axial_stress, panel.axial_stress


def _has_variable_load(panel: S3PanelInput | U3PanelInput) -> bool:
    """Return True when any proportional in-plane stress component is nonzero."""

    return any(
        abs(value) > EPS
        for value in (
            *_axial_edge_stresses(panel),
            panel.transverse_stress_1,
            panel.transverse_stress_2,
            panel.shear_stress,
        )
    )


def axial_buckling_driver(panel: S3PanelInput | U3PanelInput) -> dict[str, Any]:
    """Return the longitudinal compression that drives elastic plate buckling.

    S3 carries one uniform axial stress.  For U3 sigma_x varies linearly across
    the plate width (``axial_stress_1`` at y = 0, ``axial_stress_2`` at
    y = width).  The elastic analysis keeps a uniform geometric stress, so a
    gradient enters as the equivalent uniform compression of DNV-RP-C201
    Sec 6.6: sigma_x,eq = 4 sigma_1 / k_sigma(psi), which gives the RP-C201
    critical stress k_sigma(psi) pi^2 D / (b^2 t) in the k = 4 basis of a long
    plate.

    The Ritz plate factor carries the uniform-compression aspect-ratio
    coefficient k(a/b) = min_m (m b/a + a/(m b))^2 >= 4.  That coefficient is
    exact for uniform compression but not for gradients: against an exact Ritz
    solution with the linear distribution, 4 sigma_1 / k_sigma(psi) alone is
    up to 12 % unconservative at a/b = sqrt(2) (psi = -1) and 46-108 % for
    plates wider than long (a/b <= 0.5, psi <= -1).  The equivalent stress is
    therefore multiplied by g = 1 + (k(a/b) / 4 - 1) min(1, (1 - psi) / 2):
    (1 - psi) / 2 is the in-plane bending share of the edge stress, so the
    uniform part keeps the aspect-ratio coefficient and the bending part does
    not.  g = 1 at psi = 1 (uniform compression exact) and for integer
    a/b >= 1, g = k(a/b) / 4 for psi <= -1 (the RP-C201 long-plate critical
    stress k_sigma(psi) sigma_E), it is continuous in psi and never makes the
    result less conservative than 4 sigma_1 / k_sigma(psi).  Against the exact
    Ritz solution the result stays within the accuracy of the RP-C201
    k_sigma fit (<= +0.6 % for 0.4 <= a/b <= 5, -2 <= psi <= 1).

    Psi below -2 is outside RP-C201 Sec 6.6; k_sigma(-2) is used there, a
    conservative lower bound because k_sigma grows as psi decreases.
    Both edges in tension give no buckling driver (stress 0).
    """

    first, second = _axial_edge_stresses(panel)
    sigma_1 = max(first, second)
    sigma_2 = min(first, second)
    summary: dict[str, Any] = {
        "edge_stresses": [first, second],
        "sigma_1": sigma_1,
        "psi": None,
        "k_sigma": None,
        "aspect_ratio_correction": 1.0,
        "stress": 0.0,
        "valid": True,
        "basis": "uniform",
    }
    if sigma_1 <= EPS:
        summary["basis"] = "no-compression"
        return summary
    if abs(sigma_1 - sigma_2) <= 1.0e-12 * max(abs(sigma_1), 1.0):
        summary.update({"psi": 1.0, "k_sigma": 4.0, "stress": sigma_1})
        return summary
    psi = sigma_2 / sigma_1
    k_sigma = dnv_rp_c201_plate_buckling_coefficient(psi)
    summary["psi"] = psi
    basis = "dnv-rp-c201-6.6-equivalent-uniform"
    if k_sigma is None:
        # psi < -2 is outside RP-C201 Sec 6.6. k_sigma increases as psi decreases (the compressed part of
        # the width shrinks), so k_sigma(-2) is a conservative lower bound for the buckling driver; the
        # tensile edge still enters the yield checks with its full value.
        k_sigma = dnv_rp_c201_plate_buckling_coefficient(-2.0)
        basis = "dnv-rp-c201-6.6-equivalent-uniform, psi < -2 bounded by k_sigma(-2) (conservative)"
    k_uniform = _uniform_compression_plate_coefficient(panel.length, panel.width)
    correction = 1.0 + (k_uniform / 4.0 - 1.0) * min(1.0, 0.5 * (1.0 - psi))
    summary.update(
        {
            "k_sigma": k_sigma,
            "uniform_compression_coefficient": k_uniform,
            "aspect_ratio_correction": correction,
            "stress": 4.0 * sigma_1 / k_sigma * correction,
            "basis": basis,
        }
    )
    return summary


def transverse_buckling_driver(panel: S3PanelInput | U3PanelInput) -> dict[str, Any]:
    """Return the transverse compression that drives elastic buckling.

    sigma_y varies linearly along the length (``transverse_stress_1`` at
    x = 0, ``transverse_stress_2`` at x = length).  DNV-RP-C201 Sec 6.8: use
    the stress at l1 = min(0.25 l, 0.5 s) from the most stressed end, but not
    less than 0.75 of the maximum.  Here l is the panel length and s the
    plate width (stiffener spacing for S3).  Both ends in tension give no
    driver.
    """

    first, second = panel.transverse_stress_1, panel.transverse_stress_2
    sigma_max = max(first, second)
    sigma_min = min(first, second)
    summary: dict[str, Any] = {
        "end_stresses": [first, second],
        "sigma_max": sigma_max,
        "l1": None,
        "stress_at_l1": None,
        "stress": 0.0,
        "basis": "uniform",
    }
    if sigma_max <= EPS:
        summary["basis"] = "no-compression"
        return summary
    if abs(sigma_max - sigma_min) <= 1.0e-12 * max(abs(sigma_max), 1.0):
        summary["stress"] = sigma_max
        return summary
    length = max(panel.length, EPS)
    l1 = min(0.25 * length, 0.5 * panel.width)
    stress_at_l1 = sigma_max + (sigma_min - sigma_max) * l1 / length
    summary.update(
        {
            "l1": l1,
            "stress_at_l1": stress_at_l1,
            "stress": max(stress_at_l1, 0.75 * sigma_max),
            "basis": "dnv-rp-c201-6.8",
        }
    )
    return summary


def normalized_load_components(panel: S3PanelInput | U3PanelInput) -> dict[str, Any]:
    """Return stress resultants and destabilizing load components.

    Positive values in the `compression_*` fields are compression resultants
    per unit length, built from the buckling drivers of
    :func:`axial_buckling_driver` and :func:`transverse_buckling_driver`.
    Negative normal stresses still enter the yield checks with their signed
    (linearly varying) values, but are not treated as elastic buckling
    drivers.  The ``signed_*`` normal stresses are edge means (diagnostics).
    """

    plate_t = panel.plate_thickness
    axial = axial_buckling_driver(panel)
    transverse = transverse_buckling_driver(panel)
    axial_stress = float(axial["stress"] or 0.0)
    transverse_stress = float(transverse["stress"] or 0.0)
    return {
        "signed_axial_stress": panel.axial_stress,
        "signed_transverse_stress": panel.mean_transverse_stress,
        "signed_shear_stress": panel.shear_stress,
        "buckling_axial_stress": axial_stress,
        "buckling_transverse_stress": transverse_stress,
        "compression_nx": max(axial_stress, 0.0) * plate_t,
        "compression_ny": max(transverse_stress, 0.0) * plate_t,
        "shear_nxy": abs(panel.shear_stress) * plate_t,
        "pressure": max(panel.pressure, 0.0),
        "axial_driver": axial,
        "transverse_driver": transverse,
    }


def build_section_properties(
    panel: S3PanelInput,
    attached_plate_width: float | None = None,
    stiffener_web_thickness: float | None = None,
) -> S3SectionProperties:
    """Return strip section properties about the plate/stiffener axis."""

    plate_t = panel.plate_thickness
    web_h = panel.stiffener_height
    web_thickness = panel.web_thickness if stiffener_web_thickness is None else stiffener_web_thickness
    plate_width = panel.width if attached_plate_width is None else min(attached_plate_width, panel.width)
    rectangles = [
        _Rectangle(
            area=max(plate_width, EPS) * plate_t,
            centroid=0.0,
            height=plate_t,
        ),
        _Rectangle(
            area=web_h * max(web_thickness, EPS),
            centroid=0.5 * plate_t + 0.5 * web_h,
            height=web_h,
        ),
    ]

    if panel.stiffener_type != "Flatbar" and panel.flange_width > 0.0 and panel.flange_thickness > 0.0:
        rectangles.append(
            _Rectangle(
                area=panel.flange_width * panel.flange_thickness,
                centroid=0.5 * plate_t + web_h + 0.5 * panel.flange_thickness,
                height=panel.flange_thickness,
            )
        )

    total_area = sum(rectangle.area for rectangle in rectangles)
    centroid = sum(rectangle.area * rectangle.centroid for rectangle in rectangles) / max(total_area, EPS)
    inertia = sum(
        rectangle.local_inertia_x + rectangle.area * (rectangle.centroid - centroid) ** 2
        for rectangle in rectangles
    )

    top_coordinate = max(
        0.5 * plate_t,
        0.5 * plate_t + web_h,
        0.5 * plate_t + web_h + max(panel.flange_thickness, 0.0),
    )
    bottom_coordinate = -0.5 * plate_t
    plate_area = rectangles[0].area
    return S3SectionProperties(
        area=total_area,
        centroid_from_plate_midplane=centroid,
        inertia_x=inertia,
        top_distance=max(top_coordinate - centroid, EPS),
        bottom_distance=max(centroid - bottom_coordinate, EPS),
        plate_area=plate_area,
        stiffener_area=max(total_area - plate_area, 0.0),
    )


def effective_stiffener_plate_width(panel: S3PanelInput) -> dict[str, float]:
    """Return the shear-lag effective width used by stiffener checks.

    IACS S35 and the matching DNV stiffener text reduce attached plating by an
    effective-width coefficient based on stiffener effective length.  The S3 CSV
    surface has a regular strip width but not separate plate reduction factors
    for the two sides of a stiffener, so this helper applies the length-based
    coefficient only and records that width in diagnostics.
    """

    effective_length = (
        panel.length / math.sqrt(3.0)
        if panel.stiffener_boundary == "Cont"
        else panel.length
    )
    length_ratio = effective_length / max(panel.width, EPS)
    if length_ratio >= 1.0:
        # IACS/CSR shear-lag coefficient 1.12 / (1 + 1.75 (l_eff / s)^-1.6):
        # it rises towards 1 for long stiffeners.
        coefficient = 1.12 / (1.0 + 1.75 * length_ratio**-1.6)
        coefficient = min(coefficient, 1.0)
    else:
        coefficient = 0.407 * length_ratio
    coefficient = min(1.0, max(coefficient, EPS))
    return {
        "width": coefficient * panel.width,
        "coefficient": coefficient,
        "effective_length": effective_length,
        "length_ratio": length_ratio,
    }


def effective_flatbar_web_thickness(
    panel: S3PanelInput,
    attached_plate_width: float,
) -> dict[str, float]:
    """Return the effective flat-bar web thickness for stiffener checks."""

    if panel.stiffener_type != "Flatbar":
        return {
            "gross_thickness": panel.web_thickness,
            "effective_thickness": panel.web_thickness,
            "reduction_factor": 1.0,
            "attached_plate_width": attached_plate_width,
        }

    width_ratio = min(max(attached_plate_width / max(panel.width, EPS), 0.0), 1.0)
    reduction_factor = (
        1.0
        - 2.0
        * math.pi**2
        / 3.0
        * (panel.stiffener_height / max(panel.width, EPS)) ** 2
        * (1.0 - width_ratio)
    )
    reduction_factor = min(1.0, max(reduction_factor, EPS))
    return {
        "gross_thickness": panel.web_thickness,
        "effective_thickness": reduction_factor * panel.web_thickness,
        "reduction_factor": reduction_factor,
        "attached_plate_width": attached_plate_width,
    }


def build_effective_stiffener_section(
    panel: S3PanelInput,
    config: S3SolverConfig,
) -> tuple[S3SectionProperties, dict[str, Any]]:
    effective_width = effective_stiffener_plate_width(panel)
    attached_width = effective_width["width"] if config.use_effective_stiffener_width else panel.width
    flatbar_web = effective_flatbar_web_thickness(panel, attached_width)
    if not config.use_effective_stiffener_width:
        effective_width = {**effective_width, "applied_width": panel.width}
    else:
        effective_width = {**effective_width, "applied_width": attached_width}
    effective_width = {**effective_width, "flatbar_web_thickness": flatbar_web}
    return (
        build_section_properties(
            panel,
            attached_plate_width=attached_width,
            stiffener_web_thickness=flatbar_web["effective_thickness"],
        ),
        effective_width,
    )


def _plate_bending_rigidity(panel: S3PanelInput) -> float:
    return panel.elastic_modulus * panel.plate_thickness**3 / (
        12.0 * (1.0 - panel.poisson_ratio**2)
    )


def stiffener_torsion_constant(panel: S3PanelInput) -> float:
    """Return the St. Venant torsion constant I_t of the open stiffener profile.

    Thin-walled open section: I_t = (h_w t_w^3 + b_f t_f^3) / 3, the form
    implied by DNV-RP-C201 (7.32).  The flange is ignored for flat bars.
    """

    torsion_constant = panel.stiffener_height * panel.web_thickness**3 / 3.0
    if panel.stiffener_type != "Flatbar":
        torsion_constant += max(panel.flange_width, 0.0) * max(panel.flange_thickness, 0.0) ** 3 / 3.0
    return torsion_constant


def build_orthotropic_stiffness(
    panel: S3PanelInput,
    section: S3SectionProperties,
    family: str,
    config: S3SolverConfig | None = None,
) -> OrthotropicStiffness:
    """Build local-plate or distributed stiffened-strip stiffness terms.

    The local family is the isotropic plate (D11 = D22, H = D12 + 2 D66 = D,
    times the flanged restraint factor).  The global family is the plate with
    smeared open-section stiffeners along x: D11 = E I / s (stiffener with its
    attached plate), D22 = D, D12 = nu D and 2 D66 = (1 - nu) D + G I_t / (2 s),
    so that H = D + G I_t / (2 s) (the plate plus the St. Venant torsion of the
    stiffeners; the smeared twisting energy of a stiffener is G I_t w_xy^2 / (2 s)).
    """

    config = config or S3SolverConfig()
    plate_d = _plate_bending_rigidity(panel)
    nu = panel.poisson_ratio
    if family == "local":
        restraint_factor = (
            max(config.flanged_local_plate_restraint_factor, EPS)
            if panel.stiffener_type != "Flatbar"
            else 1.0
        )
        d11 = plate_d * restraint_factor
        d22 = plate_d * restraint_factor
        d12 = nu * d11
        d66 = 0.5 * (1.0 - nu) * d11
        membrane_thickness = panel.plate_thickness
    elif family == "global":
        d11 = max(panel.elastic_modulus * section.inertia_x / panel.width, plate_d)
        d22 = plate_d
        shear_modulus = panel.elastic_modulus / (2.0 * (1.0 + nu))
        d12 = nu * plate_d
        d66 = 0.5 * (1.0 - nu) * plate_d + shear_modulus * stiffener_torsion_constant(panel) / (4.0 * panel.width)
        membrane_thickness = max(section.area / panel.width, panel.plate_thickness)
    else:
        raise ValueError(f"Unknown stiffness family: {family}")

    return OrthotropicStiffness(
        d11=d11,
        d12=d12,
        d22=d22,
        d66=d66,
        membrane_thickness=membrane_thickness,
    )


def _with_longitudinal_stiffness_scale(
    stiffness: OrthotropicStiffness,
    scale: float,
) -> OrthotropicStiffness:
    """Scale the longitudinal bending stiffness D11 (local-global secant coupling).

    D12, D22 and D66 come from the plate and the stiffener torsion and do not
    depend on D11, so they are not scaled.
    """

    scale = max(scale, EPS)
    return OrthotropicStiffness(
        d11=stiffness.d11 * scale,
        d12=stiffness.d12,
        d22=stiffness.d22,
        d66=stiffness.d66,
        membrane_thickness=stiffness.membrane_thickness,
    )


def _support_model_notes(panel: S3PanelInput | U3PanelInput) -> list[str]:
    """Return notes for support settings that are accepted but not modelled."""

    notes: list[str] = []
    if panel.in_plane_support in {"Girder - long", "Girder - trans"}:
        notes.append(
            f"in-plane support '{panel.in_plane_support}' is not represented in the reduced "
            "mechanics: for the same stresses the result equals 'Integrated' (the ANYstructure "
            "adapter only removes the transverse stress for 'Girder - long' and the axial stress "
            "for 'Girder - trans')"
        )
    if isinstance(panel, U3PanelInput):
        clamped = [
            name
            for name, value in (
                ("x_edges", panel.rotational_support_1),
                ("y_edges", panel.rotational_support_2),
            )
            if value == CLAMPED_ROTATIONAL_SUPPORT
        ]
        if clamped:
            notes.append(
                "rotational support 'CL' ("
                + ", ".join(clamped)
                + ") is analysed as simply supported, which is conservative"
            )
    return notes


def _support_membrane_factor(panel: S3PanelInput) -> float:
    if panel.in_plane_support == "Integrated":
        return 1.0
    if panel.in_plane_support == "Girder - long":
        return 0.90
    if panel.in_plane_support == "Girder - trans":
        return 0.90
    return 1.0


def _load_family(panel: S3PanelInput | U3PanelInput) -> str:
    components = []
    axial_edges = _axial_edge_stresses(panel)
    transverse_ends = (panel.transverse_stress_1, panel.transverse_stress_2)
    if max(axial_edges) > EPS:
        components.append("axial-compression")
    elif min(axial_edges) < -EPS:
        components.append("axial-tension")
    if max(transverse_ends) > EPS:
        components.append("transverse-compression")
    elif min(transverse_ends) < -EPS:
        components.append("transverse-tension")
    if abs(panel.shear_stress) > EPS:
        components.append("shear")
    if panel.pressure > EPS:
        components.append("pressure")
    return "+".join(components) if components else "zero-variable-load"


def _limit_check(value: float | None, *, maximum: float | None = None, minimum: float | None = None) -> bool | None:
    if value is None:
        return None
    if maximum is not None and _exceeds(value, maximum):
        return False
    if minimum is not None and _exceeds(minimum, value):
        return False
    return True


def _csr_strength_scale(yield_stress: float) -> float:
    """Return the CSR slenderness scaling sqrt(235 / sigma_yd)."""

    if yield_stress <= EPS or not math.isfinite(yield_stress):
        return float("nan")
    return math.sqrt(235.0 / yield_stress)


def _csr_check_from_ratio(
    ratio: float | None,
    coefficient: float | None,
    yield_stress: float,
) -> tuple[bool | None, float | None]:
    if ratio is None or coefficient is None:
        return None, None
    scale = _csr_strength_scale(yield_stress)
    if not math.isfinite(scale):
        return None, None
    limit = coefficient * scale
    return ratio <= limit, limit


def _net_thickness(gross_thickness: float, corrosion_addition: float) -> float | None:
    if gross_thickness <= EPS:
        return None
    net = gross_thickness - max(corrosion_addition, 0.0)
    return net if net > EPS else None


def _csr_flange_outstand(panel: S3PanelInput) -> float | None:
    """Return the flange outstand breadth used by CSR Table 10.2.1.

    The S3 input surface stores one flange breadth.  T-bars are treated as
    symmetric, while angles are treated conservatively as one-sided outstands.
    Bulb and flat-bar profiles do not use the angle/T flange outstand check.
    """

    if panel.stiffener_type == "T-bar":
        return max(0.5 * (panel.flange_width - panel.web_thickness), 0.0)
    if panel.stiffener_type == "Angle":
        return max(panel.flange_width - 0.5 * panel.web_thickness, 0.0)
    return None


def calculate_csr_requirement(
    panel: S3PanelInput | U3PanelInput,
    *,
    plate_location: str = "hull_envelope_or_tank_boundary",
) -> dict[str, Any]:
    """Return equation-based CSR proportion diagnostics for SemiAnalytical use.

    This deliberately evaluates the prescriptive CSR proportion checks outside
    the PULS/SemiAnalytical usage-factor solver.  Lengths, spacing, stiffener
    depth, and flange breadth are gross/scantling dimensions.  Thickness checks
    use net thickness after the panel corrosion-addition fields are deducted.
    """

    plate_coefficient = CSR_PLATE_SLENDERNESS_COEFFICIENTS.get(plate_location)
    width = min(panel.length, panel.width) if isinstance(panel, U3PanelInput) else panel.width
    plate_net_thickness = _net_thickness(panel.plate_thickness, panel.plate_corrosion_addition)
    plate_slenderness = width / plate_net_thickness if plate_net_thickness is not None else None
    plate_ok, plate_limit = _csr_check_from_ratio(
        plate_slenderness,
        plate_coefficient,
        panel.yield_stress_plate,
    )
    checks: dict[str, bool | None] = {"plate_slenderness": plate_ok}
    values: dict[str, float | None] = {
        "plate_slenderness": plate_slenderness,
        "plate_slenderness_limit": plate_limit,
        "plate_gross_thickness": panel.plate_thickness,
        "plate_corrosion_addition": panel.plate_corrosion_addition,
        "plate_net_thickness": plate_net_thickness,
    }
    limits: dict[str, float | None] = {
        "plate_coefficient": plate_coefficient,
        "plate_yield_scale": (
            _csr_strength_scale(panel.yield_stress_plate)
            if panel.yield_stress_plate > EPS
            else None
        ),
    }
    csr_vector: list[float | int] = [
        1 if plate_ok is True else 0,
        float("inf"),
        float("inf"),
        float("inf"),
    ]
    notes = [
        "CSR Sec 10 proportion checks are diagnostic only and do not alter SemiAnalytical UF results",
        "gross breadth/depth dimensions are used with net thickness after deducting the corrosion addition",
    ]

    if isinstance(panel, S3PanelInput):
        web_coefficient = CSR_STIFFENER_WEB_COEFFICIENTS.get(panel.stiffener_type)
        web_net_thickness = _net_thickness(panel.web_thickness, panel.web_corrosion_addition)
        web_slenderness = (
            panel.stiffener_height / web_net_thickness
            if web_net_thickness is not None
            else None
        )
        web_ok, web_limit = _csr_check_from_ratio(
            web_slenderness,
            web_coefficient,
            panel.yield_stress_stiffener,
        )

        flange_outstand = _csr_flange_outstand(panel)
        flange_net_thickness = _net_thickness(
            panel.flange_thickness,
            panel.flange_corrosion_addition,
        )
        flange_slenderness = (
            flange_outstand / flange_net_thickness
            if flange_outstand is not None and flange_net_thickness is not None
            else None
        )
        flange_coefficient = (
            CSR_FLANGE_OUTSTAND_COEFFICIENT
            if panel.stiffener_type in {"T-bar", "Angle"}
            else None
        )
        flange_ok, flange_limit = _csr_check_from_ratio(
            flange_slenderness,
            flange_coefficient,
            panel.yield_stress_stiffener,
        )

        total_flange_ratio = None
        web_flange_ok = True
        if panel.stiffener_type in {"T-bar", "Angle"}:
            total_flange_ratio = panel.flange_width / max(panel.stiffener_height, EPS)
            web_flange_ok = total_flange_ratio >= CSR_MIN_TOTAL_FLANGE_WIDTH_TO_WEB_HEIGHT
        elif panel.stiffener_type in {"Flatbar", "L-bulb"}:
            flange_ok = True
        else:
            web_flange_ok = None

        checks.update(
            {
                "web_slenderness": web_ok,
                "web_flange_ratio": web_flange_ok,
                "flange_outstand_slenderness": flange_ok,
            }
        )
        values.update(
            {
                "web_slenderness": web_slenderness,
                "web_slenderness_limit": web_limit,
                "web_gross_thickness": panel.web_thickness,
                "web_corrosion_addition": panel.web_corrosion_addition,
                "web_net_thickness": web_net_thickness,
                "flange_outstand": flange_outstand,
                "flange_outstand_slenderness": flange_slenderness,
                "flange_outstand_slenderness_limit": flange_limit,
                "flange_gross_thickness": panel.flange_thickness,
                "flange_corrosion_addition": panel.flange_corrosion_addition,
                "flange_net_thickness": flange_net_thickness,
                "total_flange_width_to_web_height": total_flange_ratio,
                "min_total_flange_width_to_web_height": (
                    CSR_MIN_TOTAL_FLANGE_WIDTH_TO_WEB_HEIGHT
                    if panel.stiffener_type in {"T-bar", "Angle"}
                    else None
                ),
            }
        )
        limits.update(
            {
                "web_coefficient": web_coefficient,
                "flange_outstand_coefficient": flange_coefficient,
                "stiffener_yield_scale": (
                    _csr_strength_scale(panel.yield_stress_stiffener)
                    if panel.yield_stress_stiffener > EPS
                    else None
                ),
            }
        )
        csr_vector = [
            1 if plate_ok is True else 0,
            1 if web_ok is True else 0,
            1 if web_flange_ok is True else 0,
            1 if flange_ok is True else 0,
        ]
        if panel.stiffener_type == "L-bulb":
            notes.append("L-bulb flange/bulb geometry is represented by the CSR bulb web coefficient; flange checks are not applied")
        if panel.stiffener_type == "Flatbar":
            notes.append("Flatbar has no separate flange outstand or web/flange ratio check")

    failed = [name for name, passed in checks.items() if passed is False]
    unknown = [name for name, passed in checks.items() if passed is None]
    return {
        "source": CSR_RULE_REFERENCE["source"],
        "edition": CSR_RULE_REFERENCE["edition"],
        "panel_family": "S3" if isinstance(panel, S3PanelInput) else "U3",
        "basis": {
            "proportions": CSR_RULE_REFERENCE["proportions_clause"],
            "advanced_buckling": CSR_RULE_REFERENCE["advanced_buckling_clause"],
        },
        "plate_location": plate_location,
        "limits": limits,
        "values": values,
        "checks": checks,
        "failed": failed,
        "unknown": unknown,
        "within_csr_proportions": not failed and not unknown,
        "csr_vector": csr_vector,
        "notes": notes,
    }


def _puls_manual_reference_domain(panel: S3PanelInput | U3PanelInput) -> dict[str, Any]:
    """Return source-backed PULS manual limit diagnostics without gating solves."""

    if isinstance(panel, S3PanelInput):
        limits = PULS_MANUAL_S3_LIMITS
        aspect_ratio = panel.length / panel.width if panel.width > EPS else None
        plate_slenderness = panel.width / panel.plate_thickness if panel.plate_thickness > EPS else None
        web_slenderness = (
            panel.stiffener_height / panel.web_thickness
            if panel.web_thickness > EPS
            else None
        )
        web_limit = (
            limits["flatbar_web_slenderness_max"]
            if panel.stiffener_type == "Flatbar"
            else limits["open_profile_web_slenderness_max"]
        )
        flange_slenderness = None
        flange_width_to_web_height = None
        if panel.stiffener_type != "Flatbar" and panel.flange_width > EPS and panel.flange_thickness > EPS:
            flange_slenderness = panel.flange_width / panel.flange_thickness
            flange_width_to_web_height = panel.flange_width / max(panel.stiffener_height, EPS)
        checks = {
            "plate_slenderness": _limit_check(plate_slenderness, maximum=limits["plate_slenderness_max"]),
            "aspect_ratio": _limit_check(
                aspect_ratio,
                minimum=limits["aspect_ratio_min"],
                maximum=limits["aspect_ratio_max"],
            ),
            "web_slenderness": _limit_check(web_slenderness, maximum=web_limit),
            "free_flange_slenderness": (
                True
                if panel.stiffener_type == "Flatbar"
                else _limit_check(flange_slenderness, maximum=limits["free_flange_slenderness_max"])
            ),
            "flange_width_to_web_height": (
                True
                if panel.stiffener_type == "Flatbar"
                else _limit_check(
                    flange_width_to_web_height,
                    minimum=limits["min_flange_width_to_web_height"],
                )
            ),
        }
        failed = [name for name, passed in checks.items() if passed is False]
        unknown = [name for name, passed in checks.items() if passed is None]
        return {
            "source": limits["source"],
            "manual_file_date": limits["manual_file_date"],
            "panel_family": "S3",
            "note": "manual reference limits are diagnostic only; solver covered-domain gates are unchanged",
            "limits": {key: value for key, value in limits.items() if key not in {"source", "manual_file_date"}},
            "values": {
                "aspect_ratio": aspect_ratio,
                "plate_slenderness": plate_slenderness,
                "web_slenderness": web_slenderness,
                "web_slenderness_limit": web_limit,
                "free_flange_slenderness": flange_slenderness,
                "flange_width_to_web_height": flange_width_to_web_height,
            },
            "checks": checks,
            "failed": failed,
            "unknown": unknown,
            "within_manual_limits": not failed and not unknown,
        }

    limits = PULS_MANUAL_U3_LIMITS
    short_side = min(panel.length, panel.width)
    long_side = max(panel.length, panel.width)
    long_to_short = long_side / max(short_side, EPS)
    plate_slenderness = short_side / panel.plate_thickness if panel.plate_thickness > EPS else None
    checks = {
        "plate_slenderness": _limit_check(plate_slenderness, maximum=limits["plate_slenderness_max"]),
        "long_to_short_aspect_ratio": _limit_check(
            long_to_short,
            maximum=limits["long_to_short_aspect_ratio_max"],
        ),
    }
    failed = [name for name, passed in checks.items() if passed is False]
    unknown = [name for name, passed in checks.items() if passed is None]
    return {
        "source": limits["source"],
        "manual_file_date": limits["manual_file_date"],
        "panel_family": "U3",
        "note": "manual reference limits are diagnostic only; solver covered-domain gates are unchanged",
        "limits": {key: value for key, value in limits.items() if key not in {"source", "manual_file_date"}},
        "values": {
            "long_to_short_aspect_ratio": long_to_short,
            "plate_slenderness": plate_slenderness,
        },
        "checks": checks,
        "failed": failed,
        "unknown": unknown,
        "within_manual_limits": not failed and not unknown,
    }


def _validation_domain(
    panel: S3PanelInput | U3PanelInput,
    config: S3SolverConfig,
    panel_family: str,
    reasons: Sequence[str] | None = None,
) -> dict[str, Any]:
    width = panel.width
    plate_slenderness = width / panel.plate_thickness if panel.plate_thickness > EPS else None
    aspect_ratio = panel.length / width if width > EPS else None
    domain: dict[str, Any] = {
        "panel_family": panel_family,
        "aspect_ratio": aspect_ratio,
        "aspect_ratio_limits": [config.min_aspect_ratio, config.max_aspect_ratio],
        "plate_slenderness": plate_slenderness,
        "max_plate_slenderness": config.max_plate_slenderness,
        "max_short_side_slenderness": MAX_SHORT_SIDE_SLENDERNESS,
        "in_plane_support": panel.in_plane_support,
        "support_model": SUPPORTED_IN_PLANE_SUPPORTS.get(panel.in_plane_support),
        "pressure": panel.pressure,
        "pressure_category": "nonzero" if panel.pressure > EPS else "zero",
        "load_family": _load_family(panel),
        "reasons": list(reasons or ()),
        "puls_manual_reference": _puls_manual_reference_domain(panel),
        "csr_equation_reference": calculate_csr_requirement(panel),
    }
    if isinstance(panel, S3PanelInput):
        domain.update(
            {
                "stiffener_type": panel.stiffener_type,
                "stiffener_boundary": panel.stiffener_boundary,
                "web_slenderness": (
                    panel.stiffener_height / panel.web_thickness
                    if panel.web_thickness > EPS
                    else None
                ),
                "max_web_slenderness": config.max_web_slenderness,
                "flange_slenderness": (
                    panel.flange_width / panel.flange_thickness
                    if panel.flange_thickness > EPS
                    else None
                ),
                "max_flange_slenderness": config.max_flange_slenderness,
                "web_to_flange_ratio": (
                    panel.stiffener_height / max(panel.flange_width, panel.web_thickness)
                    if max(panel.flange_width, panel.web_thickness) > EPS
                    else None
                ),
                "max_web_to_flange_ratio": config.max_web_to_flange_ratio,
            }
        )
    else:
        domain.update(
            {
                "rotational_support": {
                    "x_edges": panel.rotational_support_1,
                    "y_edges": panel.rotational_support_2,
                },
            }
        )
    return domain


# Squares and products of larger inputs overflow.
LARGEST_INPUT = 1.0e100


def collect_s3_validation_reasons(panel: S3PanelInput, config: S3SolverConfig) -> list[str]:
    """Return all explicit S3 domain/validity reasons in stable first-reason order."""

    numeric_fields = {
        "length": panel.length,
        "stiffener_spacing": panel.stiffener_spacing,
        "plate_thickness": panel.plate_thickness,
        "stiffener_height": panel.stiffener_height,
        "web_thickness": panel.web_thickness,
        "flange_width": panel.flange_width,
        "flange_thickness": panel.flange_thickness,
        "yield_stress_plate": panel.yield_stress_plate,
        "yield_stress_stiffener": panel.yield_stress_stiffener,
        "elastic_modulus": panel.elastic_modulus,
        "poisson_ratio": panel.poisson_ratio,
        "axial_stress": panel.axial_stress,
        "transverse_stress_1": panel.transverse_stress_1,
        "transverse_stress_2": panel.transverse_stress_2,
        "shear_stress": panel.shear_stress,
        "pressure": panel.pressure,
    }
    reasons: list[str] = []
    if any(not abs(value) <= LARGEST_INPUT for value in numeric_fields.values()):
        return ["non-finite-input"]
    if panel.poisson_ratio < 0.0 or panel.poisson_ratio >= 0.5:
        reasons.append("unsupported-material")
    positive_fields = {
        "length": panel.length,
        "stiffener_spacing": panel.stiffener_spacing,
        "plate_thickness": panel.plate_thickness,
        "stiffener_height": panel.stiffener_height,
        "web_thickness": panel.web_thickness,
        "yield_stress_plate": panel.yield_stress_plate,
        "yield_stress_stiffener": panel.yield_stress_stiffener,
        "elastic_modulus": panel.elastic_modulus,
    }
    if any(value <= 0.0 for value in positive_fields.values()):
        reasons.append("non-positive-geometry-or-material")
    if panel.pressure < 0.0:
        reasons.append("negative-pressure-unsupported")
    if panel.stiffener_type not in SUPPORTED_STIFFENER_TYPES:
        reasons.append("unsupported-stiffener-type")
    if panel.stiffener_boundary not in SUPPORTED_STIFFENER_BOUNDARIES:
        reasons.append("unsupported-stiffener-boundary")
    if panel.pressure_side not in PRESSURE_SIDE_SIGNS:
        reasons.append("unsupported-pressure-side")
    if config.sniped_stress_convention not in SNIPED_STRESS_CONVENTIONS:
        reasons.append("unsupported-sniped-stress-convention")
    if panel.in_plane_support not in SUPPORTED_IN_PLANE_SUPPORTS:
        reasons.append("unsupported-in-plane-support")
    if panel.width > EPS:
        aspect_ratio = panel.length / panel.width
        if _exceeds(config.min_aspect_ratio, aspect_ratio) or _exceeds(aspect_ratio, config.max_aspect_ratio):
            reasons.append("aspect ratio")
    if panel.plate_thickness > EPS and (
        _exceeds(panel.width / panel.plate_thickness, config.max_plate_slenderness)
        or _exceeds(_short_side_slenderness(panel), MAX_SHORT_SIDE_SLENDERNESS)
    ):
        reasons.append("slenderness")
    if panel.web_thickness > EPS and _exceeds(
        panel.stiffener_height / panel.web_thickness, config.max_web_slenderness
    ):
        reasons.append("slenderness")
    if panel.stiffener_height > 0.0 and _exceeds(
        panel.length / panel.stiffener_height,
        MAX_SPAN_TO_WEB_HEIGHT_VARYING_STRESS
        if panel.pressure > 0.0
        or panel.transverse_stress_1 != panel.transverse_stress_2
        or panel.stiffener_boundary == "Sniped"
        else MAX_SPAN_TO_WEB_HEIGHT,
    ):
        reasons.append("slenderness")
    if panel.stiffener_type != "Flatbar":
        if panel.flange_width <= 0.0 or panel.flange_thickness <= 0.0:
            reasons.append("web-flange-ratio")
        elif _exceeds(panel.flange_width / panel.flange_thickness, config.max_flange_slenderness):
            reasons.append("web-flange-ratio")
        if (
            panel.stiffener_type in {"Angle", "T-bar"}
            and _exceeds(
                panel.stiffener_height / max(panel.flange_width, panel.web_thickness, EPS),
                config.max_web_to_flange_ratio,
            )
        ):
            reasons.append("web-flange-ratio")
    return list(dict.fromkeys(reasons))


def collect_u3_validation_reasons(panel: U3PanelInput, config: S3SolverConfig) -> list[str]:
    """Return all explicit U3 domain/validity reasons in stable first-reason order."""

    numeric_fields = {
        "length": panel.length,
        "width": panel.width,
        "plate_thickness": panel.plate_thickness,
        "yield_stress_plate": panel.yield_stress_plate,
        "elastic_modulus": panel.elastic_modulus,
        "poisson_ratio": panel.poisson_ratio,
        "axial_stress_1": panel.axial_stress_1,
        "axial_stress_2": panel.axial_stress_2,
        "transverse_stress_1": panel.transverse_stress_1,
        "transverse_stress_2": panel.transverse_stress_2,
        "shear_stress": panel.shear_stress,
        "pressure": panel.pressure,
    }
    reasons: list[str] = []
    if any(not abs(value) <= LARGEST_INPUT for value in numeric_fields.values()):
        return ["non-finite-input"]
    if panel.poisson_ratio < 0.0 or panel.poisson_ratio >= 0.5:
        reasons.append("unsupported-material")
    positive_fields = {
        "length": panel.length,
        "width": panel.width,
        "plate_thickness": panel.plate_thickness,
        "yield_stress_plate": panel.yield_stress_plate,
        "elastic_modulus": panel.elastic_modulus,
    }
    if any(value <= 0.0 for value in positive_fields.values()):
        reasons.append("non-positive-geometry-or-material")
    if panel.pressure < 0.0:
        reasons.append("negative-pressure-unsupported")
    if panel.in_plane_support not in SUPPORTED_IN_PLANE_SUPPORTS:
        reasons.append("unsupported-in-plane-support")
    if panel.rotational_support_1 not in SUPPORTED_ROTATIONAL_SUPPORTS:
        reasons.append("unsupported-rotational-support")
    if panel.rotational_support_2 not in SUPPORTED_ROTATIONAL_SUPPORTS:
        reasons.append("unsupported-rotational-support")
    if FREE_EDGE_ROTATIONAL_SUPPORT in (panel.rotational_support_1, panel.rotational_support_2):
        # The U3 Ritz basis is simply supported on all four edges; a free edge
        # analysed as simply supported is unconservative, so it fails closed.
        reasons.append("unsupported-rotational-support-free-edge")
    if panel.width > EPS:
        aspect_ratio = panel.length / panel.width
        if _exceeds(config.min_aspect_ratio, aspect_ratio) or _exceeds(aspect_ratio, config.max_aspect_ratio):
            reasons.append("aspect ratio")
    if panel.plate_thickness > EPS and (
        _exceeds(panel.width / panel.plate_thickness, config.max_plate_slenderness)
        or _exceeds(_short_side_slenderness(panel), MAX_SHORT_SIDE_SLENDERNESS)
    ):
        reasons.append("slenderness")
    return list(dict.fromkeys(reasons))


def validate_s3_input(panel: S3PanelInput, config: S3SolverConfig) -> str | None:
    """Validate the explicit covered domain before solving."""

    reasons = collect_s3_validation_reasons(panel, config)
    return reasons[0] if reasons else None


def validate_u3_input(panel: U3PanelInput, config: S3SolverConfig) -> str | None:
    """Validate the explicit U3 covered domain before solving."""

    reasons = collect_u3_validation_reasons(panel, config)
    return reasons[0] if reasons else None


# MPa.  The deflection from less is lost in the round-off of the membrane forces of
# the imperfection, and the equilibrium at the pressure alone did not converge: found
# up to 1.1e-11 in 120 random panels.  It is left out of the Ritz equations and of the
# imperfections, which with it could leave the load path without a next step.
NEGLIGIBLE_PRESSURE = 1.0e-9


def _pressure_generalized_force(panel: S3PanelInput, m: int, n: int, share: float) -> float:
    if panel.pressure <= NEGLIGIBLE_PRESSURE or m % 2 == 0 or n % 2 == 0:
        return 0.0
    return share * panel.pressure * 4.0 * panel.length * panel.width / (m * n * math.pi**2)


def _mode_linear_terms(
    panel: S3PanelInput,
    stiffness: OrthotropicStiffness,
    config: S3SolverConfig,
    m: int,
    n: int,
) -> tuple[float, float, float, float, float]:
    kx = m * math.pi / panel.length
    ky = n * math.pi / panel.width
    area_factor = panel.length * panel.width / 4.0
    bending = (
        stiffness.d11 * kx**4
        + 2.0 * (stiffness.d12 + 2.0 * stiffness.d66) * kx * kx * ky * ky
        + stiffness.d22 * ky**4
    )

    loads = normalized_load_components(panel)
    # The axial stress acts on the full effective section of the family field:
    # plate thickness for local/isotropic plate modes and the smeared section
    # area per unit width for the global stiffened-strip modes, so the
    # stiffener axial force is destabilizing for the global mode.  Transverse
    # and shear loads are carried by the plating alone.
    axial_resultant = (
        max(loads["buckling_axial_stress"], 0.0) * stiffness.membrane_thickness
    )
    geometric = (
        axial_resultant * kx * kx
        + loads["compression_ny"] * ky * ky
    )
    linear_stiffness = area_factor * bending
    geometric_stiffness = area_factor * geometric
    wave_norm = kx * kx + ky * ky
    nonlinear_stiffness = (
        config.nonlinear_membrane_factor
        * _support_membrane_factor(panel)
        * panel.elastic_modulus
        * stiffness.membrane_thickness
        * panel.length
        * panel.width
        * wave_norm
        * wave_norm
        / 16.0
    )
    return kx, ky, linear_stiffness, max(geometric_stiffness, 0.0), nonlinear_stiffness


def _sin_cos_integrals(sine_modes: np.ndarray, cosine_modes: np.ndarray, length: float) -> np.ndarray:
    """Return the Fourier integrals int_0^L sin(p*pi*x/L) cos(q*pi*x/L) dx."""

    def harmonic_integrals(harmonics: np.ndarray) -> np.ndarray:
        odd = harmonics % 2 != 0
        return np.where(odd, 2.0 / np.where(odd, harmonics, 1), 0.0)

    return (
        0.5
        * length
        / math.pi
        * (
            harmonic_integrals(sine_modes + cosine_modes)
            + harmonic_integrals(sine_modes - cosine_modes)
        )
    )


def _shear_geometric_integrals(
    length: float,
    width: float,
    modes: Sequence[RitzMode],
    first: np.ndarray,
    second: np.ndarray,
) -> np.ndarray:
    """Return symmetric unit-Nxy geometric couplings between pairs of Ritz modes."""

    m = np.asarray([mode.m for mode in modes], dtype=np.int64)
    n = np.asarray([mode.n for mode in modes], dtype=np.int64)
    kx = np.asarray([mode.kx for mode in modes], dtype=float)
    ky = np.asarray([mode.ky for mode in modes], dtype=float)
    first_x_second_y = (
        kx[first]
        * ky[second]
        * _sin_cos_integrals(m[second], m[first], length)
        * _sin_cos_integrals(n[first], n[second], width)
    )
    second_x_first_y = (
        kx[second]
        * ky[first]
        * _sin_cos_integrals(m[first], m[second], length)
        * _sin_cos_integrals(n[second], n[first], width)
    )
    return first_x_second_y + second_x_first_y


_PARITY_COS_COS = 0
_PARITY_COS_SIN = 1


def _half_range_cos_sin_integral(cos_count: int, sin_count: int, span: float) -> float:
    """Return ``int_0^L cos(nc pi y / L) sin(ns pi y / L) dy`` exactly."""

    if sin_count == 0 or cos_count == sin_count or (cos_count + sin_count) % 2 == 0:
        return 0.0
    return (
        2.0
        * span
        * sin_count
        / (math.pi * (sin_count * sin_count - cos_count * cos_count))
    )


def _membrane_energy_matrix(
    keys: Sequence[tuple[int, int, int]],
    length: float,
    width: float,
    thickness: float,
    elastic_modulus: float,
    poisson_ratio: float,
) -> np.ndarray:
    """Return the exact membrane-energy Gram matrix over the Airy harmonics.

    Each harmonic carries the unit-amplitude stress field of its particular
    solution.  Same-parity harmonics are orthogonal unless identical, while
    cos*cos and cos*sin harmonics couple in the energy whenever they share the
    x harmonic and their y harmonic counts have an odd sum, through the exact
    half-range integrals.  ``U = A^T M A / 2`` then replaces the diagonal
    coefficient form without approximation.
    """

    p = np.asarray([key[0] for key in keys])
    q = np.asarray([key[1] for key in keys])
    cos_cos = np.asarray([key[2] == _PARITY_COS_COS for key in keys])
    p_waves = p * math.pi / length
    q_waves = q * math.pi / width
    # The (0, 0) harmonic is never among the keys, so the wave number is not zero.
    inverse_biharmonic = 1.0 / (p_waves * p_waves + q_waves * q_waves) ** 2
    sigma_x_amp = elastic_modulus * q_waves * q_waves * inverse_biharmonic
    sigma_y_amp = elastic_modulus * p_waves * p_waves * inverse_biharmonic
    tau_amp = (
        elastic_modulus * p_waves * q_waves * inverse_biharmonic * np.where(cos_cos, 1.0, -1.0)
    )

    h, k = np.nonzero(np.triu(p[:, None] == p[None, :]))
    same_parity = cos_cos[h] == cos_cos[k]
    q_h, q_k = q[h], q[k]
    # x integrals over [0, length]
    ix_cos = np.where(p[h] == 0, length, 0.5 * length)
    ix_sin = np.where(p[h] == 0, 0.0, 0.5 * length)
    # y integrals over [0, width] for the sigma and tau shape pairs: equal
    # parity is orthogonal unless the harmonics are identical.
    identical = same_parity & (q_h == q_k)
    uniform = identical & cos_cos[h] & (q_h == 0)
    iy_sigma = np.where(identical, np.where(uniform, width, 0.5 * width), 0.0)
    iy_tau = np.where(identical & ~uniform, 0.5 * width, 0.0)
    # Mixed parity: sigma shapes cos(cos_q) * sin(sin_q); tau shapes
    # sin(cos-parity q) * cos(sin-parity q).
    for index in np.nonzero(~same_parity & ((q_h + q_k) % 2 == 1))[0]:
        cos_q, sin_q = int(q_h[index]), int(q_k[index])
        if not cos_cos[h[index]]:
            cos_q, sin_q = sin_q, cos_q
        iy_sigma[index] = _half_range_cos_sin_integral(cos_q, sin_q, width)
        iy_tau[index] = _half_range_cos_sin_integral(sin_q, cos_q, width)
    normal_part = (
        sigma_x_amp[h] * sigma_x_amp[k]
        + sigma_y_amp[h] * sigma_y_amp[k]
        - poisson_ratio * (sigma_x_amp[h] * sigma_y_amp[k] + sigma_y_amp[h] * sigma_x_amp[k])
    )
    shear_part = 2.0 * (1.0 + poisson_ratio) * tau_amp[h] * tau_amp[k]
    values = (thickness / elastic_modulus) * (
        normal_part * ix_cos * iy_sigma + shear_part * ix_sin * iy_tau
    )
    matrix = np.zeros((len(keys), len(keys)))
    matrix[h, k] = values
    matrix[k, h] = values
    return matrix


def _stress_grid_fractions(configured: Sequence[float], highest_harmonic: int) -> np.ndarray:
    """Return stress-check stations that resolve ``cos(p pi x / a)`` up to ``p``.

    Four stations per wave length of the highest harmonic and at least 16
    intervals, so that the peaks of all shorter combinations are met within
    about 0.4 % of the first-yield load.  The configured stations are always kept, so the finer grid can only
    raise the stress maximum.
    """

    intervals = 8 * max(2, math.ceil(2 * highest_harmonic / 8))
    stations = [index / intervals for index in range(intervals + 1)]
    return np.asarray(sorted(set(stations) | {float(value) for value in configured}))


def build_membrane_field(
    modes: Sequence[RitzMode],
    length: float,
    width: float,
    thickness: float,
    elastic_modulus: float,
    imperfection: Sequence[float],
    grid_fractions: Sequence[float],
    poisson_ratio: float = 0.3,
) -> MembraneField | None:
    """Build the exact second-order membrane field for the Ritz basis.

    Sine-sine modes (``n >= 1``) expand pairwise into the four cos*cos
    harmonics ``(|m_i - m_j|, |n_i - n_j|)`` ... ``(m_i + m_j, n_i + n_j)``
    with closed-form coefficients; the constant ``(0, 0)`` harmonic always
    cancels, which is the analytic statement that the classical particular
    solution keeps straight panel edges with no induced mean stress.

    Cylindrical modes (``n == 0``, y-uniform ``sin(kx x)`` shapes) have
    identically zero self-coupling (a developable surface produces no
    second-order membrane stress), while their mixed pairs with sine-sine
    modes expand into cos*sin harmonics

        L(cyl_k, ss_i) = -kx_k^2 ky_i^2 / 4 *
            [cos(|m_k - m_i| pi x / a) - cos((m_k + m_i) pi x / a)] *
            sin(n_i pi y / b)

    which is the analytic carrier of the local-buckling to global-deflection
    membrane interaction.
    """

    count = len(modes)
    if count == 0:
        return None
    m = np.asarray([mode.m for mode in modes], dtype=np.int64)
    n = np.asarray([mode.n for mode in modes], dtype=np.int64)
    kx = np.asarray([mode.kx for mode in modes], dtype=float)
    ky = np.asarray([mode.ky for mode in modes], dtype=float)
    rows, columns = np.triu_indices(count)

    # Sine-sine pairs: four cos*cos harmonics each.  Coefficients are products
    # of four wave numbers (1/mm^4), so the threshold for an exact
    # cancellation is relative: an absolute one removes the longest waves of
    # large panels.
    plate = (n[rows] > 0) & (n[columns] > 0)
    i, j = rows[plate], columns[plate]
    cross = kx[i] * ky[i] * kx[j] * ky[j]
    normal = 0.5 * (kx[i] ** 2 * ky[j] ** 2 + kx[j] ** 2 * ky[i] ** 2)
    m_diff, m_sum = np.abs(m[i] - m[j]), m[i] + m[j]
    n_diff, n_sum = np.abs(n[i] - n[j]), n[i] + n[j]
    minus, plus = 0.25 * (cross - normal), 0.25 * (cross + normal)
    # Cylinder/sine pairs: two cos*sin harmonics each.
    mixed_pair = (n[rows] > 0) != (n[columns] > 0)
    c_i, c_j = rows[mixed_pair], columns[mixed_pair]
    cylinder = np.where(n[c_i] == 0, c_i, c_j)
    sine = np.where(n[c_i] == 0, c_j, c_i)
    mixed = 0.25 * kx[cylinder] ** 2 * ky[sine] ** 2
    sine_n = n[sine]

    p_all = np.concatenate([m_diff, m_diff, m_sum, m_sum, np.abs(m[cylinder] - m[sine]), m[cylinder] + m[sine]])
    q_all = np.concatenate([n_diff, n_sum, n_diff, n_sum, sine_n, sine_n])
    parity = np.concatenate([
        np.full(4 * len(i), _PARITY_COS_COS, dtype=np.int64),
        np.full(2 * len(c_i), _PARITY_COS_SIN, dtype=np.int64),
    ])
    coefficients = np.concatenate([minus, plus, plus, minus, -mixed, mixed])
    limits = np.concatenate([np.tile(EPS * (cross + normal), 4), np.zeros(2 * len(c_i))])
    first = np.concatenate([i, i, i, i, c_i, c_i])
    second = np.concatenate([j, j, j, j, c_j, c_j])
    kept = ((p_all > 0) | (q_all > 0)) & (np.abs(coefficients) > limits)
    if not np.any(kept):
        return None
    base = int(max(p_all.max(), q_all.max())) + 1
    codes, harmonic = np.unique(
        ((p_all * base + q_all) * 2 + parity)[kept], return_inverse=True
    )
    keys = [
        (int(code // 2 // base), int(code // 2 % base), int(code % 2)) for code in codes
    ]
    # Every (harmonic, i, j) entry has exactly one contribution, and the
    # diagonal entries of a mode appear once.
    i, j, values = first[kept], second[kept], coefficients[kept]
    off = i != j
    entry_h = np.concatenate([harmonic, harmonic[off]])
    entry_i = np.concatenate([i, j[off]])
    entry_j = np.concatenate([j, i[off]])
    values = np.concatenate([values, values[off]])
    order = np.lexsort((entry_j, entry_i, entry_h))
    coupling_rows = _sorted_csr(
        (entry_h * count + entry_i)[order], entry_j[order], values[order], (len(keys) * count, count)
    )
    order = np.lexsort((entry_h, entry_j, entry_i))
    coupling_flat_transposed = _sorted_csr(
        (entry_i * count + entry_j)[order], entry_h[order], values[order], (count * count, len(keys))
    )
    p_waves = np.asarray([key[0] * math.pi / length for key in keys])
    q_waves = np.asarray([key[1] * math.pi / width for key in keys])
    wave_sq = p_waves**2 + q_waves**2
    inverse_biharmonic = 1.0 / wave_sq**2
    is_cos_cos = np.asarray([key[2] == _PARITY_COS_COS for key in keys])
    energy_matrix = _membrane_energy_matrix(
        keys,
        length,
        width,
        thickness,
        elastic_modulus,
        poisson_ratio,
    )

    x_fractions = _stress_grid_fractions(grid_fractions, max(key[0] for key in keys))
    y_fractions = _stress_grid_fractions(grid_fractions, max(key[1] for key in keys))
    grid_x = np.repeat(x_fractions, len(y_fractions))
    grid_y = np.tile(y_fractions, len(x_fractions))
    p_counts = np.asarray([key[0] for key in keys], dtype=np.int64)
    q_counts = np.asarray([key[1] for key in keys], dtype=np.int64)
    x_phase = math.pi * np.outer(x_fractions, np.arange(p_counts.max() + 1))
    y_phase = math.pi * np.outer(y_fractions, np.arange(q_counts.max() + 1))
    # Compression-positive stress factors: the tension-convention solution
    # sigma_x = F_yy concentrates compression at the supported edges; flipping
    # all three components preserves the von Mises stress while matching the
    # panel input sign convention.  The cos*sin tau picks up the opposite sign
    # from the y derivative of its shape, see ``MembraneField.tau_grid``.
    sigma_x_factors = elastic_modulus * q_waves**2 * inverse_biharmonic
    sigma_y_factors = elastic_modulus * p_waves**2 * inverse_biharmonic
    tau_factors = elastic_modulus * p_waves * q_waves * inverse_biharmonic
    # Averaging sigma_x2 along a junction line y = const keeps only the p = 0
    # cos*cos harmonics; the cos*sin harmonics vanish identically at both
    # junction lines (sin(0) = sin(q pi) = 0).  Rows are the two long edges
    # y = 0 and y = b, where the redistribution sheds plate load into the
    # stiffeners.
    p_zero = (p_counts == 0) & is_cos_cos
    edge_factor = sigma_x_factors
    edge_mean_axial_factors = np.vstack(
        [
            np.where(p_zero, edge_factor, 0.0),
            np.where(p_zero, edge_factor * np.cos(math.pi * q_counts), 0.0),
        ]
    )
    field = MembraneField(
        elastic_modulus=elastic_modulus,
        thickness=thickness,
        imperfection_offset=np.zeros(len(keys)),
        energy_matrix=energy_matrix,
        p_counts=p_counts,
        q_counts=q_counts,
        is_cos_cos=is_cos_cos,
        sigma_x_factors=sigma_x_factors,
        sigma_y_factors=sigma_y_factors,
        tau_factors=tau_factors,
        grid_x_fractions=np.repeat(x_fractions, len(y_fractions)),
        grid_y_fractions=np.tile(y_fractions, len(x_fractions)),
        x_shapes=(np.cos(x_phase), np.sin(x_phase)),
        y_shapes=(np.cos(y_phase), np.sin(y_phase)),
        edge_mean_axial_factors=edge_mean_axial_factors,
        coupling_shape=(len(keys), count, count),
        coupling_rows=coupling_rows,
        coupling_flat_transposed=coupling_flat_transposed,
        energy_sparse=sparse.csr_matrix(energy_matrix),
        # A mode without half-waves across the width is even there, as one with an odd number.
        mode_classes=(m & 1) + 2 * np.where(n > 0, n & 1, 1),
        harmonic_classes=(p_counts & 1) + 2 * np.where(is_cos_cos, q_counts & 1, (q_counts + 1) & 1),
    )
    return _with_imperfection_offset(field, imperfection)


def _with_imperfection_offset(field: MembraneField, imperfection: Sequence[float]) -> MembraneField:
    """Return the field for another initial deflection; the rest is shared."""

    initial = np.asarray(imperfection, dtype=float)
    if initial.shape != (field.coupling_shape[1],):
        initial = np.zeros(field.coupling_shape[1], dtype=float)
    view = _membrane_view(field, _present_classes(field.mode_classes, initial))
    offset = np.zeros(field.coupling_shape[0])
    offset[view.harmonics] = view.amplitudes(initial[view.active])
    return replace(field, imperfection_offset=offset, recent=[])


def _remembered(store: "OrderedDict[Any, Any]", key: Any, count: int, make: Callable[[], Any]) -> Any:
    """Return the value of ``key``, made when it is not there; the last ``count`` used are kept."""

    value = store.get(key)
    try:
        if value is None:
            store[key] = value = make()
        else:
            store.move_to_end(key)
        while len(store) > count:
            store.popitem(last=False)
    except KeyError:
        # Another thread took it out.
        pass
    return value


def _class_bits(classes: np.ndarray) -> int:
    return int(np.bitwise_or.reduce(1 << np.asarray(classes, dtype=np.int64), initial=0))


def _present_classes(classes: np.ndarray, values: np.ndarray) -> int:
    """Return the classes of the entries that are not zero, one bit each."""

    return _class_bits(classes[np.asarray(values) != 0.0])


class _Blocks:
    """A symmetric matrix over the modes that is zero between its groups of modes.

    The modes of the present state are all in the first group.  ``flux`` is that
    of :meth:`_MembraneView.state` at the state ``at``, to be used again.
    """

    __slots__ = ("groups", "blocks", "at", "flux")
    __array_priority__ = 1000.0

    def __init__(self, groups: tuple[Any, ...], blocks: Sequence[np.ndarray], at: Any = None, flux: Any = None) -> None:
        self.groups, self.blocks, self.at, self.flux = groups, blocks, at, flux

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        if len(self.blocks) == 1:
            return np.array(self.blocks[0], dtype=dtype)
        matrix = np.zeros((sum(len(block) for block in self.blocks),) * 2, dtype=dtype or float)
        for group, block in zip(self.groups, self.blocks):
            matrix[np.ix_(group, group)] = block
        return matrix

    def _joined(self, other: Any, sign: float) -> Any:
        if isinstance(other, _Blocks) and other.groups is self.groups:
            return _Blocks(self.groups, [a + sign * b for a, b in zip(self.blocks, other.blocks)])
        return np.asarray(self) + sign * np.asarray(other)

    def __add__(self, other: Any) -> Any:
        return self._joined(other, 1.0)

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        return self._joined(other, -1.0)

    def __rsub__(self, other: Any) -> Any:
        return np.asarray(other) - np.asarray(self)

    def __mul__(self, factor: float) -> "_Blocks":
        return _Blocks(self.groups, [factor * block for block in self.blocks])

    __rmul__ = __mul__

    def __truediv__(self, divisor: float) -> "_Blocks":
        return self * (1.0 / divisor)


def _active_block(matrix: Any) -> tuple[Any, np.ndarray]:
    """Return the modes that the present state can have, and their part of the matrix."""

    return (matrix.groups[0], matrix.blocks[0]) if isinstance(matrix, _Blocks) else (slice(None), matrix)


class _MembraneView:
    """The membrane field for deflections with some of the reflection symmetries.

    Reflected at the middle of the length, or of the width, a mode keeps its
    sign or changes it.  That gives four classes of modes, and the harmonics of
    a product of two modes have the product (exclusive or) of their classes.
    ``kinds`` are the classes that differ by one of those that the products of
    two modes of the deflection have.  Harmonics of other kinds are zero, and
    the tangent stiffness couples only modes whose classes differ by such a
    kind: it falls apart into blocks (``groups``), the modes of the deflection
    in the first one.  Nothing is left out: every term that is not formed is
    exactly zero.

    The energy matrix is ``E = R^T R``, so that ``g^T E g`` with the gradient
    ``g_hi = sum_j C_hij w_j`` is formed as the product of the flux ``R g`` with
    itself, which takes half the operations.
    """

    def __init__(self, field: MembraneField, kinds: int, first: int) -> None:
        harmonics, count, _ = field.coupling_shape
        member = np.array([bool(kinds >> kind & 1) for kind in range(4)])
        self.kinds = kinds
        cosets: list[list[int]] = []
        for start in (first, 0, 1, 2, 3):
            if not any(start in coset for coset in cosets):
                cosets.append([kind for kind in range(4) if member[kind ^ start]])
        self.members = sum(1 << kind for kind in cosets[0])
        chosen = [np.nonzero(np.isin(field.mode_classes, coset))[0] for coset in cosets]
        single = len(chosen[0]) == count
        self.groups: tuple[Any, ...] = (
            (slice(None),) if single else tuple(group for group in chosen if len(group))
        )
        self.active = self.groups[0]
        self.outside = np.ones(count, dtype=bool)
        self.outside[self.active] = False
        rows = field.coupling_rows
        harmonic, mode = np.divmod(np.repeat(np.arange(harmonics * count), np.diff(rows.indptr)), count)
        other = rows.indices
        flat = field.coupling_flat_transposed
        pair_harmonic = flat.indices
        pair = np.repeat(np.arange(count * count), np.diff(flat.indptr))
        every = np.arange(harmonics)
        self.shapes, self._gradients, self._weights, self._factors, self._expand = [], [], [], [], []
        self._norms: tuple[np.ndarray, list[Any]] | None = None
        for coset, group in zip((item for item, modes in zip(cosets, chosen) if len(modes)), self.groups):
            modes = np.arange(count) if single else group
            # Harmonics of the products of a mode of this group and one of the deflection.
            kind = [item ^ cosets[0][0] for item in coset]
            own = every if single and kinds == 15 else np.nonzero(np.isin(field.harmonic_classes, kind))[0]
            self.shapes.append((len(own), len(modes)))
            if not self._gradients:
                self.harmonics = own
                self.energy = field.energy_sparse if len(own) == harmonics else field.energy_sparse[own][:, own]
            place, row, column = np.zeros(harmonics, dtype=np.int64), np.full(count, -1), np.full(count, -1)
            place[own], row[modes] = np.arange(len(own)), np.arange(len(modes))
            active = np.arange(count)[self.active]
            column[active] = np.arange(len(active))
            factor = _energy_factor(field, own)
            kept = (row[mode] >= 0) & (column[other] >= 0)
            places, values = place[harmonic[kept]], rows.data[kept]
            if isinstance(factor, np.ndarray):
                # The flux itself.
                values = values * factor[places]
            self._gradients.append(
                _sorted_csr(
                    places * len(modes) + row[mode[kept]],
                    column[other[kept]],
                    values,
                    (len(own) * len(modes), len(active)),
                )
            )
            place[:] = -1
            place[self.harmonics] = np.arange(len(self.harmonics))
            left, right = row[pair // count], row[pair % count]
            # The result is symmetric: only its lower half.
            kept = (left >= right) & (right >= 0) & (place[pair_harmonic] >= 0)
            left, right = left[kept], right[kept]
            self._weights.append(
                _sorted_csr(
                    left * (left + 1) // 2 + right,
                    place[pair_harmonic[kept]],
                    flat.data[kept],
                    (len(modes) * (len(modes) + 1) // 2, len(self.harmonics)),
                )
            )
            across = np.arange(len(modes))
            low, high = np.minimum.outer(across, across), np.maximum.outer(across, across)
            self._expand.append(high * (high + 1) // 2 + low)
            self._factors.append(factor)

    def _gradient(self, group: int, deflection: np.ndarray) -> np.ndarray:
        """Return ``g`` of a group, or the flux when ``E`` is diagonal; ``deflection`` has the modes of the first group."""

        return (self._gradients[group] @ deflection).reshape(self.shapes[group])

    def flux(self, group: int, deflection: np.ndarray) -> np.ndarray:
        """Return ``R g`` for the modes of a group."""

        factor, gradient = self._factors[group], self._gradient(group, deflection)
        return gradient if isinstance(factor, np.ndarray) else np.asarray(factor @ gradient)

    def amplitudes(self, deflection: np.ndarray) -> np.ndarray:
        """Return ``sum_ij C_hij w_i w_j`` for the harmonics that are not zero."""

        result, factor = self._gradient(0, deflection) @ deflection, self._factors[0]
        return result / factor if isinstance(factor, np.ndarray) else result

    def forces(self, flux: np.ndarray) -> np.ndarray:
        """Return ``R^T f``."""

        factor = self._factors[0]
        return factor * flux if isinstance(factor, np.ndarray) else factor.T @ flux

    def weighted(self, group: int, forces: np.ndarray) -> np.ndarray:
        """Return ``sum_h f_h C_hij`` for the modes of a group."""

        return (self._weights[group] @ forces)[self._expand[group]]

    def force(self, field: MembraneField, deflection: np.ndarray) -> np.ndarray:
        """Return the force on the modes of the first group."""

        gradient, offset = self._gradient(0, deflection), field.imperfection_offset[self.harmonics]
        factor = self._factors[0]
        if isinstance(factor, np.ndarray):
            return 2.0 * ((gradient @ deflection - factor * offset) @ gradient)
        return 2.0 * ((self.energy @ (gradient @ deflection - offset)) @ gradient)

    def state(
        self, field: MembraneField, deflection: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Return the force on the first group, and the tangent stiffness and the flux of every group."""

        fluxes = [self.flux(group, deflection) for group in range(len(self.groups))]
        factor, offset = self._factors[0], field.imperfection_offset[self.harmonics]
        total = fluxes[0] @ deflection - (factor * offset if isinstance(factor, np.ndarray) else factor @ offset)
        force, forces = 2.0 * (total @ fluxes[0]), self.forces(total)
        tangents = []
        for group, flux in enumerate(fluxes):
            tangent = flux.T @ flux
            tangent *= 4.0
            tangent += 2.0 * self.weighted(group, forces)
            tangents.append(tangent)
        return force, tangents, fluxes

    def norms(self, size: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Return ``Q`` and ``o`` of every group for amplitudes ``w = size y``, see :class:`_StepBound`.

        ``y^T Q y`` is the sum of the squares of ``R g size``.  The matrix
        ``size_i size_j sum_h (R^T f)_h C_hij`` has a norm of at most ``o |f|``.
        """

        # Read once: another thread may put in those of another problem.
        known = self._norms
        if known is None or not np.array_equal(known[0], size):
            found, first, last = [], self._factors[0], size[self.active]
            for group, modes in enumerate(self.groups):
                own, factor = size[modes], self._factors[group]
                harmonics, count = self.shapes[group]
                flux = sparse.diags(np.tile(own, harmonics)) @ self._gradients[group] @ sparse.diags(last)
                if not isinstance(factor, np.ndarray):
                    flux = sparse.kron(factor, sparse.identity(count), format="csr") @ flux
                pair = np.tril_indices(count)
                # Entries beside the diagonal count twice.
                weight = own[pair[0]] * own[pair[1]] * np.where(pair[0] == pair[1], 1.0, math.sqrt(2.0))
                weights = sparse.diags(weight) @ self._weights[group]
                weights = weights @ (sparse.diags(first) if isinstance(first, np.ndarray) else first.T)
                square = abs(sparse.csr_matrix(weights.T @ weights))
                found.append(((flux.T @ flux).toarray(), math.sqrt(float(square.sum(axis=0).max()))))
            self._norms = known = (np.array(size), found)
        return known[1]


def _energy_factor(field: MembraneField, harmonics: np.ndarray) -> Any:
    """Return ``R`` with ``E = R^T R`` for some harmonics, the diagonal alone when it has no other entries.

    Harmonics with different wave numbers along the length are orthogonal, so
    that each of these is a problem of its own (else all are taken together).
    Those with cosines and with sines across the width are each almost a
    complete set, so with many of them ``E`` is singular but for round-off:
    a negative eigenvalue of that size is taken as zero.
    """

    diagonal = field.energy_matrix.diagonal()
    if not (diagonal >= 0.0).all():
        raise np.linalg.LinAlgError("The membrane energy is indefinite")
    if field.energy_sparse.nnz == np.count_nonzero(diagonal):
        return np.sqrt(diagonal[harmonics])
    waves = field.p_counts[harmonics]
    order = np.argsort(waves, kind="stable")
    parts = np.split(order, np.nonzero(np.diff(waves[order]))[0] + 1)
    coupled = field.energy_sparse.tocoo()
    if np.any(field.p_counts[coupled.row] != field.p_counts[coupled.col]):
        parts = [order]
    rows, columns, values = [], [], []
    for part in parts:
        # The cosines first: they are orthogonal among themselves, which leaves most of R zero.
        part = part[np.argsort(~field.is_cos_cos[harmonics[part]], kind="stable")]
        own = harmonics[part]
        size = np.sqrt(diagonal[own])
        size[size == 0.0] = 1.0
        matrix = field.energy_matrix[np.ix_(own, own)] / (size[:, None] * size[None, :])
        try:
            factor = np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError:
            shares, vectors = np.linalg.eigh(matrix)
            if not shares[0] >= -1.0e-13 * len(own):
                raise np.linalg.LinAlgError("The membrane energy is indefinite") from None
            factor = vectors * np.sqrt(np.maximum(shares, 0.0))
        factor = size[:, None] * factor
        row, column = np.nonzero(factor)
        rows.append(part[column])
        columns.append(part[row])
        values.append(factor[row, column])
    entries = (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns)))
    return sparse.csr_matrix(entries, shape=(len(harmonics),) * 2)


class _NoEnergyFactor(np.linalg.LinAlgError):
    """No factor of the membrane energy, as when that of some deflection would be negative: the panel is refused."""


def _check_energy_classes(field: MembraneField) -> None:
    """Raise when the membrane energy couples harmonics of different reflection classes: the views leave that out."""

    coupled = field.energy_sparse.tocoo()
    if np.any(field.harmonic_classes[coupled.row] != field.harmonic_classes[coupled.col]):
        raise np.linalg.LinAlgError("The membrane energy couples reflection classes")


def _membrane_view(field: MembraneField, present: int, coupled: int = 0) -> _MembraneView:
    """Return the view for deflections with modes of the classes ``present``.

    ``coupled`` are further kinds that the view has to keep together.
    """

    key = (present, coupled)
    view = field.views.get(key)
    if view is None:
        classes = [kind for kind in range(4) if present >> kind & 1] or [int(field.mode_classes[0])]
        kinds = {0} | {a ^ b for a in classes for b in classes} | {kind for kind in range(4) if coupled >> kind & 1}
        kinds |= {a ^ b for a in kinds for b in kinds}
        members = min(classes[0] ^ kind for kind in kinds)
        same = (sum(1 << kind for kind in kinds), members, None)
        view = field.views.get(same)
        if view is None:
            try:
                _check_energy_classes(field)
                view = field.views[same] = _MembraneView(field, same[0], classes[0])
            except np.linalg.LinAlgError as error:
                raise _NoEnergyFactor(str(error)) from error
        field.views[key] = view
    return view


def _sorted_csr(
    rows: np.ndarray,
    columns: np.ndarray,
    values: np.ndarray,
    shape: tuple[int, int],
) -> Any:
    """Return a CSR matrix from entries sorted by row and column, without duplicates."""

    pointers = np.zeros(shape[0] + 1, dtype=np.int32)
    pointers[1:] = np.cumsum(np.bincount(rows, minlength=shape[0]))
    return sparse.csr_matrix((values, columns.astype(np.int32), pointers), shape=shape)


@njit(cache=True)
def _max_von_mises_ratio_kernel(
    sigma_x: np.ndarray,
    sigma_y: np.ndarray,
    tau: np.ndarray,
    yield_stress: float,
) -> float:
    max_vm = 0.0
    for index in range(sigma_x.shape[0]):
        vm_sq = (
            sigma_x[index] * sigma_x[index]
            - sigma_x[index] * sigma_y[index]
            + sigma_y[index] * sigma_y[index]
            + 3.0 * tau[index] * tau[index]
        )
        if vm_sq < 0.0:
            vm_sq = 0.0
        vm = math.sqrt(vm_sq)
        if vm > max_vm:
            max_vm = vm
        elif vm != vm:
            return math.nan  # a comparison would drop it
    return max_vm / max(yield_stress, EPS)


def _membrane_amplitudes(field: MembraneField, total_deflection: np.ndarray) -> np.ndarray:
    # sum_ij C_hij w_i w_j: (C w) contracts j, then w contracts i.
    recent = field.recent[0] if field.recent else None
    if recent is not None and np.array_equal(recent[0], total_deflection):
        return recent[1]
    view = _membrane_view(field, _present_classes(field.mode_classes, total_deflection), field.offset_classes)
    deflection = total_deflection[view.active]
    amplitudes = -field.imperfection_offset
    amplitudes[view.harmonics] += view.amplitudes(deflection)
    amplitudes.setflags(write=False)
    field.recent[:] = [(np.array(total_deflection), amplitudes, {})]
    return amplitudes


def _membrane_state_python(
    field: MembraneField,
    total_deflection: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the membrane amplitudes, force and tangent stiffness."""

    view = _membrane_view(field, _present_classes(field.mode_classes, total_deflection), field.offset_classes)
    active_force, tangents, _ = view.state(field, total_deflection[view.active])
    force = np.zeros(field.coupling_shape[1])
    force[view.active] = active_force
    return _membrane_amplitudes(field, total_deflection), force, np.asarray(_Blocks(view.groups, tangents))


def _coupling_gradients(field: MembraneField, total_deflection: np.ndarray) -> np.ndarray:
    """Return (C w)_hi = sum_j C_hij w_j as an (H, N) array."""

    return (field.coupling_rows @ total_deflection).reshape(field.coupling_shape[:2])


def _weighted_coupling(field: MembraneField, weighted: np.ndarray) -> np.ndarray:
    """Return sum_h weighted_h C_hij as an (N, N) array."""

    return (field.coupling_flat_transposed @ weighted).reshape(field.coupling_shape[1:])


def _energy_product(field: MembraneField, values: np.ndarray) -> np.ndarray:
    """Return E @ values."""

    return np.asarray(field.energy_sparse @ values)


def _membrane_stress_components(
    field: MembraneField,
    amplitudes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return compression-positive second-order stresses at the field grid.

    Same sums as the ``sigma_x_grid``, ``sigma_y_grid`` and ``tau_grid``
    products, summed first over y and then over x.
    """

    recent = field.recent[0] if field.recent else None
    known = recent[2] if recent is not None and recent[1] is amplitudes else {}
    if "stresses" in known:
        return known["stresses"]
    x_cos, x_sin = field.x_shapes
    y_cos, y_sin = field.y_shapes
    p, q, cos_cos = field.p_counts, field.q_counts, field.is_cos_cos
    shape = (2, x_cos.shape[1], y_cos.shape[1])
    kind = np.where(cos_cos, 0, 1)

    def by_parity(factors: np.ndarray) -> np.ndarray:
        table = np.zeros(shape)
        table[kind, p, q] = factors * amplitudes
        return table

    sigma_x = by_parity(field.sigma_x_factors)
    sigma_y = by_parity(field.sigma_y_factors)
    tau = by_parity(field.tau_factors)
    known["stresses"] = stresses = (
        (x_cos @ (sigma_x[0] @ y_cos.T + sigma_x[1] @ y_sin.T)).ravel(),
        (x_cos @ (sigma_y[0] @ y_cos.T + sigma_y[1] @ y_sin.T)).ravel(),
        (x_sin @ (tau[0] @ y_sin.T - tau[1] @ y_cos.T)).ravel(),
    )
    for stress in stresses:
        stress.setflags(write=False)
    return stresses


def _max_von_mises_ratio(
    sigma_x: np.ndarray,
    sigma_y: np.ndarray,
    tau: np.ndarray,
    yield_stress: float,
) -> float:
    if not NUMBA_AVAILABLE:
        von_mises = np.sqrt(
            np.maximum(sigma_x**2 - sigma_x * sigma_y + sigma_y**2 + 3.0 * tau**2, 0.0)
        )
        return float(np.max(von_mises)) / max(yield_stress, EPS)
    return _max_von_mises_ratio_kernel(sigma_x, sigma_y, tau, yield_stress)


def _assign_family_imperfections(
    modes: list[RitzMode],
    family_amplitudes: Mapping[str, float],
) -> list[RitzMode]:
    """Assign production-tolerance imperfections to each family's critical mode.

    DNV-CG-0128 Sec.6 prescribes model imperfections harmonizing with the
    critical eigenmode shape: the minimum elastic-factor mode of each Ritz
    family carries the full tolerance amplitude.  Families without an elastic
    buckling driver fall back to their softest (lowest bending stiffness)
    mode, which is the fundamental deflection shape.
    """

    selected: dict[str, int] = {}
    selected_factor: dict[str, float] = {}
    fallback: dict[str, int] = {}
    for index, mode in enumerate(modes):
        if mode.family not in family_amplitudes:
            continue
        if mode.geometric_stiffness > EPS:
            factor = mode.linear_stiffness / mode.geometric_stiffness
            if mode.family not in selected or factor < selected_factor[mode.family]:
                selected[mode.family] = index
                selected_factor[mode.family] = factor
        current = fallback.get(mode.family)
        if current is None or mode.linear_stiffness < modes[current].linear_stiffness:
            fallback[mode.family] = index
    updated = list(modes)
    for family, amplitude in family_amplitudes.items():
        index = selected.get(family, fallback.get(family))
        if index is None or amplitude <= EPS:
            continue
        updated[index] = replace(updated[index], imperfection=amplitude)
    return updated


# Shapes of the plate imperfection, by the ratio r = elastic factor of a mode /
# lowest elastic factor.  Up to 1 + CRITICAL_MODE_MARGIN the mode itself is
# used (modes tie exactly at some aspect ratios, sqrt(2), sqrt(6), ..., where
# round-off would select one of them).  From CRITICAL_MODE_END on it is not
# used.  Between them its share in a mixed shape falls linearly from 1 to 0,
# so that the usage factor does not jump when r crosses a limit.  Both values
# are choices, not results of a derivation.  Two causes of a jump remain.  A
# limit point can appear at a small change of any
# input.  And where two modes of equal parity tie (half-waves m and m + 2 in
# long plates), a very small shear stress turns them into their sum and
# difference.
# Plates without stiffeners also use shapes between the extreme ones
# (``SHARES_BETWEEN``), and their load path goes on in another buckled form
# after a limit point (``NEXT_FORM_LOAD_STEP``).  For stiffened panels a
# limit point counts as capacity and the usage factor is the highest one over the extreme shapes only, not over
# all permitted shapes: one between them can be much worse in long plates.
# Example of a limit point in a plate: a / b = sqrt(48), b / t = 80, sigma_x = 180,
# fy = 355, a mixture of 58 % of the shape with 6 half-waves and 42 % of the
# one with 8: 1.48 at the limit point, 0.94 on the path that goes on, and
# 0.98 for the extreme shapes of 6, 7 and 8 half-waves.
CRITICAL_MODE_MARGIN = 0.01
CRITICAL_MODE_END = 1.05
# Shares of two critical modes between the extreme mixtures, for plates without
# stiffeners.  A path can change its buckled form within a small change of the
# shares or the stresses, and the worst shape is then not an extreme one: the
# usage factor jumped by 12 % in a plate of 3145 x 646 x 10.3 mm.
SHARES_BETWEEN = (0.25, 0.5, 0.75)
# A plate without stiffeners can have more than one stable buckled form.  With
# a shape between them the path can lose its stability far below yield, and the
# plate goes over into another form: this is no failure unless that form
# yields.  The path continues there, at a load higher by this part.
NEXT_FORM_LOAD_STEP = 1.0e-3
# The critical mode gives the shape of the plate imperfection up to an elastic
# factor of this many times the yield factor.  At higher factors buckling is
# irrelevant (at yield it enlarges the imperfection by about 1 %) and the
# shape goes over into the fundamental one, so that it is continuous when the
# compression or shear that defines the critical mode vanishes.
CRITICAL_MODE_YIELD_RANGE = 100.0
# Smallest amplitude of the plate imperfection, relative to the plate thickness.
# An exactly flat plate has a bifurcation at the critical load, with exact ties
# of buckling modes, and round-off would decide what happens there.  With this
# amplitude the path turns smoothly into each of the critical shapes.
# Bifurcations into other shapes can remain, as for any imperfection, and are
# located.  Plates with one mode agree with the closed form to 1e-4
# (largest difference found 5.7e-5, where buckling and yield coincide).
# Amplitudes of 1e-7, 1e-6 and 1e-5 were compared for 197 random panels: 180
# agree within 0.1 % and 3 within 0.2 %.  In 14 stiffened panels one of them
# has a load loss (limit point, which counts as capacity) that another one has
# not, and the usage factor differs by up to a factor of 3.9: the bow of the
# stiffener makes one sign of the buckle unstable at first.  In one panel the
# located load loss also depends on the size of the panel, by 0.07 %.
PERFECT_PLATE_IMPERFECTION = 1.0e-6


def _plate_imperfection_shapes(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
    family: str,
    amplitude: float,
    between: Sequence[float] = (),
) -> list[np.ndarray]:
    """Return the plate imperfections to be solved, one entry per mode, the critical one first.

    With shares ``between`` the mixtures of two critical modes with these
    shares follow the extreme ones, as far as they are permitted.

    DNV-CG-0128 Sec.6: imperfections in the critical eigenmode, here scaled to
    the tolerance amplitude at the largest deflection.  Without shear a mode
    is one sine product.  Shear couples products of equal parity of ``m + n``,
    so the critical mode is inclined; a single product then excites it only
    weakly and the first-yield load is overestimated.  Modes with a slightly
    higher factor are used as well, alone or mixed (:func:`_mode_mixtures`).
    Without compression and shear the fundamental shape is used, see also
    ``CRITICAL_MODE_YIELD_RANGE``.  The amplitude is at least
    ``PERFECT_PLATE_IMPERFECTION`` times the plate thickness.  Shapes that are mirror images of another
    one in the same problem are left out (:func:`_equivalent_deflections`).
    """

    count = len(modes)
    indices = np.asarray([index for index, mode in enumerate(modes) if mode.family == family])
    if not len(indices):
        return [np.zeros(count)]
    amplitude = max(amplitude, PERFECT_PLATE_IMPERFECTION * panel.plate_thickness)
    family_modes = [modes[index] for index in indices]
    linear = np.asarray([mode.linear_stiffness for mode in family_modes])
    m = np.asarray([mode.m for mode in family_modes])
    n = np.asarray([mode.n for mode in family_modes])
    fundamental = np.zeros(len(indices))
    fundamental[int(np.argmin(linear))] = 1.0
    geometric, coupling = _ritz_geometric_matrix(panel, family_modes)
    scale = 1.0 / np.sqrt(linear)
    scaled = geometric * scale[:, None] * scale[None, :]
    critical: list[tuple[float, np.ndarray]] = []
    if coupling["coupled_terms"]:
        for parity in (0, 1):
            group = np.nonzero((m + n) % 2 == parity)[0]
            if not len(group):
                continue
            values, vectors = np.linalg.eigh(scaled[np.ix_(group, group)])
            for value, vector in zip(values, vectors.T):
                shape = np.zeros(len(indices))
                shape[group] = scale[group] * vector
                critical.append((float(value), shape))
    else:
        critical = [(float(value), unit) for value, unit in zip(np.diagonal(scaled), np.eye(len(indices)))]
    # The inverse of the largest value is the lowest elastic factor.
    largest = max(value for value, _ in critical)
    nominal = max(
        _stress_von_mises(axial, transverse, panel.shear_stress)
        for axial in _axial_edge_stresses(panel)
        for transverse in (panel.transverse_stress_1, panel.transverse_stress_2)
    )
    share = 0.0
    if nominal > 0.0 and largest > 0.0:
        share = min(1.0, CRITICAL_MODE_YIELD_RANGE * panel.yield_stress_plate / nominal * largest)
    if share <= 0.0:
        shapes = [fundamental]
    else:
        selected = []
        for value, shape in sorted(critical, key=lambda item: -item[0]):
            weight = _critical_mode_weight(largest / value) if value > 0.0 else 0.0
            if weight <= 0.0:
                break
            if coupling["coupled_terms"]:
                deflection = _deflection_grid(shape, m, n, 8)
                shape = shape / float(deflection.flat[int(np.argmax(np.abs(deflection)))])
            selected.append((weight, shape))
        weights = [weight for weight, _ in selected]
        mixtures = _mode_mixtures(weights) + _mixtures_between(weights, between)
        if any(len(terms) > 1 for terms in mixtures):
            grids = [_deflection_grid(shape, m, n, 32) for _, shape in selected]
            peaks = [float(np.abs(grid).max()) for grid in grids]
        shapes = []
        for terms in mixtures:
            shape = sum(factor * selected[index][1] for index, factor in terms)
            if len(terms) > 1:
                # Scaled to the peaks of its parts on the same grid (1 but for the
                # spacing), so that it goes over into each of them exactly.
                peak = float(np.abs(sum(factor * grids[index] for index, factor in terms)).max())
                shape = shape * (sum(abs(factor) * peaks[index] for index, factor in terms) / peak)
            if share >= 1.0:
                shapes.append(shape)
            else:
                # The sign of an eigenvector is arbitrary: both are used.
                shapes.append((1.0 - share) * fundamental + share * shape)
                shapes.append((1.0 - share) * fundamental - share * shape)
    images = _equivalent_deflections(panel, modes)[:, indices]
    kept: list[np.ndarray] = []
    for shape in shapes:
        # The sign of the imperfection is unknown.
        for signed in (shape, -shape):
            if not any(np.abs(images * signed - other).max(axis=1).min() <= 1.0e-9 for other in kept):
                kept.append(signed)
    result = []
    for shape in kept:
        full = np.zeros(count)
        full[indices] = amplitude * shape
        result.append(full)
    return result


def _critical_mode_weight(ratio: float) -> float:
    """Return the largest share of a mode in the imperfection, see ``CRITICAL_MODE_END``.

    Modes with equal factors must not differ by round-off, so a ratio within
    1e-9 of the margin counts as at the margin.  A share that differs from 1 by
    less than 2.6e-8 is thereby taken as 1, and its mixture with another mode is
    left out; likewise :func:`_plate_imperfection_shapes` removes a mixture with
    a share below 1e-9 as equal to the shape without it.  In the two cases
    measured this changed the governing usage factor by less than 1e-9.
    """

    margin = 1.0 + CRITICAL_MODE_MARGIN
    if ratio <= margin * (1.0 + 1.0e-9):
        return 1.0
    return max(0.0, (CRITICAL_MODE_END - ratio) / (CRITICAL_MODE_END - margin)) if CRITICAL_MODE_END > margin else 0.0


def _mode_mixtures(weights: Sequence[float]) -> list[tuple[tuple[int, float], ...]]:
    """Return the mixtures of critical modes, each as (mode, signed share) pairs.

    ``weights`` are the largest permitted shares, one or more of them 1.  The
    shares of a mixture add up to 1.  All extreme combinations are returned: every
    share is zero or at its limit, except one that takes the rest.  With one
    mode of weight 1 and another one of weight t these are mode 1 and
    ``t mode_2 +- (1 - t) mode_1``.  Where the limits of a group add up to 1
    the group itself is such a combination and nobody takes a rest; within
    round-off (``tolerance``) its shares are scaled to the sum 1.

    With more modes, combinations of two modes alone would not do: which mode
    is the lowest, or has weight 1, changes with the input, and a mixture with
    it would vanish at once.  The extreme points of the set of permitted
    shares move continuously with the weights; they only appear or vanish where
    they coincide with another one.
    """

    # Two cases at one limit overlap within the tolerance: which side of the
    # limit a sum falls on is then without effect, and the same shape found
    # twice is removed by the caller.
    tolerance = 1.0e-12
    count = len(weights)
    full = [index for index in range(count) if weights[index] >= 1.0]
    partial = [index for index in range(count) if weights[index] < 1.0]
    mixtures: list[tuple[tuple[int, float], ...]] = [((index, 1.0),) for index in full]
    for size in range(1, len(partial) + 1):
        for group in itertools.combinations(partial, size):
            rest = 1.0 - sum(weights[index] for index in group)
            limits = [(item, weights[item]) for item in group]
            combinations = []
            if abs(rest) <= tolerance:
                combinations.append([(item, value / (1.0 - rest)) for item, value in limits])
            if rest > 0.0:
                combinations.extend(
                    limits + [(index, rest)]
                    for index in range(count)
                    if index not in group and weights[index] >= rest - tolerance
                )
            for shares in combinations:
                for signs in itertools.product((1.0, -1.0), repeat=len(shares) - 1):
                    mixtures.append(
                        tuple((item, sign * value) for (item, value), sign in zip(shares, (*signs, 1.0)))
                    )
    return mixtures


def _mixtures_between(weights: Sequence[float], shares: Sequence[float]) -> list[tuple[tuple[int, float], ...]]:
    """Return the mixtures of two modes with the given shares that ``weights`` permit, as :func:`_mode_mixtures`.

    Where a share reaches its limit the mixture is an extreme one, so that
    none appears or vanishes by itself when the limits change.
    """

    return [
        ((one, 1.0 - share), (other, sign * share))
        for one, other in itertools.permutations(range(len(weights)), 2)
        for share in shares
        if share <= weights[other] and 1.0 - share <= weights[one]
        for sign in (1.0, -1.0)
    ]


def _deflection_grid(shape: np.ndarray, m: np.ndarray, n: np.ndarray, points: int) -> np.ndarray:
    """Return a sum of sine products at ``points`` points per half-wave of the shortest wave."""

    x = np.linspace(0.0, 1.0, points * int(m.max()) + 1)
    y = np.linspace(0.0, 1.0, points * int(n.max()) + 1)
    return np.sin(math.pi * np.outer(x, m)) @ (shape[:, None] * np.sin(math.pi * np.outer(n, y)))


def _with_plate_imperfection(modes: Sequence[RitzMode], imperfection: Sequence[float]) -> list[RitzMode]:
    """Add the imperfection (one value per mode; empty: none) to the modes."""

    if not len(imperfection):
        return list(modes)
    return [
        mode if value == 0.0 else replace(mode, imperfection=mode.imperfection + float(value))
        for mode, value in zip(modes, imperfection)
    ]


def _equivalent_deflections(panel: S3PanelInput | U3PanelInput, modes: Sequence[RitzMode]) -> np.ndarray:
    """Return the changes of sign, one row per case and one column per mode, that give the same problem.

    A mirror image of the panel in x or y (or both, or the reversal of all
    deflections) is the same problem when the loads and the deflections
    other than the plate imperfection are the same; ``modes`` give these
    initial deflections.  Two plate imperfections that change into each other
    then have the same capacity.  Lateral pressure acts to one side, the
    stiffener bow of the S3 panel fixes a direction of its own, shear changes
    sign under a single mirror, and unequal ends exclude the mirror in that
    direction.
    """

    m = np.asarray([mode.m for mode in modes])
    n = np.asarray([mode.n for mode in modes])
    bows = np.asarray([mode.family == "global-cylindrical" and mode.imperfection != 0.0 for mode in modes])
    axial = _axial_edge_stresses(panel)
    uniform_x = panel.transverse_stress_1 == panel.transverse_stress_2
    uniform_y = axial[0] == axial[1]
    signs = []
    for mirror_x, mirror_y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        if (mirror_x and not uniform_x) or (mirror_y and not uniform_y):
            continue
        if panel.shear_stress != 0.0 and mirror_x != mirror_y:
            continue
        mirrored = np.where(((m + 1) * mirror_x + (n + 1) * mirror_y * (n > 0)) % 2 == 0, 1.0, -1.0)
        for reversal in (1.0, -1.0):
            if panel.pressure > NEGLIGIBLE_PRESSURE and reversal < 0.0:
                continue
            if np.all(reversal * mirrored[bows] == 1.0):
                signs.append(reversal * mirrored)
    return np.asarray(signs)


def _local_pressure_imperfection(panel: S3PanelInput) -> float:
    """Return the pressure-induced extra local plate imperfection.

    DNV-CG-0128 Sec.4.3 on the S3 element: "The lateral pressure amplifies the
    local plate deflections between primary stiffeners and it is modelled as
    an extra imperfection on top [of the] production model imperfection."
    The amplitude is the linear clamped plate-strip deflection
    ``p s^4 / (384 D)`` that follows from multi-bay continuity across the
    stiffener lines.
    """

    if panel.pressure <= NEGLIGIBLE_PRESSURE:
        return 0.0
    return panel.pressure * panel.width**4 / (
        384.0 * _plate_bending_rigidity(panel)
    )


def _auto_half_wave_count(loaded_length: float, other_length: float, minimum: int) -> int:
    """Return max(minimum, ceil(2 loaded_length / other_length) + 1).

    About a/b half-waves converge the elastic buckling factor, but the
    first-yield ultimate needs about twice as many: on the README S3/U3
    panels and on S3/U3 panels up to a/b = 8 the ultimate usage factor with
    ceil(a/b) + 1 half-waves is 3-6 % below the value with ceil(3 a/b) + 1,
    with ceil(2 a/b) + 1 within 0.2 % of it.
    """

    ratio = 2.0 * loaded_length / max(other_length, EPS)
    if not math.isfinite(ratio):
        return minimum
    # The small offset keeps exact integer ratios (e.g. 4000 / 1000) from
    # rounding up through floating-point noise.
    return max(minimum, int(math.ceil(ratio - 1.0e-9)) + 1)


# Slender plates are loaded far beyond local buckling at first yield: the
# buckles flatten and the yield point moves into narrow edge strips, which
# takes more half-waves.  How far beyond depends on b / t (fy / E)^0.5, not on
# b / t alone: the rows apply above the short side / t of a plate with
# ``BASIS_REFERENCE_YIELD_STRAIN``, or above b / t if that is larger
# (:func:`_basis_slenderness`).  Then:
# half-waves per aspect ratio and extra half-waves along the long side,
# half-waves across the short side.  Bases with four or more half-waves across
# leave out the products that are high in both directions, see
# :func:`plate_mode_pairs`.
#
# Accuracy, measured against finer bases (6 to 14 half-waves per aspect ratio,
# 9 to 20 across; the worst cases again with 10 to 18 and 14 to 25) by a search
# for the largest error: random starts with local improvement, S3 and U3, a / b
# 1 to 6, b / t 15 to 140, yield stress 235 to 690, E 190000 to 210000, axial and
# transverse stress of both signs, shear, pressure up to 1.5 times the plastic
# capacity of the plate strip (``MEASURED_PRESSURE_RATIO``), usage factor 0.5 to
# 2, Poisson's ratio 0.3 (1.0 % below was found at 0).  Above 1 MPa only a short
# search was made (largest error known 0.7 %).
# - the usage factor is at most 0.9 % below the one of the finer basis.  The
#   largest errors are just below a row, most of them with high pressure.
# - from one row to the next it changes by at most 0.9 %.
# - for b / t above 90 the search was limited to a / b up to about 2; single
#   longer panels were compared.
# 200 random panels with stresses that vary along the edges were compared with
# an earlier table only: at most 0.5 % below.
# Not covered: higher pressure, which is marked, and stiffened panels wider than
# long, see ``SHORTEST_MEASURED_PANEL_RATIO``.  Plates with short sides above 140 t are
# marked (``VERY_SLENDER_PLATE_RATIO``).
# The number of products costs time: a stiffened panel takes 0.07 s in the
# median, above 60 t 0.5 s, and a long slender one with several critical shapes
# can take several minutes (the slowest of 6,000: a / b 8, 186 t, 14 minutes).
SLENDER_PLATE_BASIS = (
    (18.0, 2, 1, 3),
    (27.0, 3, 1, 3),
    (42.0, 4, 1, 4),
    (52.0, 5, 2, 6),
    (70.0, 6, 2, 8),
    (90.0, 7, 3, 10),
    (115.0, 8, 3, 10),
    (135.0, 10, 3, 12),
    (165.0, 11, 3, 13),
)
BASIS_REFERENCE_YIELD_STRAIN = 355.0 / 210000.0
# On the plain b / t, unlike the rows above: 140 is the end of the measured range.
VERY_SLENDER_PLATE_RATIO = 140.0
# Stiffened panels with a smaller length / spacing are marked: the accuracy above
# was measured from 1 upwards.  Below, pressure makes the basis converge slowly.
# Errors found at usage factors up to 2: 1.2 % at 0.5, 6 % at 0.4 and 10 to 32 %
# at 0.2, the last with a pressure that alone is most of the load.  No upper limit
# is known.
# Unstiffened plates are not marked: with uniform edge stresses a plate turned by
# 90 degrees is the same problem with the same basis; the usage factors differ by
# at most 1e-5, below the first row by up to 0.9 % (three half-waves along and two
# across are kept for either direction).
SHORTEST_MEASURED_PANEL_RATIO = 1.0
# Pressure / (4 fy (t / b)^2), the plastic capacity of a clamped plate strip; b is
# the stiffener spacing (S3, as in :func:`_local_pressure_imperfection`) or the
# short side (U3).  Panels above are marked.
MEASURED_PRESSURE_RATIO = 1.5
# Continuous panels are marked from the plastic capacity itself.  Above it the
# plate carries the pressure only by hanging between the stiffeners, and how much
# transverse compression it then still takes depends on its deflection, which
# :func:`_plate_factor_under_pressure` does not know.  Largest error found
# against nonlinear finite elements: usage factor 0.93 for 1.25 (PULS row 1655,
# 1.45 times the capacity).
HANGING_PLATE_PRESSURE_RATIO = 1.0
# Plates above 200 t are outside the range of validity in the PULS manual.
MAX_SHORT_SIDE_SLENDERNESS = 200.0


def _exceeds(value: float, limit: float) -> bool:
    """Return whether ``value`` is above ``limit`` by more than round-off.

    A ratio of dimensions must not change sides when all dimensions are scaled.
    """

    return value > limit * (1.0 + 1.0e-9)


def _short_side_slenderness(panel: S3PanelInput | U3PanelInput) -> float:
    return min(panel.length, panel.width) / max(panel.plate_thickness, EPS)


def _basis_slenderness(panel: S3PanelInput | U3PanelInput) -> float:
    """Return the short side / t of the plate of ``BASIS_REFERENCE_YIELD_STRAIN`` that needs the same basis.

    A low yield strain does not reduce the basis: the deflection from pressure
    follows p / E (b / t)^4, without the yield stress, and stiffened panels wider
    than long converge slowly at any yield stress.
    """

    factor = math.sqrt(panel.yield_stress_plate / panel.elastic_modulus / BASIS_REFERENCE_YIELD_STRAIN)
    return _short_side_slenderness(panel) * max(factor, 1.0)


def _merged_mode_tuple(configured: Sequence[int], count: int) -> tuple[int, ...]:
    return tuple(sorted(set(int(value) for value in configured) | set(range(1, count + 1))))


def plate_mode_tuples(
    panel: S3PanelInput | U3PanelInput,
    config: S3SolverConfig,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the (longitudinal, transverse) half-waves of the plate family.

    This is the S3 local-plate family (a = length, b = stiffener spacing) or
    the U3 plate.  With ``config.auto_mode_count`` the configured tuples are
    extended so that the basis contains about 2 a/b longitudinal half-waves
    (S1 of the calculation review: a fixed m <= 3 basis is up to +352 %
    unconservative at a/b = 12, and the ultimate needs about twice the
    half-waves of the elastic factor) and, for plates wider than long
    (b > a), about 2 b/a transverse half-waves.  Slender plates get more
    half-waves in both directions, see ``SLENDER_PLATE_BASIS``.

    The number of half-waves goes in steps, so the usage factor has small
    steps where it changes: up to 0.08 % measured at b/t = 52.
    """

    longitudinal = tuple(config.longitudinal_modes)
    transverse = tuple(config.transverse_modes)
    if not config.auto_mode_count:
        return longitudinal, transverse
    longitudinal = _merged_mode_tuple(
        longitudinal,
        _auto_half_wave_count(panel.length, panel.width, 3),
    )
    if panel.width > panel.length:
        transverse = _merged_mode_tuple(
            transverse,
            _auto_half_wave_count(panel.width, panel.length, 2),
        )
    slenderness = _basis_slenderness(panel)
    rows = [row for row in SLENDER_PLATE_BASIS if _exceeds(slenderness, row[0])]
    if rows:
        _, per_ratio, extra, short_count = rows[-1]
        ratio = max(panel.length, panel.width) / max(min(panel.length, panel.width), EPS)
        counts = (int(math.ceil(per_ratio * ratio - 1.0e-9)) + extra, short_count)
        if panel.width > panel.length:
            counts = (counts[1], counts[0])
        longitudinal = _merged_mode_tuple(longitudinal, counts[0])
        transverse = _merged_mode_tuple(transverse, counts[1])
    return longitudinal, transverse


def plate_mode_pairs(
    panel: S3PanelInput | U3PanelInput,
    config: S3SolverConfig,
) -> list[tuple[int, int]]:
    """Return the half-waves (m, n) of the sine products of the plate family.

    All pairs of :func:`plate_mode_tuples`, but for the adaptive basis with
    four or more half-waves in both directions only those inside the ellipse
    ``((m - 1) / m_max)^2 + ((n - 1) / n_max)^2 < 1``, and the configured ones.
    The products outside have the smallest amplitudes: without them the error
    of the usage factor is about the same, with 20 % fewer products.
    """

    longitudinal, transverse = plate_mode_tuples(panel, config)
    top_m, top_n = max(longitudinal, default=0), max(transverse, default=0)
    everything = not config.auto_mode_count or min(top_m, top_n) < 4
    return [
        (m, n)
        for m in longitudinal
        for n in transverse
        if everything
        or ((m - 1) * top_n) ** 2 + ((n - 1) * top_m) ** 2 < (top_m * top_n) ** 2
        or (m in config.longitudinal_modes and n in config.transverse_modes)
    ]


def _ritz_basis_summary(panel: S3PanelInput | U3PanelInput, config: S3SolverConfig) -> dict[str, Any]:
    longitudinal, transverse = plate_mode_tuples(panel, config)
    summary: dict[str, Any] = {
        "auto_mode_count": config.auto_mode_count,
        "plate_longitudinal_modes": list(longitudinal),
        "plate_transverse_modes": list(transverse),
        "plate_mode_count": len(plate_mode_pairs(panel, config)),
    }
    if isinstance(panel, S3PanelInput):
        summary["global_longitudinal_modes"] = list(config.longitudinal_modes)
        summary["global_transverse_modes"] = list(config.transverse_modes)
    return summary


def build_ritz_modes(
    panel: S3PanelInput,
    section: S3SectionProperties,
    config: S3SolverConfig,
    global_stiffness_scale: float = 1.0,
    plate_imperfection: Sequence[float] | None = None,
) -> list[RitzMode]:
    """Return the S3 modes.

    ``plate_imperfection`` (one value per mode) defaults to the first shape of
    :func:`_plate_imperfection_shapes`.
    """

    modes: list[RitzMode] = []
    global_pressure_share = (
        0.0
        if config.use_separate_s3_pressure_modes
        else config.pressure_global_share
    )
    for family, pressure_share in (
        ("local", config.pressure_local_share),
        ("global", global_pressure_share),
    ):
        stiffness = build_orthotropic_stiffness(panel, section, family, config)
        if family == "global":
            stiffness = _with_longitudinal_stiffness_scale(stiffness, global_stiffness_scale)
            pairs = list(itertools.product(config.longitudinal_modes, config.transverse_modes))
        else:
            pairs = plate_mode_pairs(panel, config)
        for m, n in pairs:
            kx, ky, linear, geometric, nonlinear = _mode_linear_terms(
                panel,
                stiffness,
                config,
                m,
                n,
            )
            modes.append(
                RitzMode(
                    family=family,
                    m=m,
                    n=n,
                    kx=kx,
                    ky=ky,
                    linear_stiffness=linear,
                    geometric_stiffness=geometric,
                    pressure_force=_pressure_generalized_force(panel, m, n, pressure_share),
                    imperfection=0.0,
                    nonlinear_stiffness=max(nonlinear, EPS),
                )
            )
    if config.use_separate_s3_pressure_modes and config.pressure_global_share > EPS:
        stiffness = build_orthotropic_stiffness(panel, section, "global", config)
        stiffness = _with_longitudinal_stiffness_scale(stiffness, global_stiffness_scale)
        stiffness = OrthotropicStiffness(
            d11=stiffness.d11 * max(config.s3_pressure_mode_stiffness_factor, EPS),
            d12=stiffness.d12 * max(config.s3_pressure_mode_stiffness_factor, EPS),
            d22=stiffness.d22 * max(config.s3_pressure_mode_stiffness_factor, EPS),
            d66=stiffness.d66 * max(config.s3_pressure_mode_stiffness_factor, EPS),
            membrane_thickness=stiffness.membrane_thickness,
        )
        m = config.longitudinal_modes[0] if config.longitudinal_modes else 1
        n = config.transverse_modes[0] if config.transverse_modes else 1
        kx, ky, linear, _, nonlinear = _mode_linear_terms(panel, stiffness, config, m, n)
        modes.append(
            RitzMode(
                family="global-pressure",
                m=m,
                n=n,
                kx=kx,
                ky=ky,
                linear_stiffness=linear,
                geometric_stiffness=0.0,
                pressure_force=_pressure_generalized_force(
                    panel,
                    m,
                    n,
                    config.pressure_global_share,
                ),
                imperfection=0.0,
                nonlinear_stiffness=max(nonlinear, EPS),
            )
        )
    # Wide-panel cylindrical global modes: y-uniform sin(kx x) shapes of the
    # smeared stiffener/plate strip.  Their bending and geometric terms follow
    # from the same energy integrals with the y-uniform shape (area factor
    # a b / 2); the axial resultant acts on the full smeared section.  They
    # carry no second-order self-stiffening (developable surface), no shear or
    # transverse geometric drive, and no direct pressure share (the symmetric
    # clamped pressure response keeps its dedicated mode); their interaction
    # with the buckled plating enters exactly through the mixed cos*sin
    # membrane harmonics.
    cylindrical_stiffness = _with_longitudinal_stiffness_scale(
        build_orthotropic_stiffness(panel, section, "global", config),
        global_stiffness_scale,
    )
    cylinder_area_factor = panel.length * panel.width / 2.0
    cylinder_axial_resultant = (
        max(float(axial_buckling_driver(panel)["stress"] or 0.0), 0.0)
        * cylindrical_stiffness.membrane_thickness
    )
    for m in config.longitudinal_modes:
        kx = m * math.pi / panel.length
        modes.append(
            RitzMode(
                family="global-cylindrical",
                m=m,
                n=0,
                kx=kx,
                ky=0.0,
                linear_stiffness=cylinder_area_factor
                * cylindrical_stiffness.d11
                * kx**4,
                geometric_stiffness=cylinder_area_factor
                * cylinder_axial_resultant
                * kx
                * kx,
                pressure_force=0.0,
                imperfection=0.0,
                nonlinear_stiffness=EPS,
            )
        )
    # The stiffener production imperfection is a bow of the stiffener/plate
    # unit (L/1000 per DNV-CG-0128 Sec.6), which is the cylindrical shape.
    modes = _assign_family_imperfections(
        modes,
        {
            "global-cylindrical": config.stiffener_imperfection_length_fraction
            * panel.length,
        },
    )
    if plate_imperfection is None:
        plate_imperfection = _plate_imperfection_shapes(
            panel, modes, "local", config.plate_imperfection_breadth_fraction * panel.width
        )[0]
    modes = _with_plate_imperfection(modes, plate_imperfection)
    # The pressure-induced extra local deflection keeps its own symmetric
    # long-wave shape: it adds to the fundamental (1,1) local mode rather than
    # to whichever local mode is elastically critical.
    pressure_imperfection = _local_pressure_imperfection(panel)
    if pressure_imperfection > EPS:
        for index, mode in enumerate(modes):
            if mode.family == "local" and mode.m == 1 and mode.n == 1:
                modes[index] = replace(
                    mode,
                    imperfection=mode.imperfection + pressure_imperfection,
                )
                break
    return modes


def _isotropic_plate_stiffness(panel: U3PanelInput | S3PanelInput) -> OrthotropicStiffness:
    d = _plate_bending_rigidity(panel)
    return OrthotropicStiffness(
        d11=d,
        d12=panel.poisson_ratio * d,
        d22=d,
        d66=0.5 * (1.0 - panel.poisson_ratio) * d,
        membrane_thickness=panel.plate_thickness,
    )


def build_u3_ritz_modes(
    panel: U3PanelInput,
    config: S3SolverConfig,
    plate_imperfection: Sequence[float] | None = None,
) -> list[RitzMode]:
    """Return the plate-only Rayleigh-Ritz modes used by the U3 solver."""

    modes: list[RitzMode] = []
    stiffness = _isotropic_plate_stiffness(panel)
    for m, n in plate_mode_pairs(panel, config):
        kx, ky, linear, geometric, nonlinear = _mode_linear_terms(
            panel,
            stiffness,
            config,
            m,
            n,
        )
        modes.append(
            RitzMode(
                family="plate",
                m=m,
                n=n,
                kx=kx,
                ky=ky,
                linear_stiffness=linear,
                geometric_stiffness=geometric,
                pressure_force=_pressure_generalized_force(panel, m, n, 1.0),
                imperfection=0.0,
                nonlinear_stiffness=max(nonlinear, EPS),
            )
        )
    amplitude = config.plate_imperfection_breadth_fraction * min(panel.length, panel.width)
    if plate_imperfection is None:
        plate_imperfection = _plate_imperfection_shapes(panel, modes, "plate", amplitude)[0]
    return _with_plate_imperfection(modes, plate_imperfection)


def _elastic_shear_modes(
    panel: S3PanelInput | U3PanelInput,
    config: S3SolverConfig,
    family: str,
) -> list[RitzMode]:
    """Return the plate modes for the elastic factor under combined shear.

    Inclined buckles need at least four half-waves across the short side: with
    two the factor is up to 3 % too high.  The elastic problem is linear, so
    this basis is richer than the one of the load path at almost no cost.
    """

    longitudinal, transverse = plate_mode_tuples(panel, config)
    longitudinal = _merged_mode_tuple(longitudinal, max(longitudinal[-1] + 2, 4))
    transverse = _merged_mode_tuple(transverse, max(transverse[-1] + 2, 4))
    stiffness = (
        build_orthotropic_stiffness(panel, build_section_properties(panel), "local", config)
        if isinstance(panel, S3PanelInput)
        else _isotropic_plate_stiffness(panel)
    )
    modes = []
    for m in longitudinal:
        for n in transverse:
            kx, ky, linear, geometric, _ = _mode_linear_terms(panel, stiffness, config, m, n)
            modes.append(
                RitzMode(
                    family=family,
                    m=m,
                    n=n,
                    kx=kx,
                    ky=ky,
                    linear_stiffness=linear,
                    geometric_stiffness=geometric,
                    pressure_force=0.0,
                    imperfection=0.0,
                    nonlinear_stiffness=EPS,
                )
            )
    return modes


def ritz_combined_buckling_factor(
    panel: S3PanelInput,
    modes: Sequence[RitzMode],
    family: str,
    config: S3SolverConfig | None = None,
) -> dict[str, Any] | None:
    """Return a coupled linear Ritz factor for compression plus panel shear.

    Normal compression is diagonal in the sine basis.  Panel shear couples
    opposite-parity Fourier terms and is the mechanism that lets a double
    Fourier expansion describe inclined elastic shear shapes.  This truncated
    candidate makes that interaction explicit without replacing the classical
    pure-shear plate diagnostic retained for a narrow reduced basis.  With an
    adaptive basis the plate families use :func:`_elastic_shear_modes`.
    """

    family_modes = [mode for mode in modes if mode.family == family]
    if config is not None and config.auto_mode_count and family in ("local", "plate"):
        family_modes = _elastic_shear_modes(panel, config, family)
    if len(family_modes) < 2:
        return None

    linear = np.diag([mode.linear_stiffness for mode in family_modes])
    geometric, coupling = _ritz_geometric_matrix(panel, family_modes)
    if coupling["coupled_terms"] == 0:
        return None

    linear_diagonal = np.diag(linear)
    inverse_sqrt_linear = np.diag(1.0 / np.sqrt(np.maximum(linear_diagonal, EPS)))
    transformed = inverse_sqrt_linear @ geometric @ inverse_sqrt_linear
    if not np.isfinite(transformed).all():
        return {"factor": math.nan}
    eigenvalues, eigenvectors = np.linalg.eigh(transformed)
    positive_indices = [index for index, eigenvalue in enumerate(eigenvalues) if eigenvalue > EPS]
    if not positive_indices:
        return None

    critical_index = max(positive_indices, key=lambda index: float(eigenvalues[index]))
    eigenvalue = float(eigenvalues[critical_index])
    transformed_vector = eigenvectors[:, critical_index]
    physical_vector = inverse_sqrt_linear @ transformed_vector
    modal_weights = np.abs(physical_vector)
    weight_sum = float(np.sum(modal_weights))
    composition = []
    if weight_sum > EPS:
        composition = [
            {
                "mode": mode.label,
                "weight": float(weight / weight_sum),
            }
            for mode, weight in sorted(
                zip(family_modes, modal_weights),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            if weight > EPS
        ]
    return {
        "factor": 1.0 / eigenvalue,
        "eigenvalue": eigenvalue,
        "family": family,
        "signed_shear_resultant": coupling["signed_shear_resultant"],
        "coupled_terms": coupling["coupled_terms"],
        "mode_composition": composition[:4],
    }


def _ritz_geometric_matrix(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return normal-plus-shear geometric stiffness for Ritz modes.

    The local and distributed-global families share the trigonometric panel
    coordinates but represent different reduced S3 displacement fields.  Shear
    coupling is therefore kept inside each family block.
    """

    geometric = np.diag([mode.geometric_stiffness for mode in modes])
    signed_shear_resultant = panel.shear_stress * panel.plate_thickness
    family_terms: dict[str, int] = {}
    if abs(signed_shear_resultant) <= EPS or len(modes) < 2:
        return geometric, {
            "signed_shear_resultant": signed_shear_resultant,
            "coupled_terms": 0,
            "family_terms": family_terms,
        }

    families = np.asarray([mode.family for mode in modes])
    rows, columns = np.nonzero(np.triu(families[:, None] == families[None, :], 1))
    coupling = signed_shear_resultant * _shear_geometric_integrals(
        panel.length, panel.width, modes, rows, columns
    )
    kept = np.abs(coupling) > EPS
    rows, columns, coupling = rows[kept], columns[kept], coupling[kept]
    geometric[rows, columns] += coupling
    geometric[columns, rows] += coupling
    coupled_terms = len(rows)
    for family in families[rows].tolist():
        family_terms[family] = family_terms.get(family, 0) + 1
    return geometric, {
        "signed_shear_resultant": signed_shear_resultant,
        "coupled_terms": coupled_terms,
        "family_terms": family_terms,
    }


def _global_centerline_curvatures(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
    x_fractions: Sequence[float],
) -> np.ndarray:
    """Return d2w/dx2 per unit global amplitude at mid-width, one row per station."""

    curvatures = np.zeros((len(x_fractions), len(modes)))
    for column, mode in enumerate(modes):
        if mode.family not in GLOBAL_STABILITY_FAMILIES:
            continue
        # Cylindrical modes (n == 0) are uniform across the width.
        sin_y = math.sin(mode.ky * (0.5 * panel.width)) if mode.n > 0 else 1.0
        for row, x_fraction in enumerate(x_fractions):
            sin_x = math.sin(mode.kx * (panel.length * x_fraction))
            curvatures[row, column] = -mode.kx * mode.kx * sin_x * sin_y
    return curvatures


_MEMBRANE_FIELD_CACHE: "OrderedDict[tuple, MembraneField | None]" = OrderedDict()
_MEMBRANE_FIELD_CACHE_SIZE = 4


def _cached_membrane_field(
    modes: Sequence[RitzMode],
    length: float,
    width: float,
    thickness: float,
    elastic_modulus: float,
    imperfection: Sequence[float],
    grid_fractions: Sequence[float],
    poisson_ratio: float = 0.3,
) -> MembraneField | None:
    """Return :func:`build_membrane_field`, reusing the last few identical builds.

    The field depends only on the mode shapes (m, n, kx, ky), the imperfection
    amplitudes (one vector), the panel geometry, the elastic constants and the
    grid -- not on the mode stiffnesses.  The continuation rebuilds its runtime when the
    local-global coupling scale changes the stiffnesses, so the identical
    field was rebuilt several times per solve.  The key holds every input
    exactly; any difference builds a new field.
    """

    key = (
        tuple((mode.m, mode.n, float(mode.kx), float(mode.ky)) for mode in modes),
        float(length),
        float(width),
        float(thickness),
        float(elastic_modulus),
        tuple(float(value) for value in grid_fractions),
        float(poisson_ratio),
    )
    if key in _MEMBRANE_FIELD_CACHE:
        _MEMBRANE_FIELD_CACHE.move_to_end(key)
        field = _MEMBRANE_FIELD_CACHE[key]
        return None if field is None else _with_imperfection_offset(field, imperfection)
    field = build_membrane_field(
        modes,
        length,
        width,
        thickness,
        elastic_modulus,
        imperfection,
        grid_fractions,
        poisson_ratio=poisson_ratio,
    )
    if field is not None:
        # The cached field is shared between runtimes: make its arrays read-only.
        for value in vars(field).values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
    _MEMBRANE_FIELD_CACHE[key] = field
    while len(_MEMBRANE_FIELD_CACHE) > _MEMBRANE_FIELD_CACHE_SIZE:
        _MEMBRANE_FIELD_CACHE.popitem(last=False)
    return field


def _build_ritz_runtime(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
    config: S3SolverConfig,
) -> RitzRuntime:
    geometric, coupling = _ritz_geometric_matrix(panel, modes)
    max_delta = np.asarray(
        [max(panel.plate_thickness, 0.10 / max(mode.kx, mode.ky)) for mode in modes], dtype=float
    )
    membrane = _cached_membrane_field(
        modes,
        panel.length,
        panel.width,
        panel.plate_thickness,
        panel.elastic_modulus,
        [mode.imperfection for mode in modes],
        config.membrane_hot_spot_fractions,
        poisson_ratio=panel.poisson_ratio,
    )
    return RitzRuntime(
        modes=modes,
        linear=np.diag([mode.linear_stiffness for mode in modes]),
        geometric=geometric,
        nonlinear=np.asarray([mode.nonlinear_stiffness for mode in modes], dtype=float),
        pressure=np.asarray([mode.pressure_force for mode in modes], dtype=float),
        imperfection=np.asarray([mode.imperfection for mode in modes], dtype=float),
        max_delta=max_delta,
        geometric_coupling=coupling,
        global_centerline_d2x=_global_centerline_curvatures(panel, modes, config.hot_spot_grid),
        membrane=membrane,
    )


def _runtime_with_plate_imperfection(runtime: RitzRuntime, imperfection: Sequence[float]) -> RitzRuntime:
    """Return the runtime of a panel without plate imperfection for one with it; the rest is shared."""

    modes = _with_plate_imperfection(runtime.modes, imperfection)
    initial = np.asarray([mode.imperfection for mode in modes], dtype=float)
    membrane = runtime.membrane
    return replace(
        runtime,
        modes=modes,
        converged_state=[],
        imperfection=initial,
        membrane=None if membrane is None else _with_imperfection_offset(membrane, initial),
    )


def _local_amplitude_ratio(panel: S3PanelInput, modes: Sequence[RitzMode], amplitudes: Sequence[float]) -> float:
    local_amplitude = sum(abs(amplitude) for mode, amplitude in zip(modes, amplitudes) if mode.family == "local")
    local_span = max(min(panel.length, panel.width), EPS)
    return local_amplitude / local_span


def local_global_stiffness_scale(
    panel: S3PanelInput,
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    load_factor: float,
    config: S3SolverConfig,
) -> dict[str, float]:
    """Return reduced global longitudinal stiffness from local response.

    The Byklum model family uses local response to supply anisotropic stiffness
    to a global orthotropic plate model.  This reduced pass applies a scalar
    longitudinal degradation driven by local-family elastic utilization so the
    interaction is visible and configurable.  Local amplitude is still
    reported, but not used as a degradation driver because pressure deflection
    in the reduced basis makes that scalar too noisy.
    """

    local_mode_factors = [
        mode.linear_stiffness / mode.geometric_stiffness
        for mode in modes
        if mode.family == "local" and mode.geometric_stiffness > EPS
    ]
    local_elastic_utilization = (
        load_factor / max(min(local_mode_factors), EPS)
        if local_mode_factors
        else 0.0
    )
    amplitude_ratio = _local_amplitude_ratio(panel, modes, amplitudes)
    amplitude_utilization = amplitude_ratio / max(
        config.plate_imperfection_breadth_fraction, EPS
    )
    interaction_driver = local_elastic_utilization
    # Secant in-plane stiffness of the locally buckled plating.  The exact
    # single-mode von Karman solution with straight edges gives the membrane
    # strain epsilon = (2 sigma - sigma_cr) / E beyond the local critical
    # stress, i.e. a secant stiffness ratio sigma / (2 sigma - sigma_cr).
    # PULS computes its orthotropic macro coefficients "for an averaged state
    # (secant)" (User Manual Sec.3.8.3); this is that law for the reduced
    # scalar longitudinal degradation.
    if interaction_driver > 1.0:
        scale = interaction_driver / (2.0 * interaction_driver - 1.0)
    else:
        scale = 1.0
    return {
        "scale": scale,
        "local_elastic_utilization": local_elastic_utilization,
        "local_amplitude_ratio": amplitude_ratio,
        "amplitude_utilization": amplitude_utilization,
        "interaction_driver": interaction_driver,
    }


def _stiffener_column_factor(
    panel: S3PanelInput,
    section: S3SectionProperties,
    config: S3SolverConfig | None = None,
) -> float | None:
    """Return the wide-panel orthotropic global buckling candidate.

    The S3 panel breadth (number of stiffeners) is not part of the reduced
    input surface, so the global mode is taken in the wide-panel limit where
    the transverse wave number ky is a free continuous parameter.  For each
    axial half-wave count m the orthotropic eigenvalue

        lambda(m, ky) = (d11 kx^4 + 2 H kx^2 ky^2 + d22 ky^4)
                        / (Nx kx^2 + Ny ky^2)

    is minimized in closed form over ky^2 >= 0, with the axial resultant on
    the full smeared section (Nx = sigma_x A / s) and the transverse
    resultant on the plating (Ny = sigma_y t).  The pure-axial case reduces
    exactly to the Euler column of the stiffener/plate unit over the simply
    supported span (PULS User Manual Fig.11 asymmetric SS global modes), and
    the pure-transverse case reduces to the classical wide orthotropic plate
    formula 2 (sqrt(d11 d22) + H) kx^2 / Ny.
    """

    config = config or S3SolverConfig()
    stiffness = build_orthotropic_stiffness(panel, section, "global", config)
    loads = normalized_load_components(panel)
    axial_resultant = max(loads["buckling_axial_stress"], 0.0) * stiffness.membrane_thickness
    transverse_resultant = loads["compression_ny"]
    if axial_resultant <= EPS and transverse_resultant <= EPS:
        return None
    if not axial_resultant + transverse_resultant < math.inf:
        return math.nan
    # A resultant this small is no load.  Each of the others has a candidate
    # below at every half-wave count, however small it is.
    axial_resultant = axial_resultant if axial_resultant > EPS else 0.0
    transverse_resultant = transverse_resultant if transverse_resultant > EPS else 0.0

    cross_rigidity = stiffness.d12 + 2.0 * stiffness.d66
    best: float | None = None
    half_wave_counts = config.longitudinal_modes or (1,)
    for m in half_wave_counts:
        kx_sq = (m * math.pi / panel.length) ** 2
        bending_0 = stiffness.d11 * kx_sq * kx_sq
        bending_1 = 2.0 * cross_rigidity * kx_sq
        bending_2 = stiffness.d22
        load_0 = axial_resultant * kx_sq
        load_1 = transverse_resultant

        candidates = []
        if load_0 > 0.0:
            candidates.append(bending_0 / load_0)
        if load_1 > 0.0:
            # Interior stationary point of the Rayleigh quotient in u = ky^2:
            # c2 e u^2 + 2 c2 d u + (c1 d - e c0) = 0.
            a_term = bending_2 * load_1
            b_term = 2.0 * bending_2 * load_0
            c_term = bending_1 * load_0 - load_1 * bending_0
            discriminant = b_term * b_term - 4.0 * a_term * c_term
            if a_term > 0.0 and discriminant >= 0.0:
                root = (-b_term + math.sqrt(discriminant)) / (2.0 * a_term)
                if root > 0.0:
                    candidates.append(
                        (bending_0 + bending_1 * root + bending_2 * root * root)
                        / (load_0 + load_1 * root)
                    )
        for value in candidates:
            if not EPS < value < math.inf:
                return math.nan
            if best is None or value < best:
                best = value
    return math.nan if best is None else best


def _orthotropic_strip_buckling_factor(
    d11: float,
    cross_rigidity: float,
    d22: float,
    length: float,
    axial_resultant: float,
    transverse_resultant: float,
    shear_resultant: float,
) -> float | None:
    """Return the lowest elastic factor of a long orthotropic strip.

    The strip spans ``length`` between simply supported edges x = 0 and
    x = length and is infinitely long in y.  With
    ``w = sum_m a_m sin(m pi x / L) exp(i k y)`` the energy gives, for each
    transverse wave number k,

        K_mm = D11 kx^4 + 2 H kx^2 k^2 + D22 k^4
        G_mm = Nx kx^2 + Ny k^2,   G_mn = +/- i k Nxy 8 m n / (L (m^2 - n^2)), m + n odd

    and the factor is 1 / max eigenvalue(K^-1 G), minimised over k.  The
    substitution a_m -> i a_m for even m makes the problem real and symmetric.
    ``cross_rigidity`` is H = D12 + 2 D66.  Eight sine terms reproduce the
    isotropic long-plate coefficient 5.34 and the orthotropic coefficients of
    Seydel (1933) within 0.1 %.
    """

    m = np.arange(1, 9)
    kx = m * math.pi / length
    row, column = np.meshgrid(m, m, indexing="ij")
    odd = (row + column) % 2 == 1
    shear_shape = np.zeros(row.shape)
    shear_shape[odd] = (
        8.0 * row[odd] * column[odd] / (length * (row[odd] ** 2 - column[odd] ** 2))
        * np.where(row[odd] % 2 == 1, 1.0, -1.0)
    )
    diagonal = np.arange(len(m))

    def largest_eigenvalue(k: np.ndarray) -> np.ndarray:
        k = k[:, None]
        stiffness = d11 * kx**4 + 2.0 * cross_rigidity * kx**2 * k**2 + d22 * k**4
        scale = 1.0 / np.sqrt(stiffness)
        matrix = shear_resultant * k[:, :, None] * shear_shape * scale[:, :, None] * scale[:, None, :]
        matrix[:, diagonal, diagonal] += (axial_resultant * kx**2 + transverse_resultant * k**2) / stiffness
        return np.linalg.eigvalsh(matrix)[:, -1]

    # y scales with (D22 / D11)^(1/4), which makes the critical wave number of
    # the same order as pi / L for every stiffness ratio.
    reference = (d11 / d22) ** 0.25 * math.pi / length
    waves = np.geomspace(0.1, 4.0, 25) * reference
    values = largest_eigenvalue(waves)
    for _ in range(2):
        index = int(np.argmax(values))
        waves = np.linspace(waves[max(index - 1, 0)], waves[min(index + 1, len(waves) - 1)], 9)
        values = largest_eigenvalue(waves)
    maximum = float(np.max(values))
    if not math.isfinite(maximum) or maximum <= EPS:
        return None
    return 1.0 / maximum


def _global_panel_shear_buckling(
    panel: S3PanelInput,
    section: S3SectionProperties,
    local_reference_factor: float | None,
    config: S3SolverConfig,
) -> dict[str, Any] | None:
    """Return the overall shear buckling candidate of the stiffened panel.

    The smeared panel (D11 = E I / s, D22 = D, H = D + G I_t / (2 s)) buckles
    over the span between the girders, across the stiffeners.  The number of
    stiffeners is not part of the input, so the panel is taken as infinitely
    wide, the lower bound for any breadth.  Axial compression (on the full
    smeared section) and transverse compression (on the plating) act in the
    same eigenproblem.  Only panels with shear get this candidate: without
    shear the eigenproblem is the ``stiffener-column`` candidate.

    Above the local buckling factor the longitudinal stiffness D11 is reduced
    by the secant law of :func:`local_global_stiffness_scale`, u / (2 u - 1)
    with u = lambda / lambda_local; the factor solves
    ``lambda = lambda_global(D11 scale(lambda))``.
    """

    shear_resultant = abs(panel.shear_stress) * panel.plate_thickness
    if shear_resultant <= EPS:
        return None
    stiffness = build_orthotropic_stiffness(panel, section, "global", config)
    loads = normalized_load_components(panel)
    axial_resultant = max(loads["buckling_axial_stress"], 0.0) * stiffness.membrane_thickness

    def factor_for(scale: float) -> float | None:
        return _orthotropic_strip_buckling_factor(
            stiffness.d11 * scale,
            stiffness.d12 + 2.0 * stiffness.d66,
            stiffness.d22,
            panel.length,
            axial_resultant,
            loads["compression_ny"],
            shear_resultant,
        )

    uncoupled = factor_for(1.0)
    if uncoupled is None:
        return None
    factor = uncoupled
    if local_reference_factor is not None and uncoupled > local_reference_factor:
        # excess = factor_for(scale(lambda)) - lambda falls monotonically from
        # >= 0 at lambda_local to <= 0 at the uncoupled factor: secant steps
        # inside the bracket.
        lower, upper = local_reference_factor, uncoupled
        previous: tuple[float, float] | None = None
        for _ in range(40):
            utilization = factor / local_reference_factor
            excess = (factor_for(utilization / (2.0 * utilization - 1.0)) or lower) - factor
            if excess >= 0.0:
                lower = factor
            else:
                upper = factor
            if abs(excess) <= 1.0e-6 * factor:
                break
            if previous is None or excess == previous[1]:
                following = factor + 0.5 * excess
            else:
                following = factor - excess * (factor - previous[0]) / (excess - previous[1])
            previous = (factor, excess)
            factor = following if lower < following < upper else 0.5 * (lower + upper)
    return {
        "factor": factor,
        "uncoupled_factor": uncoupled,
        "elastic_coupling_scale": factor / uncoupled,
        "critical_stress": factor * abs(panel.shear_stress),
        "d11": stiffness.d11,
        "d22": stiffness.d22,
        "cross_rigidity": stiffness.d12 + 2.0 * stiffness.d66,
        "width_model": "infinitely wide panel",
    }


def _plate_strip_shear_buckling(
    panel: S3PanelInput | U3PanelInput,
    length: float,
    width: float,
    thickness: float,
    shear_stress: float,
    capacity_factor: float = 1.0,
) -> dict[str, float] | None:
    """Return the elastic shear buckling factor for a plate strip.

    Notes
    -----
    This uses the classical simply-supported plate shear buckling coefficient

        k_tau = 5.34 + 4 / alpha^2

    where alpha = long_side / short_side >= 1.

    The classical elastic shear buckling stress is calculated directly as

        tau_cr = k_tau * pi^2 * E / (12 * (1 - nu^2)) * (t / short_side)^2

    The returned critical stress is then multiplied by the explicit
    `capacity_factor`.  S3 uses this as a visible reduced shear-interaction
    control; U3 keeps the default factor of 1.0.
    """

    shear = abs(shear_stress)
    if shear <= EPS:
        return None

    short_side = min(length, width)
    long_side = max(length, width)
    alpha = long_side / max(short_side, EPS)

    shear_coefficient = 5.34 + 4.0 / max(alpha * alpha, EPS)

    elastic_reference = (
        math.pi**2
        * panel.elastic_modulus
        / (12.0 * (1.0 - panel.poisson_ratio**2))
        * (thickness / max(short_side, EPS)) ** 2
    )

    applied_capacity_factor = max(float(capacity_factor), EPS)
    classical_critical_stress = shear_coefficient * elastic_reference
    critical_stress = applied_capacity_factor * classical_critical_stress

    return {
        "factor": critical_stress / shear,
        "critical_stress": critical_stress,
        "classical_critical_stress": classical_critical_stress,
        "coefficient": shear_coefficient,
        "capacity_factor": applied_capacity_factor,
        "aspect_ratio": alpha,
        "short_side": short_side,
        "long_side": long_side,
    }


def _local_plate_shear_buckling(
    panel: S3PanelInput,
    config: S3SolverConfig,
) -> dict[str, float] | None:
    """Return the classical local plate shear factor for the unit bay.

    Same-mode diagonal sine terms are not a sound representation of plate shear
    buckling.  The reduced solver therefore reports a separate simply
    supported plate shear candidate while the nonlinear path keeps shear in
    the yield stress state.
    """

    return _plate_strip_shear_buckling(
        panel,
        panel.length,
        panel.width,
        panel.plate_thickness,
        panel.shear_stress,
        config.s3_shear_buckling_capacity_factor,
    )


def _web_ritz_modes(
    panel: S3PanelInput,
    config: S3SolverConfig,
    compression_stress: float,
) -> list[RitzMode]:
    """Return a bounded isotropic Ritz surface for open stiffener webs."""

    bending_rigidity = panel.elastic_modulus * panel.web_thickness**3 / (
        12.0 * (1.0 - panel.poisson_ratio**2)
    )
    compression_resultant = max(compression_stress, 0.0) * panel.web_thickness
    area_factor = panel.length * panel.stiffener_height / 4.0
    modes: list[RitzMode] = []
    for m in config.web_longitudinal_modes:
        for n in config.web_depth_modes:
            kx = m * math.pi / panel.length
            ky = n * math.pi / panel.stiffener_height
            wave_norm = kx * kx + ky * ky
            modes.append(
                RitzMode(
                    family="web",
                    m=m,
                    n=n,
                    kx=kx,
                    ky=ky,
                    linear_stiffness=area_factor * bending_rigidity * wave_norm * wave_norm,
                    geometric_stiffness=area_factor * compression_resultant * kx * kx,
                    pressure_force=0.0,
                    imperfection=0.0,
                    nonlinear_stiffness=EPS,
                )
            )
    return modes


def _ritz_factor_summary(
    linear: np.ndarray,
    geometric: np.ndarray,
    modes: Sequence[RitzMode],
    metadata: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return the positive critical factor for a Ritz geometric matrix."""

    linear_diagonal = np.diag(linear)
    inverse_sqrt_linear = np.diag(1.0 / np.sqrt(np.maximum(linear_diagonal, EPS)))
    transformed = inverse_sqrt_linear @ geometric @ inverse_sqrt_linear
    if not np.isfinite(transformed).all():
        return {"factor": math.nan}
    eigenvalues, eigenvectors = np.linalg.eigh(transformed)
    positive_indices = [index for index, eigenvalue in enumerate(eigenvalues) if eigenvalue > EPS]
    if not positive_indices:
        return None

    critical_index = max(positive_indices, key=lambda index: float(eigenvalues[index]))
    eigenvalue = float(eigenvalues[critical_index])
    physical_vector = inverse_sqrt_linear @ eigenvectors[:, critical_index]
    modal_weights = np.abs(physical_vector)
    weight_sum = float(np.sum(modal_weights))
    composition = []
    if weight_sum > EPS:
        composition = [
            {
                "mode": mode.label,
                "weight": float(weight / weight_sum),
            }
            for mode, weight in sorted(
                zip(modes, modal_weights),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            if weight > EPS
        ]
    return {
        "factor": 1.0 / eigenvalue,
        "eigenvalue": eigenvalue,
        "mode_composition": composition[:4],
        **metadata,
    }


def _web_ritz_buckling(
    panel: S3PanelInput,
    config: S3SolverConfig,
    compression_demand: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Return a web-surface Ritz factor for axial web compression and shear."""

    modes = _web_ritz_modes(panel, config, float(compression_demand["stress"]))
    if not modes:
        return None

    linear = np.diag([mode.linear_stiffness for mode in modes])
    geometric = np.diag([mode.geometric_stiffness for mode in modes])
    signed_shear_resultant = panel.shear_stress * panel.web_thickness
    coupled_terms = 0
    if abs(signed_shear_resultant) > EPS:
        rows, columns = np.triu_indices(len(modes), 1)
        coupling = signed_shear_resultant * _shear_geometric_integrals(
            panel.length, panel.stiffener_height, modes, rows, columns
        )
        kept = np.abs(coupling) > EPS
        rows, columns, coupling = rows[kept], columns[kept], coupling[kept]
        geometric[rows, columns] += coupling
        geometric[columns, rows] += coupling
        coupled_terms = len(rows)

    return _ritz_factor_summary(
        linear,
        geometric,
        modes,
        {
            "family": "web",
            "signed_shear_resultant": signed_shear_resultant,
            "coupled_terms": coupled_terms,
            "mode_count": len(modes),
            "longitudinal_modes": list(config.web_longitudinal_modes),
            "depth_modes": list(config.web_depth_modes),
            "surface": {
                "length": panel.length,
                "depth": panel.stiffener_height,
                "thickness": panel.web_thickness,
            },
            "compression_demand": compression_demand,
        },
    )


def _stiffener_web_reference_compression(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    config: S3SolverConfig,
) -> dict[str, Any]:
    """Return reference web-edge compression for the local web check.

    The axial stress of the section is increased or relieved at the web root
    and tip by the bending of a sniped stiffener, whose axial force enters at
    the plate mid-plane (see :func:`_sniped_stiffener_moments`; first-order
    moment at the end).  ``web_local_sniped_eccentricity_factor`` scales that
    moment, so it can be disabled for comparison.
    """

    effective_axial = _stiffener_effective_axial_stress(
        panel,
        gross_section,
        stiffener_section,
        1.0,
    )
    web_local_sniped_factor = max(float(config.web_local_sniped_eccentricity_factor), 0.0)
    eccentricity = float(stiffener_section.centroid_from_plate_midplane)
    web_coordinates = {
        "root": 0.5 * panel.plate_thickness,
        "tip": 0.5 * panel.plate_thickness + panel.stiffener_height,
    }

    def envelope(transverse: float) -> tuple[float, dict[str, float], dict[str, float]]:
        moment = (
            web_local_sniped_factor
            * (
                panel.axial_stress * gross_section.area
                - panel.poisson_ratio * transverse * stiffener_section.plate_area
            )
            * eccentricity
            if panel.stiffener_boundary == "Sniped"
            else 0.0
        )
        axial_stress = float(effective_axial["force_stress"]) + stiffener_share * transverse
        edge_bending = {
            edge: moment * (eccentricity - coordinate) / max(stiffener_section.inertia_x, EPS)
            for edge, coordinate in web_coordinates.items()
        }
        return (
            moment,
            edge_bending,
            {edge: _largest_stress(axial_stress + bending, 0.0) for edge, bending in edge_bending.items()},
        )

    # The buckles are short: the end with the higher compression counts.
    stiffener_share = _transverse_strain_shares(panel, stiffener_section)[0]
    moment, edge_bending, edge_compression = max(
        (envelope(transverse) for transverse in (panel.transverse_stress_1, panel.transverse_stress_2)),
        key=lambda item: max(item[2].values()),
    )
    controlling_edge = max(edge_compression, key=edge_compression.get)
    return {
        "stress": _largest_stress(*(
            value
            for transverse in (panel.transverse_stress_1, panel.transverse_stress_2)
            for value in envelope(transverse)[2].values()
        )),
        "source": "stiffener-section-axial-plus-configured-sniped-web-edge-envelope",
        "controlling_edge": controlling_edge,
        "edge_compression": edge_compression,
        "edge_bending_stress": edge_bending,
        "effective_axial_stress": effective_axial,
        "web_local_sniped_eccentricity_factor": web_local_sniped_factor,
        "applied_sniped_eccentricity_moment": moment,
    }


def _stiffener_web_local_buckling(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    config: S3SolverConfig,
) -> dict[str, Any] | None:
    """Return an open-profile web compression-shear candidate.

    The web is treated as a long simply supported plate strip under a reference
    web-edge compression envelope and panel shear.  The candidate keeps the
    full PULS web/stiffener stress redistribution out of scope, but the explicit
    interaction avoids treating tall loaded webs as compression-only strips.
    """

    compression_demand = _stiffener_web_reference_compression(
        panel,
        gross_section,
        stiffener_section,
        config,
    )
    compression = float(compression_demand["stress"])
    compression_factor = None
    compression_critical_stress = None
    compression_coefficient = 4.0
    if not compression <= EPS:
        elastic_reference = (
            math.pi**2
            * panel.elastic_modulus
            / (12.0 * (1.0 - panel.poisson_ratio**2))
            * (panel.web_thickness / panel.stiffener_height) ** 2
        )
        compression_critical_stress = compression_coefficient * elastic_reference
        compression_factor = compression_critical_stress / compression

    shear = _plate_strip_shear_buckling(
        panel,
        panel.length,
        panel.stiffener_height,
        panel.web_thickness,
        panel.shear_stress,
        config.s3_shear_buckling_capacity_factor,
    )
    web_ritz = _web_ritz_buckling(panel, config, compression_demand)
    factor_rows = [
        factor
        for factor in (
            compression_factor,
            None if shear is None else shear["factor"],
        )
        if factor is not None
    ]
    if not factor_rows:
        return None
    if not all(EPS < factor < math.inf for factor in factor_rows):
        return {"factor": math.nan}

    exponent = max(config.web_shear_interaction_exponent, EPS)
    interaction_usage = sum((1.0 / factor) ** exponent for factor in factor_rows) ** (1.0 / exponent)
    approximation_notes = [
        "web modeled as an isolated simply supported compression-shear strip",
        "S3 web buckling load shedding with plate, flange, and torsional displacement fields is not reproduced",
    ]
    return {
        "factor": 1.0 / max(interaction_usage, EPS),
        "critical_stress": compression_critical_stress,
        "coefficient": compression_coefficient,
        "compression_demand": compression_demand,
        "compression_factor": compression_factor,
        "shear_factor": None if shear is None else shear["factor"],
        "shear_critical_stress": None if shear is None else shear["critical_stress"],
        "shear_coefficient": None if shear is None else shear["coefficient"],
        "interaction_exponent": exponent,
        "factor_source": "strip-compression-shear-interaction",
        "web_ritz": web_ritz,
        "coverage": "reduced-strip-approximation",
        "approximation_notes": approximation_notes,
    }


def _local_plate_web_interaction(
    plate_shear: Mapping[str, Any] | None,
    web_local: Mapping[str, Any] | None,
    config: S3SolverConfig,
) -> dict[str, Any] | None:
    """Return a reduced mixed local interaction for plate and web response.

    The public S3 description treats panel failure as a mixed local stiffened
    response with load shedding between plating and primary stiffeners.  The
    first reduced solver still has separate plate-shear and web-local
    candidates, so this explicit interaction candidate keeps those concurrent
    local shear usages visible while the full coupled displacement family is
    not yet implemented.  The default exponent is intentionally below the
    quadratic von-Mises-like value because the reduced candidates are already
    post-processed local capacities rather than independent stress components.
    """

    if plate_shear is None or web_local is None:
        return None
    plate_factor = _optional_float(plate_shear.get("factor"))
    web_factor = _optional_float(web_local.get("factor"))
    if (
        plate_factor is None
        or web_factor is None
        or plate_factor <= EPS
        or web_factor <= EPS
    ):
        return None

    exponent = max(config.local_plate_web_interaction_exponent, EPS)
    plate_usage = 1.0 / plate_factor
    web_usage = 1.0 / web_factor
    interaction_usage = (
        plate_usage**exponent + web_usage**exponent
    ) ** (1.0 / exponent)
    return {
        "factor": 1.0 / max(interaction_usage, EPS),
        "interaction_usage": interaction_usage,
        "interaction_exponent": exponent,
        "plate_shear_factor": plate_factor,
        "plate_shear_usage": plate_usage,
        "web_local_factor": web_factor,
        "web_local_usage": web_usage,
        "factor_source": "plate-shear-web-local-usage-interaction",
        "coverage": "reduced-local-interaction",
        "approximation_notes": [
            "mixed local interaction keeps separate plate-shear and web-local reduced candidates",
            "full S3 plate, web, flange, and torsional local displacement coupling is not reproduced",
        ],
    }


def _stiffener_torsional_buckling(
    panel: S3PanelInput,
    config: S3SolverConfig | None = None,
) -> dict[str, float] | None:
    """Return the tripping candidate of the stiffener.

    The lowest factor of one half-wave number under the mean stress
    (:func:`_stiffener_torsional_reference`) and, where the stress varies along
    the span or over the height, of the coupled half-waves under the real
    stresses with the lateral pressure held (:class:`_CoupledTripping`).  The
    factor is NaN when a value on the way is not a number.
    """

    try:
        return _lowest_torsional_buckling(panel, config or S3SolverConfig())
    except (_NotANumber, np.linalg.LinAlgError):
        return {"factor": math.nan}


def _lowest_torsional_buckling(panel: S3PanelInput, config: S3SolverConfig) -> dict[str, float] | None:
    """Return the value of :func:`_stiffener_torsional_buckling`."""

    compression = _tripping_mean_compression(panel, build_section_properties(panel))
    single = None
    if not compression <= EPS:
        reference = _stiffener_torsional_reference(panel, config)
        single = {"factor": reference["critical_stress"] / compression, **reference}
        if not 0.0 < single["factor"] < math.inf:
            raise _NotANumber
    model = _coupled_tripping(panel)
    if model is None:
        return single
    if single is not None:
        upper = single["factor"]
    else:
        # Beyond yield of the plate under its mean stress no factor matters.
        nominal = _stress_von_mises(panel.axial_stress, panel.mean_transverse_stress, panel.shear_stress)
        upper = min(config.max_load_factor, panel.yield_stress_plate / max(nominal, EPS))
    coupled = model.factor(upper, _tripping_pressure_signs(panel, config), config.torsional_restraint_factor)
    if coupled is None:
        return single
    factor, half_waves = coupled
    return {
        **_stiffener_torsional_reference(panel, config),
        # Zero (tripped by the pressure alone) must stay a candidate of the elastic factors.
        "factor": max(factor, UNDETERMINED_FACTOR) if factor == factor else factor,
        "critical_stress": factor * compression,
        "effective_length": panel.length / half_waves,
        "half_waves": half_waves,
    }


def _strip_wave_numbers(target: np.ndarray, spacing: float, alike: bool) -> np.ndarray:
    """Return squared wave numbers across a plate strip, among them the ones nearest below and above ``target``.

    Neighbouring stiffeners that rotate in opposite directions bend the plate
    in 1, 3, 5 ... half-waves between them, ``alike`` in 2, 4, 6 ...  One
    half-wave is always included: such a plate has buckled in any case.  First
    axis of the result: the candidates.
    """

    if np.all(target <= (math.pi / spacing) ** 2):
        # The buckling load rises from one half-wave on.
        return np.full((1, *np.shape(target)), (math.pi / spacing) ** 2)
    first = 2.0 if alike else 1.0
    waves = np.sqrt(np.maximum(target, 0.0)) * spacing / math.pi
    below = first + 2.0 * np.floor(np.maximum(waves - first, 0.0) / 2.0)
    return np.square(np.stack([np.ones_like(below), below, below + 2.0]) * math.pi / spacing)


def _strip_transverse_buckling_force(
    rigidity: float, spacing: float, wave_numbers: np.ndarray, alike: bool = False
) -> np.ndarray:
    """Return the transverse force per length that buckles the plate strip in the given half-waves along the span."""

    k2 = np.square(wave_numbers)
    across = _strip_wave_numbers(k2, spacing, alike)
    return np.min(rigidity * (k2 + across) ** 2 / across, axis=0)


def _plate_rotational_restraint(
    rigidity: float,
    spacing: float,
    wave_numbers: np.ndarray,
    axial_force: float | np.ndarray,
    transverse_force: float | np.ndarray,
    alike: bool = False,
) -> np.ndarray:
    """Return the moment per unit rotation that the plate on both sides gives the stiffener.

    Exact solution of the plate strip between two hinged stiffener lines that
    rotate as ``sin(k x)``, neighbours in opposite directions (or ``alike``),
    under the membrane forces per length ``axial_force`` and
    ``transverse_force`` (compression positive).  With ``q1``, ``q2`` the
    roots of ``D q^2 + (N_y - 2 D k^2) q + D k^4 - N_x k^2 = 0`` and
    ``h(q) = sqrt(q) tanh(sqrt(q) s / 2)`` (``alike``: coth)

        c = 2 D (q1 - q2) / (h(q1) - h(q2)),

    ``4 D / s`` without load for long waves.  It is zero at the buckling load
    of the simply supported plate in this half-wave along the span,
    ``N_x k^2 + N_y (n pi/s)^2 = D (k^2 + (n pi/s)^2)^2``, and stays zero beyond
    it: a buckled plate does not hold the stiffener.  In half-waves along the
    span that are short against ``s`` the plate buckles with several half-waves
    ``n`` across first (:func:`_strip_wave_numbers`).
    """

    k2 = np.square(wave_numbers)
    unloaded = (math.pi / spacing) ** 2
    mean = k2 - 0.5 * transverse_force / rigidity
    half = np.sqrt(np.asarray(mean**2 - k2**2 + axial_force * k2 / rigidity, dtype=complex))
    # The divided difference of the analytic h has no singularity at q1 = q2.
    step = 1.0e-4 * (unloaded + np.abs(mean))
    half = np.where(np.abs(half) < step, step, half)

    def h(q: np.ndarray) -> np.ndarray:
        root = np.sqrt(q)
        argument = 0.5 * spacing * root
        flat = argument.real > 300.0
        tanh = np.where(flat, 1.0, np.tanh(np.where(flat, 0.0, argument)))
        if not alike:
            return root * tanh
        small = np.abs(argument) < 1.0e-6
        return np.where(small, 2.0 / spacing, root / np.where(small, 1.0, tanh))

    first, second = h(np.stack([mean + half, mean - half]))
    difference = first - second
    with np.errstate(divide="ignore", invalid="ignore"):
        restraint = (4.0 * rigidity * half / difference).real
    # In the full shape: the candidates come on an axis of their own.
    across = _strip_wave_numbers(np.broadcast_to(-mean, half.shape), spacing, alike)
    buckled = np.any(axial_force * k2 + transverse_force * across >= rigidity * (k2 + across) ** 2, axis=0)
    return np.where(buckled, 0.0, np.maximum(restraint, 0.0))


def _cubic_shape(length: float, y: np.ndarray) -> np.ndarray:
    """Return the cubic interpolation at y = 0 ... 1 of value and slope at both ends of a strip, one row per place."""

    return np.array(
        [1 - 3 * y**2 + 2 * y**3, length * (y - 2 * y**2 + y**3), 3 * y**2 - 2 * y**3, length * (y**3 - y**2)]
    ).T


def _tripping_matrices(
    panel: S3PanelInput,
    wave_numbers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool, dict[str, np.ndarray | float]]:
    """Return stiffness and work of a unit stress of a stiffener without rotational restraint.

    Unknown amplitudes of ``sin(k x)``: rotation of the plate at the
    stiffener, sideways movement and twist of the flange at its
    mid-thickness, vertical movement of the stiffener line, sideways movement
    and slope of the web at mid-height.  The web is a plate of its clear
    height in two strips, cubic in each; half of the plate and of the flange
    thickness are rigid.  The flange bends sideways together with the
    axial strain this causes in the whole section (unsymmetric bending), so a
    one-sided flange also moves the stiffener vertically.  The third value
    tells whether the flange is one-sided.

    The last value holds, without the wave numbers, the work of the stresses
    of a beam with the axial stress ``s(x)`` in the stiffener and the moment
    ``M(x)`` (flange compression positive), for :class:`_CoupledTripping`:
    ``axial`` and ``bending`` of the longitudinal stress ``s`` and
    ``M (z - z_c) / I``; ``axial_shear`` and ``bending_shear`` of the shear flow
    in the web that balances ``s'`` and ``M'`` (first index: slope along x);
    ``vertical`` of the vertical stress in the web that balances the change of
    this shear flow, ``M''``: the load comes from the plate.
    """

    nu, modulus = panel.poisson_ratio, panel.elastic_modulus
    height, web, plate = panel.stiffener_height, panel.web_thickness, panel.plate_thickness
    flanged = panel.stiffener_type != "Flatbar" and panel.flange_width > 0.0 and panel.flange_thickness > 0.0
    width, flange = (panel.flange_width, panel.flange_thickness) if flanged else (0.0, 0.0)
    one_sided = flanged and panel.stiffener_type != "T-bar"

    flange_area = width * flange
    # First and second moment of the flange about the web line.
    first = 0.5 * flange_area * (width - web) if one_sided else 0.0
    second = (
        flange * ((width - 0.5 * web) ** 3 + (0.5 * web) ** 3) / 3.0
        if one_sided
        else flange_area * width**2 / 12.0
    )
    levels = np.array([0.0, 0.5 * (plate + height), 0.5 * (plate + flange) + height])
    areas = np.array([panel.stiffener_spacing * plate, height * web, flange_area])
    area = float(areas.sum())
    centroid = float(areas @ levels) / area
    inertia = float(areas @ (levels - centroid) ** 2) + (
        panel.stiffener_spacing * plate**3 + web * height**3 + width * flange**3
    ) / 12.0
    flange_torsion = 0.0
    if flanged:
        long_side, short_side = max(width, flange), min(width, flange)
        ratio = short_side / long_side
        flange_torsion = long_side * short_side**3 / 3.0 * (1.0 - 0.63 * ratio * (1.0 - ratio**4 / 12.0))

    points, weights = np.polynomial.legendre.leggauss(5)
    y, weights = 0.5 * (points + 1.0), 0.25 * height * weights
    strip = 0.5 * height
    shape = _cubic_shape(strip, y).T
    slope = np.array(
        [6 * (y**2 - y), strip * (1 - 4 * y + 3 * y**2), 6 * (y - y**2), strip * (3 * y**2 - 2 * y)]
    ) / strip
    curvature = np.array([12 * y - 6, strip * (6 * y - 4), 6 - 12 * y, strip * (6 * y - 2)]) / strip**2
    # Movement and slope at root, mid-height and top from the unknowns.
    levels_of_web = np.zeros((6, 6))
    levels_of_web[0, 0], levels_of_web[1, 0] = 0.5 * plate, 1.0
    levels_of_web[2, 4] = levels_of_web[3, 5] = 1.0
    levels_of_web[4, 1], levels_of_web[4, 2], levels_of_web[5, 2] = 1.0, -0.5 * flange, 1.0

    def over_height(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        integral = (left * weights) @ right.T
        return sum(ends.T @ integral @ ends for ends in (levels_of_web[:4], levels_of_web[2:]))

    bending, twisting, sideways = (over_height(item, item) for item in (curvature, slope, shape))
    mixed = over_height(shape, curvature)
    rigidity = modulus * web**3 / (12.0 * (1.0 - nu**2))
    k2 = np.square(wave_numbers)[:, None, None]
    section = np.zeros((6, 6))
    section[1, 1] = second - first**2 / area
    section[1, 3] = section[3, 1] = first * (levels[2] - centroid)
    section[3, 3] = inertia
    twist = np.zeros((6, 6))
    twist[2, 2] = modulus / (2.0 * (1.0 + nu)) * flange_torsion
    stiffness = (
        rigidity * (bending - nu * k2 * (mixed + mixed.T) + k2**2 * sideways + 2.0 * (1.0 - nu) * k2 * twisting)
        + modulus * k2**2 * section
        + k2 * twist
    )
    work = web * sideways
    work[1, 1] += flange_area
    work[2, 2] += second
    work[2, 3] -= first
    work[3, 2] -= first
    work[3, 3] += area

    # Fibres of the web in both strips; area and first moment about the
    # centroid of what lies above them, and the integral of the latter.
    top = 0.5 * plate + height
    lever = levels[2] - centroid
    above, moment, vertical, position = [], [], [], []
    for start in (0.0, strip):
        z = 0.5 * plate + start + strip * y
        rest = top - z
        above.append(web * rest + flange_area)
        moment.append(web * rest * (0.5 * (top + z) - centroid) + flange_area * lever)
        vertical.append(web * rest**2 * ((2.0 * top + z) / 6.0 - 0.5 * centroid) + flange_area * lever * rest)
        position.append(z - centroid)

    def weighted(left: np.ndarray, values: Sequence[np.ndarray], right: np.ndarray) -> np.ndarray:
        return sum(
            ends.T @ ((left * weights * value) @ right.T) @ ends
            for ends, value in zip((levels_of_web[:4], levels_of_web[2:]), values)
        )

    bending_work = web * weighted(shape, position, shape)
    bending_work[1, 1] += flange_area * lever
    bending_work[2, 2] += second * lever
    bending_work[2, 3] -= first * lever
    bending_work[3, 2] -= first * lever
    varying = {
        "axial": work,
        "bending": bending_work / inertia,
        "axial_shear": weighted(shape, above, slope),
        "bending_shear": weighted(shape, moment, slope) / inertia,
        "vertical": weighted(slope, vertical, slope) / inertia,
        "plate_level": -centroid / inertia,
        # Sideways movement of the web from the root to the top, nine places.
        "web_movement": np.concatenate([_cubic_shape(strip, part) @ ends for ends, part in (
            (levels_of_web[:4], np.array([0.0, 0.25, 0.5, 0.75])),
            (levels_of_web[2:], np.array([0.0, 0.25, 0.5, 0.75, 1.0])),
        )]),
    }
    return stiffness, k2 * work, one_sided, varying


class _TrippingShapes(NamedTuple):
    """Shapes over the height for every half-wave number, see :func:`_tripping_critical_stress`."""

    unit: np.ndarray
    vectors: np.ndarray
    energy: np.ndarray
    moved: np.ndarray
    web: np.ndarray

    def only(self, waves: np.ndarray | slice) -> "_TrippingShapes":
        """Return the shapes of some of the half-wave numbers."""

        return _TrippingShapes(*(values[waves] for values in self))

    def flange_share(self, restraint: np.ndarray) -> np.ndarray:
        """Return the sideways movement at the top of the web relative to the largest over its height.

        1 in tripping; small where the web bulges between plate and flange.
        """

        a, b, _ = self.shares(restraint)
        return self._flange_share(a, b)

    def _flange_share(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        movement = np.abs(self.web[:, :, 0] + a[..., None] * self.web[:, :, 1] + b[..., None] * self.web[:, :, 2])
        return movement[..., -1] / np.max(movement, axis=-1)

    def shares(self, restraint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the shares of the second and third vector and the rotation of the plate."""

        loss = 1.0 + restraint * self.unit[:, 0, 0]
        a = -restraint * self.unit[:, 0, 1] / loss
        free_rotation = self.vectors[:, 0, 0] + a * self.vectors[:, 0, 1]
        return a, -restraint * free_rotation / loss, free_rotation / loss

    @staticmethod
    def quadratic(form: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (
            form[:, 0, 0] + a * a * form[:, 1, 1] + b * b * form[:, 2, 2]
            + 2.0 * (a * form[:, 0, 1] + b * form[:, 0, 2] + a * b * form[:, 1, 2])
        )

    def critical(self, restraint: np.ndarray) -> np.ndarray:
        a, b, rotation = self.shares(restraint)
        return (self.quadratic(self.energy, a, b) + restraint * rotation**2) / self.quadratic(self.moved, a, b)


def _tripping_critical_stress(
    stiffness: np.ndarray, work: np.ndarray, web_movement: np.ndarray
) -> _TrippingShapes:
    """Return the shapes that give the critical stress as a function of the rotational restraint.

    ``stiffness`` is without restraint; the last axis of the restraint and of
    the result is the half-wave number.  The stress is the Rayleigh quotient of
    the shape under a sideways force at the flange after one inverse
    iteration.  The vertical movement follows statically (its own inertia term
    is left out of the iteration), so the shape does not drift into column
    buckling, which has its own factor.

    The restraint ``c`` is a rank-one change of the stiffness.  With ``p0`` and
    ``p1`` the responses to a unit moment at the root and a unit force at the
    flange, the static shape is ``p1 + a p0`` and the iterated one
    ``u1 + a u0 + b p0``, ``u`` being the responses to the inertia forces of
    ``p``: three fixed vectors for every half-wave number.
    """

    inverse = np.linalg.inv(stiffness)
    sideways = work.copy()
    sideways[:, 3, :] = sideways[:, :, 3] = 0.0
    unit = inverse[:, :, :2]
    iterated = inverse @ (sideways @ unit)
    vectors = np.stack([iterated[:, :, 1], iterated[:, :, 0], unit[:, :, 0]], axis=2)
    energy, moved = (np.swapaxes(vectors, 1, 2) @ matrix @ vectors for matrix in (stiffness, work))
    return _TrippingShapes(unit, vectors, energy, moved, web_movement @ vectors)


def _tripping_half_wave_count(panel: S3PanelInput) -> int:
    """Return the number of half-waves over the span: the shortest is two thirds of the web height."""

    return max(3, math.ceil(1.5 * panel.length / panel.stiffener_height))


@lru_cache(maxsize=32)
def _tripping_stresses(panel: S3PanelInput, stiffener_stress: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the critical stiffener stress for 1, 2, 3 ... half-waves over the span.

    The shortest half-wave is two thirds of the web height: shorter ones are
    buckling of the web, not tripping, and never lower.

    ``panel`` holds the applied stresses at load factor 1 and
    ``stiffener_stress`` the compression of the stiffener there.  The plate
    loses its stiffness with the same load factor: for every half-wave number
    the root of ``critical stress(plate at the factor) = factor x stress`` is
    found.  The left side falls and the right side rises, so there is one.  The
    second array has the critical stresses for the plate as it is at the lowest
    root: equal there, higher for the other half-wave numbers; the third array
    has the :meth:`_TrippingShapes.flange_share` of their shapes.

    Shear uses up the plate like the interaction ``s / s_cr + (tau / tau_cr)^2``
    of long plates: it is entered as the transverse compression with the same
    share of the buckling load.  Transverse stress that varies along the span
    counts with the mean of the most compressed half-wave.

    Without compression in the stiffener (it can still get some from a buckled
    plate) the limit of a small compression is used: no restraint if the plate
    has any compression or shear, otherwise that of the unloaded plate.
    """

    length, spacing, plate = panel.length, panel.stiffener_spacing, panel.plate_thickness
    count = _tripping_half_wave_count(panel)
    waves = np.arange(1, count + 1)
    k = waves * math.pi / length
    stiffness, work, one_sided, varying = _tripping_matrices(panel, k)
    rigidity = _plate_bending_rigidity(panel)
    ends = (panel.transverse_stress_1, panel.transverse_stress_2)
    transverse = max(ends) + (panel.mean_transverse_stress - max(ends)) / waves
    shear = _plate_strip_shear_buckling(panel, length, spacing, plate, panel.shear_stress)
    shear_share = 0.0 if shear is None else 1.0 / shear["factor"] ** 2
    plate_buckling = {alike: _strip_transverse_buckling_force(rigidity, spacing, k, alike) for alike in (False, True)}

    cases = []
    for alike in (False, True) if one_sided else (False,):
        case = stiffness.copy()
        if not alike:
            # Neighbouring stiffeners move opposite ways: the plate bends as a beam between them.
            case[:, 3, 3] += 24.0 * rigidity / spacing**3
        cases.append((alike, _tripping_critical_stress(case, work, varying["web_movement"])))

    def restraint_at(factor: np.ndarray, alike: bool) -> np.ndarray:
        return _plate_rotational_restraint(
            rigidity,
            spacing,
            k,
            factor * panel.axial_stress * plate,
            factor * transverse * plate + factor**2 * shear_share * plate_buckling[alike],
            alike,
        )

    def critical(factor: np.ndarray | None) -> np.ndarray:
        values = []
        for alike, stress in cases:
            restraint = (
                np.full((1, count), 1.0e9 * rigidity / spacing) if factor is None else restraint_at(factor, alike)
            )
            values.append(stress.critical(restraint))
        if np.isnan(values).any():
            raise _NotANumber
        return np.min(values, axis=0)

    def flange_share(factor: float | None) -> np.ndarray:
        return np.max(
            [
                stress.flange_share(
                    np.zeros(count) if factor is None else restraint_at(np.full((1, count), factor), alike)[0]
                )
                for alike, stress in cases
            ],
            axis=0,
        )

    if stiffener_stress <= EPS:
        loaded = panel.axial_stress > EPS or max(ends) > EPS or shear is not None
        if not loaded:
            result = critical(np.zeros((1, count)))[0]
        else:
            result = np.min([stress.critical(np.zeros(count)) for _, stress in cases], axis=0)
        share = flange_share(None if loaded else 0.0)
        for item in (result, share):
            item.setflags(write=False)
        return result, result, share

    low, high = np.zeros(count), critical(None)[0] / stiffener_stress
    parts = np.arange(1, 16)[:, None] / 16.0
    columns = np.arange(count)
    for _ in range(8):
        factors = low + (high - low) * parts
        below = np.sum(critical(factors) > factors * stiffener_stress, axis=0)
        grid = np.vstack([low, factors, high])
        low, high = grid[below, columns], grid[below + 1, columns]
    result = low * stiffener_stress
    lowest = int(np.argmin(low))
    together = critical(np.full((1, count), low[lowest]))[0]
    together[lowest] = result[lowest]
    share = flange_share(float(low[lowest]))
    for item in (result, together, share):
        item.setflags(write=False)
    return result, together, share


class _PlasticMoment(NamedTuple):
    """Moment that a plastic hinge adds to the elastic moments of a continuous stiffener, see :func:`_move_moments`."""

    # Moment at the frames, flange compression positive.
    end: float
    # Hinges at both frames, or one at midspan.
    at_frames: bool

    def shape(self, parameter: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the moment at x / L and its derivative by x / L for ``end`` = 1.

        There is no lateral load: ``M'' + (N / EI) M = 0`` between the hinges,
        ``u`` as in :func:`_beam_column_shapes`.  Hinges at the frames: equal
        end moments, ``cos(u z) / cos(u)`` with ``z = 1 - 2 x / L``.  Hinge at
        midspan: the section does not rotate at the frames, so the shear force
        there is that of the pressure alone and ``M' = 0``: ``cos(2 u x / L)``
        up to midspan, the same from the other frame.  cosh in axial tension.
        """

        u = abs(parameter)
        if self.at_frames:
            slope = 2.0 * u * (math.tan(u) if parameter > 0.0 else -math.tanh(u))
            return _beam_column_shapes(parameter, x)[0], slope * _beam_column_end_difference_shape(parameter, x)
        place = 2.0 * u * np.minimum(x, 1.0 - x)
        slope = np.where(x <= 0.5, 2.0 * u, -2.0 * u)
        if parameter > 0.0:
            return np.cos(place), -slope * np.sin(place)
        return np.cosh(place), slope * np.sinh(place)

    def kink(self, parameter: float) -> float:
        """Return the step of the slope of :meth:`shape` at the hinge at midspan, from the axial force and the angle there."""

        return 0.0 if self.at_frames else -2.0 * float(self.shape(parameter, np.asarray(0.5))[1])


def _moment_growth_parameter(
    panel: S3PanelInput, section: S3SectionProperties, load_factor: float, column_force: float | None = None
) -> float:
    """Return ``u`` of :func:`_beam_column_shapes` for the applied axial force, Euler force without ``column_force``."""

    if column_force is None:
        column_force = math.pi**2 * panel.elastic_modulus * section.inertia_x / panel.length**2
    force = load_factor * panel.axial_stress * section.area
    ratio = min(force / column_force, 1.0 - 1.0e-6)
    return math.copysign(0.5 * math.pi * math.sqrt(abs(ratio)), ratio)


def _stiffener_moment_field(
    panel: S3PanelInput,
    section: S3SectionProperties,
    load_factor: float,
    pressure_sign: float,
    x: np.ndarray,
    plastic: _PlasticMoment | None = None,
    column_force: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the moment of the stiffener with its plating at x / L and its first two derivatives by x.

    Flange compression positive.  Moment of the lateral pressure
    (``pressure_sign`` 1 on the plate side, -1 on the stiffener side, 0
    absent), amplified by the axial force as in
    :func:`_continuous_stiffener_yield_ratios` and
    :func:`_sniped_stiffener_yield_ratios`.  Sniped stiffeners also have the
    moments of the eccentric axial force and of the released transverse strain.
    With ``column_force`` they grow along the span as in the check of yield;
    without it, for the elastic factor, they are first order as in
    :func:`_elastic_flange_stress`.  An axial tension at the plate compresses the flange.  That is in the
    stress check and left out here, as in the mode of one half-wave number
    (:func:`_stiffener_torsional_reference`): a panel that would trip from it
    (flat bar 400 x 7, 0.96 of the load) carried 1.22 times the load in finite
    elements without reaching its maximum.

    ``plastic`` is added to the moment of the pressure of a continuous
    stiffener; the force at the kink of a hinge at midspan is not in the second
    derivative.  ``column_force`` as in :func:`_moment_growth_parameter`.
    """

    length = panel.length
    force = load_factor * panel.axial_stress * section.area
    parameter = _moment_growth_parameter(panel, section, load_factor, column_force)
    square = 4.0 * math.copysign(parameter**2, parameter)
    pressure = pressure_sign * panel.pressure * panel.width
    odd = _beam_column_end_difference_shape(parameter, x)
    if panel.stiffener_boundary == "Cont":
        largest = -pressure * length**2 / 12.0
        shape = _clamped_beam_column_shape(parameter, x)
        field = largest * shape, largest * 6.0 * odd / length, -largest * (square * shape + 12.0) / length**2
        if plastic is None:
            return field
        added, slope = plastic.shape(parameter, x)
        return (
            field[0] + plastic.end * added,
            field[1] + plastic.end * slope / length,
            field[2] - plastic.end * square * added / length**2,
        )

    eccentricity = section.centroid_from_plate_midplane
    release = load_factor * panel.poisson_ratio * section.plate_area * eccentricity
    ends = [
        release * transverse - max(force, 0.0) * eccentricity
        for transverse in (panel.transverse_stress_1, panel.transverse_stress_2)
    ]
    even, share = _beam_column_shapes(parameter, x)
    midspan = -pressure * length**2 / 8.0
    slope = 4.0 * odd
    if abs(parameter) > 1.0e-4:
        u = abs(parameter)
        midspan *= 2.0 * abs(1.0 / (math.cos(u) if parameter > 0.0 else math.cosh(min(u, 700.0))) - 1.0) / u**2
        slope = slope * (math.tan(u) if parameter > 0.0 else math.tanh(u)) / u
    if column_force is None:
        return (
            ends[0] + (ends[1] - ends[0]) * x + midspan * share,
            (ends[1] - ends[0] - pressure * length**2 / 8.0 * slope) / length,
            pressure * even,
        )
    mean, half = 0.5 * (ends[0] + ends[1]), 0.5 * (ends[0] - ends[1])
    own = mean * even + half * odd
    even_slope, odd_slope = 0.0, 2.0
    if abs(parameter) > 1.0e-4:
        tangent = math.tan(u) if parameter > 0.0 else -math.tanh(u)
        even_slope, odd_slope = 2.0 * u * tangent, 2.0 * u / abs(tangent)
    return (
        own + midspan * share,
        (mean * even_slope * odd - half * odd_slope * even - pressure * length**2 / 8.0 * slope) / length,
        pressure * even - square * own / length**2,
    )


@lru_cache(maxsize=256)
def _gauss_stations(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return places and weights for the integral from 0 to 1."""

    points, weights = np.polynomial.legendre.leggauss(count)
    return 0.5 * (points + 1.0), 0.5 * weights


class _TrippingState(NamedTuple):
    """Matrices of :class:`_CoupledTripping` at one load factor and direction of the pressure."""

    # Restraint from the plate for neighbours moving opposite and alike: place, half-wave number.
    restraints: list[np.ndarray]
    # For these and every group of half-wave numbers that couple: their indices, stiffness with restraint, work of
    # the stresses, work of an axial stress of 1 at one station, share of the flange in the movement.
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    # Axial stress of the stiffener at the stations, one value when it is uniform.
    axial: np.ndarray


# Half-waves per web height in the coupled modes.
COUPLED_HALF_WAVES = 3.0


def _coupled_half_wave_count(panel: S3PanelInput) -> int:
    """Return the number of half-waves of a mode under stresses that vary along the span.

    Such a mode is no sine wave.  Where the moment is largest it can be as
    short as the web is high, and needs shorter half-waves than the buckling of
    one half-wave number.  Three times as many change the lowest factor by less
    than 0.5 %; more only for angles and stocky T-bars whose lowest factor is so
    far beyond yield that the capacity is the same.
    """

    return max(6, math.ceil(COUPLED_HALF_WAVES * panel.length / panel.stiffener_height))


class _CoupledTripping:
    """Tripping of a stiffener whose stress varies along the span and over its height.

    Same stiffener, plate and shapes over the height as
    :func:`_tripping_stresses`, one amplitude ``a_m`` (sideways movement of the
    flange) for every half-wave number.  The stresses are those of the beam:
    axial stress with the transverse stress of the section, moment of
    :func:`_stiffener_moment_field`, and the shear and vertical stresses in the
    web that keep them in equilibrium.  Where they vary the half-waves couple,
    so the mode can gather where the flange is compressed most:

        A(l) a = 0,   A = E + C(l) - G(l),

    ``E`` stiffness, ``G`` work of the stresses at the load factor ``l`` and
    ``C`` the restraint from the plate with the membrane stresses of each
    station.  The factor ``l`` multiplies the in-plane stresses; the lateral
    pressure is held, as everywhere in this solver.
    """

    def __init__(self, panel: S3PanelInput) -> None:
        self.panel = panel
        self.section = build_section_properties(panel)
        length, spacing = panel.length, panel.stiffener_spacing
        count = _coupled_half_wave_count(panel)
        self.all_waves = np.arange(1, count + 1)
        self.all_k = self.all_waves * math.pi / length
        # Imperfect are the half-wave numbers of tripping; in shorter ones the web buckles.
        self.waves = self.all_waves[: _tripping_half_wave_count(panel)]
        self.k = self.all_k[: len(self.waves)]
        stiffness, work, one_sided, self.varying = _tripping_matrices(panel, self.all_k)
        self.rigidity = _plate_bending_rigidity(panel)
        shear = _plate_strip_shear_buckling(panel, length, spacing, panel.plate_thickness, panel.shear_stress)
        self.shear_force = {
            alike: 0.0
            if shear is None
            else _strip_transverse_buckling_force(self.rigidity, spacing, self.all_k, alike) / shear["factor"] ** 2
            for alike in (False, True)
        }
        # With stresses that are symmetric about midspan odd and even half-wave numbers do not couple,
        # and half of the span is enough.
        self.symmetric = symmetric = panel.transverse_stress_1 == panel.transverse_stress_2
        self.blocks = [np.arange(count)[start::2] for start in (0, 1)] if symmetric else [np.arange(count)]
        self.x, weights = _gauss_stations(2 * count + 8)
        places = np.linspace(0.0, 1.0, self.PLACES)
        if symmetric:
            self.x, weights = self.x[: count + 4], 2.0 * weights[: count + 4]
            places = places[: self.PLACES // 2 + 1]
        self.cases = []
        for alike in (False, True) if one_sided else (False,):
            case = stiffness.copy()
            if not alike:
                case[:, 3, 3] += 24.0 * self.rigidity / spacing**3
            shapes = _tripping_critical_stress(case, work, self.varying["web_movement"])
            # The shorter half-waves only sharpen the mode.  One of them alone is local buckling of web or flange,
            # which is not counted with a uniform stress either: its critical stress is raised to the lowest one of
            # tripping where it is below that, whatever the restraint, and so never governs.
            alone = np.stack([
                shapes.critical(np.full(count, restraint * self.rigidity / spacing))
                for restraint in (0.0, *np.logspace(-2.0, 6.0, 17))
            ])
            raised = np.maximum(np.min(np.max(alone, axis=0)[: len(self.waves)]) - np.min(alone, axis=0), 0.0)
            raised[: len(self.waves)] = 0.0
            self.cases.append((alike, [shapes.only(block) for block in self.blocks], raised * self.all_k**2))
        phase = np.outer(self.x, self.all_waves) * math.pi
        scale = np.sqrt(2.0 * weights)[:, None]
        sine, slope = scale * np.sin(phase), scale * self.all_k * np.cos(phase)
        self.waveforms = [(sine[:, block], slope[:, block]) for block in self.blocks]
        self.uniform = [slope.T @ slope for _, slope in self.waveforms]
        self.transverse = panel.transverse_stress_1 + (panel.transverse_stress_2 - panel.transverse_stress_1) * self.x
        self.strain_share = _transverse_strain_shares(panel, self.section)[0]
        # The restraint is calculated at a few places and linear between them.
        self.between = np.stack([np.interp(self.x, places, row) for row in np.eye(len(places))], axis=1)
        self.everywhere = np.concatenate([self.x, places])
        self.transverse_at_places = (
            panel.transverse_stress_1 + (panel.transverse_stress_2 - panel.transverse_stress_1) * places
        )[:, None]
        stations = _CONTINUOUS_STATIONS[: len(_CONTINUOUS_STATIONS) // 2 + 1] if symmetric else _CONTINUOUS_STATIONS
        phase = np.outer(self.all_waves, stations) * math.pi
        curvature = np.square(self.all_k)[:, None] * np.stack([np.sin(phase), np.cos(phase)])
        crests = _tripping_stress_shape(self.waves[:, None], stations)
        self.imperfect = [block[block < len(self.waves)] for block in self.blocks]
        self.curvature = [curvature[:, block] for block in self.blocks]
        self.crests = [crests[waves] for waves in self.imperfect]
        names = ("bending_shear", "axial_shear", "bending", "vertical", "axial")
        self.forms = np.stack([self.varying[name] for name in names])[:, None]
        self.known: dict[tuple[float, float, float | None], _TrippingState] = {}
        self.last_twist: tuple[Any, Any] = (None, None)

    PLACES = 11
    # The load paths of the different imperfections pass the same load factors.
    KEPT_STATES, KEPT_WAVES = 48, 120

    def state(
        self, load_factor: float, pressure_sign: float, also: Sequence[float] = (), column_force: float | None = None
    ) -> _TrippingState:
        """Return the matrices at a load factor.

        ``also`` names the other directions of the pressure that will be asked for at this load: together they
        take little more time than one.
        """

        state = self.known.get((load_factor, pressure_sign, column_force))
        if state is None:
            signs = (pressure_sign, *(sign for sign in also if sign != pressure_sign))
            calculated = self._states(load_factor, signs, column_force=column_force)
            state = calculated[0]
            if len(self.all_waves) <= self.KEPT_WAVES:
                while self.known and len(self.known) + len(signs) > self.KEPT_STATES:
                    del self.known[next(iter(self.known))]
                self.known.update(zip([(load_factor, sign, column_force) for sign in signs], calculated))
        return state

    def _states(
        self,
        load_factor: float,
        pressure_signs: Sequence[float],
        gone: Sequence[np.ndarray] | None = None,
        plastic: _PlasticMoment | None = None,
        column_force: float | None = None,
    ) -> list[_TrippingState]:
        """Return the matrices for every pressure sign.

        ``gone`` tells for every case of neighbours, place and half-wave number where the restraint is left out,
        ``plastic`` is added to the moments, which grow by the axial force up to ``column_force``.
        """

        panel, plate = self.panel, self.panel.plate_thickness
        # First axis of all arrays: the pressure sign.
        moment, moment_slope, moment_curvature = np.stack(
            [
                _stiffener_moment_field(panel, self.section, load_factor, sign, self.everywhere, plastic, column_force)
                for sign in pressure_signs
            ],
            axis=1,
        )
        stations = len(self.x)
        plate_force = (load_factor * panel.axial_stress + self.varying["plate_level"] * moment[:, stations:]) * plate
        moment, moment_slope, moment_curvature = (
            values[:, :stations] for values in (moment, moment_slope, moment_curvature)
        )
        axial = load_factor * (panel.axial_stress + self.strain_share * self.transverse)
        axial_slope = (
            load_factor
            * self.strain_share
            * (panel.transverse_stress_2 - panel.transverse_stress_1)
            / panel.length
        )

        def integral(values: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
            return (left.T * values[..., None, :]) @ right

        # In the order of ``self.forms``.
        fields = [
            (
                integral(moment_slope, slope, sine),
                0.0 if axial_slope == 0.0 else axial_slope * (slope.T @ sine),
                integral(moment, slope, slope),
                integral(moment_curvature, sine, sine),
                axial[0] * uniform if axial_slope == 0.0 else integral(axial, slope, slope),
            )
            for (sine, slope), uniform in zip(self.waveforms, self.uniform)
        ]
        if plastic is not None and not plastic.at_frames:
            kink = plastic.kink(_moment_growth_parameter(panel, self.section, load_factor, column_force))
            for index, block in enumerate(self.blocks):
                midspan = math.sqrt(2.0) * np.sin(0.5 * math.pi * self.all_waves[block])
                bending_shear, axial_shear, bending, vertical, uniform = fields[index]
                vertical = vertical + plastic.end * kink / panel.length**2 * np.outer(midspan, midspan)
                fields[index] = bending_shear, axial_shear, bending, vertical, uniform
        result = [_TrippingState([], [], axial[:1] if axial_slope == 0.0 else axial) for _ in pressure_signs]
        for number, (alike, parts, raised) in enumerate(self.cases):
            restraint = _plate_rotational_restraint(
                self.rigidity,
                panel.stiffener_spacing,
                self.all_k,
                plate_force[:, :, None],
                load_factor * self.transverse_at_places * plate + load_factor**2 * self.shear_force[alike],
                alike,
            )
            if gone is not None:
                restraint = np.where(gone[number], 0.0, restraint)
            for state, values in zip(result, restraint):
                state.restraints.append(values)
            amplitude = np.sqrt(self.between @ restraint)
            for index, (block, shapes) in enumerate(zip(self.blocks, parts)):
                held = amplitude[..., block] * self.waveforms[index][0]
                mean_restraint = np.sum(held**2, axis=1)
                a, b, rotation = shapes.shares(mean_restraint)
                vectors = (
                    shapes.vectors[:, :, 0]
                    + a[..., None] * shapes.vectors[:, :, 1]
                    + b[..., None] * shapes.vectors[:, :, 2]
                )
                vectors[..., 0] = rotation
                flange = vectors[..., 1].copy()
                vectors /= flange[..., None]
                turned = np.swapaxes(vectors, 1, 2)
                stiffness = (np.swapaxes(held, 1, 2) @ held) * (vectors[..., :, None, 0] * vectors[..., None, :, 0])
                diagonal = np.arange(len(block))
                stiffness[:, diagonal, diagonal] += shapes.quadratic(shapes.energy, a, b) / flange**2
                forms = vectors @ self.forms @ turned
                stiffness[:, diagonal, diagonal] += raised[block] * forms[-1][:, diagonal, diagonal]
                work = fields[index][0] * forms[0]
                if axial_slope != 0.0:
                    work += fields[index][1] * forms[1]
                work = work + np.swapaxes(work, 1, 2)
                for values, form in zip(fields[index][2:], forms[2:]):
                    work += values * form
                count = len(self.imperfect[index])
                share = shapes.only(slice(count))._flange_share(a[:, :count], b[:, :count])
                for sign, state in enumerate(result):
                    state.parts.append((block, stiffness[sign], work[sign], forms[-1, sign], share[sign]))
        return result

    def lowest(
        self, load_factor: float, pressure_sign: float, scale: float, also: Sequence[float] = ()
    ) -> tuple[float, int]:
        """Return the lowest eigenvalue of ``A`` relative to its stiffness, and the main half-wave number of its shape."""

        lowest = math.inf, 1
        for block, stiffness, work, _, _ in self.state(load_factor, pressure_sign, also).parts:
            size = 1.0 / np.sqrt(scale * np.diag(stiffness))
            values, shapes = np.linalg.eigh((scale * stiffness - work) * np.outer(size, size))
            if np.isnan(values).any():
                raise _NotANumber
            if values[0] < lowest[0]:
                lowest = float(values[0]), int(self.all_waves[block[np.argmax(np.abs(shapes[:, 0] * size * self.all_k[block]))]])
        return lowest

    def _stays_positive(self, low: float, high: float, pressure_sign: float, scale: float) -> bool:
        """Return whether ``A``, positive at two load factors, is surely positive between them.

        The restraint is the lowest energy of the plate and so a concave
        function of the load factor until the plate has buckled; ``-G`` is
        almost linear.  ``A`` is then above the line between its values at
        both ends.  Where the plate buckles between them, or gets stiff again,
        that holds with the restraint left out at the other end as well.
        """

        ends = [self.state(load, pressure_sign).restraints for load in (low, high)]
        for load, own, other in ((low, *ends), (high, *reversed(ends))):
            gone = [(mine > 0.0) & (its <= 0.0) for mine, its in zip(own, other)]
            if any(np.any(lost) for lost in gone):
                for _, stiffness, work, _, _ in self._states(load, (pressure_sign,), gone)[0].parts:
                    if dpotrf(scale * stiffness - work)[1]:
                        return False
        return True

    def _first_zero(
        self, left: float, low: float, right: float, high: tuple[float, int], pressure_sign: float, scale: float
    ) -> tuple[float, int]:
        """Return a load factor with ``A`` singular between ``left`` (lowest eigenvalue ``low`` > 0) and ``right``.

        The number of negative eigenvalues of ``A`` is zero at the one that is
        returned and not zero just above it.
        """

        (value, waves), side = high, 0
        for _ in range(60):
            if right - left <= 1.0e-10 * right:
                break
            trial = left + low * (right - left) / (low - value)
            trial = min(max(trial, left + 1.0e-3 * (right - left)), right - 1.0e-3 * (right - left))
            found, trial_waves = self.lowest(trial, pressure_sign, scale)
            if found > 0.0:
                left, low = trial, found
                value *= 0.5 if side > 0 else 1.0
                side = 1
            else:
                right, value, waves = trial, found, trial_waves
                low *= 0.5 if side < 0 else 1.0
                side = -1
            if abs(found) < 1.0e-12:
                left = trial
                break
        return left, waves

    def factor(self, upper: float, pressure_signs: Sequence[float], scale: float) -> tuple[float, int] | None:
        """Return the lowest load factor up to ``upper`` with ``A`` singular, and the half-wave number; None without one.

        Zero when the pressure alone makes the stiffener trip, whatever
        in-plane tension does to it.  ``A`` can become positive again above a
        zero: a buckled plate gives no restraint, while tension of the
        stiffener goes on growing.  So positive values at both ends prove
        nothing, and every interval is halved until :meth:`_stays_positive`.
        One that stays undecided at ``SHORTEST_INTERVAL`` counts as a zero.
        """

        found = None
        for sign in pressure_signs:
            also = pressure_signs if found is None else ()
            low, waves = self.lowest(0.0, sign, scale, also)
            if low <= 0.0:
                return 0.0, waves
            high = self.lowest(upper, sign, scale, also)
            if high[0] <= 0.0:
                found = self._first_zero(0.0, low, upper, high, sign, scale)
                upper = found[0]
            open_intervals = [(0.0, low, upper)]
            while open_intervals:
                left, low, right = open_intervals.pop()
                if self._stays_positive(left, right, sign, scale):
                    continue
                middle = 0.5 * (left + right)
                between = self.lowest(middle, sign, scale)
                if between[0] > 0.0 and right - left <= self.SHORTEST_INTERVAL * upper:
                    # Not decided: it counts as a zero.
                    found = left, between[1]
                    upper, open_intervals = left, []
                elif between[0] > 0.0:
                    open_intervals += [(middle, between[0], right), (left, low, middle)]
                else:
                    # Nothing above this zero matters.
                    found = self._first_zero(left, low, middle, between, sign, scale)
                    upper = found[0]
                    open_intervals = [(left, low, upper)]
        return found

    # Relative to the range of the load factor: intervals are halved down to this.
    SHORTEST_INTERVAL = 1.0e-9

    def warping_stress(
        self,
        load_factor: float,
        shed_stress: float,
        pressure_signs: Sequence[float],
        scale: float,
        amplitudes: np.ndarray,
        column_force: float | None = None,
    ) -> dict[float, np.ndarray] | None:
        """Return the envelope of the warping stress at ``_CONTINUOUS_STATIONS``; None when the stiffener has tripped.

        One envelope for every direction of the pressure: the twist grows with
        the moment of that direction and may only be added to that moment.

        ``amplitudes`` are the initial sideways movements of the flange times
        ``E`` and the distance of its edge.  Each half-wave number is imperfect
        on its own, and the largest stress counts: ``(E + C - G) a = G a_0``.
        On the right side axial tension is left out, as for one half-wave
        number: it straightens the stiffener, and the stress of that does not
        reduce the strength.

        Between the outer crests the envelope of the waves counts, as in
        :func:`_tripping_stress_shape`, and nowhere less than the stress itself.

        ``column_force`` is that of the yield check, whose moments these are.
        """

        # The checks at one point of the load path ask for the same twist.
        asked = load_factor, shed_stress, tuple(pressure_signs), scale, amplitudes.tobytes(), column_force
        if self.last_twist[0] == asked:
            return self.last_twist[1]
        self.last_twist = asked, None
        result = {}
        for sign in pressure_signs:
            state = self.state(load_factor, sign, pressure_signs, column_force)
            result[sign] = self._twist(state, shed_stress, scale, amplitudes)
            if result[sign] is None:
                return None
        self.last_twist = asked, result
        return result

    def plastic_warping_stress(
        self,
        load_factor: float,
        shed_stress: float,
        pressure_sign: float,
        scale: float,
        amplitudes: np.ndarray,
        plastic: _PlasticMoment,
        column_force: float | None = None,
    ) -> np.ndarray | None:
        """Return :meth:`warping_stress` of one direction of the pressure with the moment of a plastic hinge added."""

        state = self._states(load_factor, (pressure_sign,), None, plastic, column_force)[0]
        return self._twist(state, shed_stress, scale, amplitudes)

    def _twist(
        self, state: _TrippingState, shed_stress: float, scale: float, amplitudes: np.ndarray
    ) -> np.ndarray | None:
        """Return the envelope of :meth:`warping_stress` for one state, None when the stiffener has tripped."""

        largest = np.zeros(self.crests[0].shape[1])
        axial = state.axial + shed_stress
        for index, (_, stiffness, work, axial_form, share) in enumerate(state.parts):
            index %= len(self.blocks)
            if shed_stress:
                work = work + shed_stress * self.uniform[index] * axial_form
            driving = work
            if len(axial) == 1:
                if axial[0] < 0.0:
                    driving = work - axial[0] * self.uniform[index] * axial_form
            elif np.any(axial < 0.0):
                slope = self.waveforms[index][1]
                driving = work - ((slope.T * np.minimum(axial, 0.0)) @ slope) * axial_form
            waves = self.imperfect[index]
            count = len(waves)
            # Cholesky: solves and tells whether the matrix is positive definite.
            _, response, failed = dposv(
                scale * stiffness - work, driving[:, :count] * (amplitudes[waves] * share)
            )
            if failed:
                if np.isnan(stiffness).any() or np.isnan(work).any():
                    raise _NotANumber
                return None
            sine, cosine = response.T @ self.curvature[index]
            envelope = np.sqrt(sine**2 + cosine**2) * self.crests[index]
            largest = np.maximum(largest, np.max(np.maximum(envelope, np.abs(sine)), axis=0))
        return np.concatenate([largest, largest[-2::-1]]) if self.symmetric else largest


@lru_cache(maxsize=8)
def _coupled_tripping(panel: S3PanelInput) -> _CoupledTripping | None:
    """Return the model for stresses that vary along the span; None when one half-wave number at a time is exact.

    That is so for a continuous stiffener without pressure and with a uniform
    transverse stress.  In a sniped stiffener the eccentric axial force bends
    the section under every load, so its stress varies over the height.
    """

    if (
        panel.stiffener_boundary != "Sniped"
        and panel.pressure <= 0.0
        and panel.transverse_stress_1 == panel.transverse_stress_2
    ):
        return None
    return _CoupledTripping(panel)


def _tripping_pressure_signs(panel: S3PanelInput, config: S3SolverConfig) -> tuple[float, ...]:
    """Return the directions of the pressure in the span: 1 plate side, -1 stiffener side, 0 absent.

    Without pressure only what varies without it needs the coupled half-waves, see :func:`_coupled_tripping`.
    """

    varies = panel.stiffener_boundary == "Sniped" or panel.transverse_stress_1 != panel.transverse_stress_2
    signs = (0.0,) if varies else ()
    if panel.pressure <= 0.0:
        return signs
    both = panel.stiffener_boundary == "Cont" and config.continuous_pressure_side == "both"
    return PRESSURE_SIDE_SIGNS["both" if both else panel.pressure_side] + signs


def _tripping_mean_compression(panel: S3PanelInput, section: S3SectionProperties) -> float:
    """Return the compression that counts in tripping with one half-wave number, for the elastic factor.

    In a sniped stiffener the moment of the axial force about the centroid
    takes the flange out of the compression
    (:func:`_sniped_tripping_relief`).  Its first-order value, without the
    growth and with the bow against it, is proportional to the load like the
    axial stress itself; the held pressure is in the coupled half-waves.
    """

    stress = panel.axial_stress + _tripping_transverse_strain_stress(panel, section)
    if panel.stiffener_boundary == "Sniped":
        stress += _sniped_tripping_relief(replace(panel, pressure=0.0), section, section, 1.0, math.inf)
    return max(stress, 0.0)


def _stiffener_torsional_reference(panel: S3PanelInput, config: S3SolverConfig) -> dict[str, Any]:
    """Return the critical stress of the stiffener in tripping.

    The frames hold the section sideways and vertically and leave it free to
    warp: neighbouring spans can rotate in opposite directions, so the shape
    is ``sin(m pi x / L)`` with any whole ``m``.  The web bends in series with
    the plate, and the restraint from the plate falls to zero at the buckling
    load of the plate (:func:`_plate_rotational_restraint`).  Sniped
    stiffeners use the same shapes with the stress of
    :func:`_tripping_mean_compression`; their flange has no
    support at the snipe, but the axial force of the plate puts it in tension.

    ``torsional_restraint_factor`` scales the stress (1: no scaling).
    """

    stresses, _, _ = _tripping_stresses(panel, _tripping_mean_compression(panel, build_section_properties(panel)))
    index = int(np.argmin(stresses))
    return {
        "critical_stress": config.torsional_restraint_factor * float(stresses[index]),
        "torsion_constant": stiffener_torsion_constant(panel),
        "effective_length": panel.length / (index + 1),
        "half_waves": index + 1,
        "restraint_factor": config.torsional_restraint_factor,
    }


def _flange_outstand_critical_stress(panel: S3PanelInput) -> float | None:
    """Return the elastic buckling stress of the free flange outstand.

    Long plate strip hinged at the web with a free outer edge, k = 0.425:
    ``0.425 pi^2 E / (12 (1 - nu^2)) (t_f / c)^2``, with the outstand
    ``c = b_f / 2`` for T-bars and ``b_f`` for angles and bulbs.  The stress
    falls below 355 MPa at c / t_f = 15, the PULS manual limit.
    """

    if panel.stiffener_type == "Flatbar" or panel.flange_width <= 0.0 or panel.flange_thickness <= 0.0:
        return None
    outstand = panel.flange_width * (0.5 if panel.stiffener_type == "T-bar" else 1.0)
    return (
        0.425
        * math.pi**2
        * panel.elastic_modulus
        / (12.0 * (1.0 - panel.poisson_ratio**2))
        * (panel.flange_thickness / outstand) ** 2
    )


def _flange_outstand_limit(panel: S3PanelInput) -> float | None:
    """Return :func:`_flange_outstand_critical_stress`; NaN if a flange has no positive finite one, None without a flange."""

    if panel.stiffener_type == "Flatbar" or panel.flange_width <= 0.0 or panel.flange_thickness <= 0.0:
        return None
    stress = _flange_outstand_critical_stress(panel)
    return stress if stress is not None and 0.0 < stress < math.inf else math.nan


def _global_stiffened_strip_capacity_adjustment(
    panel: S3PanelInput,
    section: S3SectionProperties,
    raw_factor: float,
    local_reference_factor: float | None,
    config: S3SolverConfig,
) -> dict[str, Any]:
    """Return the reduced global-strip capacity adjustment and diagnostics."""

    plate_reference_inertia = panel.width * panel.plate_thickness**3 / 12.0
    section_inertia_ratio = section.inertia_x / max(plate_reference_inertia, EPS)
    section_area_ratio = section.area / max(panel.width * panel.plate_thickness, EPS)
    aspect_ratio = panel.length / max(panel.width, EPS)
    plate_slenderness = panel.width / max(panel.plate_thickness, EPS)
    local_interaction_ratio = (
        raw_factor / max(local_reference_factor, EPS)
        if local_reference_factor is not None and local_reference_factor > EPS
        else None
    )
    load_family = _load_family(panel)

    if config.global_stiffened_strip_capacity_factor is not None:
        fixed_factor = max(float(config.global_stiffened_strip_capacity_factor), EPS)
        return {
            "raw_factor": raw_factor,
            "local_reference_factor": local_reference_factor,
            "local_interaction_ratio": local_interaction_ratio,
            "capacity_factor": fixed_factor,
            "mode": "fixed-override",
            "section": {
                "inertia_ratio": section_inertia_ratio,
                "area_ratio": section_area_ratio,
                "plate_slenderness": plate_slenderness,
                "aspect_ratio": aspect_ratio,
            },
            "modifiers": {
                "base": fixed_factor,
                "support": 1.0,
                "pressure": 1.0,
                "load": 1.0,
                "aspect": 1.0,
                "slenderness": 1.0,
                "section": 1.0,
                "local_interaction": 1.0,
            },
            "notes": ["fixed global-stiffened-strip capacity override"],
        }

    # PULS reports the GEB as the orthotropic eigenvalue itself; the local
    # buckling interaction enters through reduced (secant) stiffness
    # coefficients, which the caller applies via the closed-form coupling.
    # No empirical capacity knockdown is applied.
    return {
        "raw_factor": raw_factor,
        "local_reference_factor": local_reference_factor,
        "local_interaction_ratio": local_interaction_ratio,
        "capacity_factor": 1.0,
        "mode": "raw-orthotropic-eigenvalue",
        "load_family": load_family,
        "section": {
            "inertia_ratio": section_inertia_ratio,
            "area_ratio": section_area_ratio,
            "plate_slenderness": plate_slenderness,
            "aspect_ratio": aspect_ratio,
        },
        "notes": [
            "raw orthotropic GEB eigenvalue per the PULS definition; "
            "local-buckling interaction applied through the secant von Karman "
            "stiffness reduction"
        ],
    }


GLOBAL_PANEL_SHEAR_FAILURE_FAMILY = "global-panel-shear"


def _elastic_flange_stress(
    panel: S3PanelInput,
    section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
) -> float:
    """Return the axial stress at mid-thickness of the flange, compression positive.

    The axial stress of a continuous stiffener is uniform over the height.  At
    the end of a sniped one the force enters at the plate mid-plane, and its
    eccentricity turns axial tension into compression of the flange.  The
    transverse stress of the plate changes both
    (:func:`_transverse_strain_shares`, :func:`_sniped_stiffener_moments`); the
    end with the higher compression counts.
    """

    share = _transverse_strain_shares(panel, stiffener_section)[0]
    transverse_ends = (panel.transverse_stress_1, panel.transverse_stress_2)
    if panel.stiffener_boundary != "Sniped":
        return _largest_stress(*(panel.axial_stress + share * transverse for transverse in transverse_ends))
    force = panel.axial_stress * section.area
    moment = force * stiffener_section.centroid_from_plate_midplane
    flange_distance = stiffener_section.top_distance - 0.5 * panel.flange_thickness
    inertia = max(stiffener_section.inertia_x, EPS)
    release = (
        panel.poisson_ratio * stiffener_section.plate_area * stiffener_section.centroid_from_plate_midplane
    )
    return _largest_stress(
        *(
            force / max(stiffener_section.area, EPS)
            - moment * flange_distance / inertia
            + (share + release * flange_distance / inertia) * transverse
            for transverse in transverse_ends
        )
    )


def elastic_buckling_factors(
    panel: S3PanelInput,
    section: S3SectionProperties,
    modes: Sequence[RitzMode],
    config: S3SolverConfig | None = None,
    stiffener_section: S3SectionProperties | None = None,
) -> dict[str, Any]:
    config = config or S3SolverConfig()
    stiffener_section = stiffener_section or section
    factor_rows = []
    for mode in modes:
        if mode.geometric_stiffness <= EPS:
            continue
        raw_factor = mode.linear_stiffness / mode.geometric_stiffness
        if mode.family == "global":
            capacity_factor = 1.0
            factor = raw_factor
            failure_family = "global-stiffened-strip"
        elif mode.family == "global-cylindrical":
            capacity_factor = 1.0
            factor = raw_factor
            failure_family = "global-stiffener-cutoff"
        else:
            capacity_factor = 1.0
            factor = raw_factor
            failure_family = "plate"
        factor_rows.append(
            {
                "factor": factor,
                "raw_factor": raw_factor,
                "capacity_factor": capacity_factor,
                "label": mode.label,
                "family": mode.family,
                "failure_family": failure_family,
            }
        )
    column_factor = _stiffener_column_factor(panel, section, config)
    if column_factor is not None:
        factor_rows.append(
            {
                "factor": column_factor,
                "label": "stiffener-column",
                "family": "stiffener-column",
                "failure_family": "global-stiffener-cutoff",
            }
        )
    shear_factor = _local_plate_shear_buckling(panel, config)
    if shear_factor is not None:
        factor_rows.append(
            {
                "factor": shear_factor["factor"],
                "label": "local-plate-shear",
                "family": "local-shear",
                "failure_family": "plate-shear",
            }
        )
    coupled_shear_factors = {
        family: ritz_combined_buckling_factor(panel, modes, family, config)
        for family in ("local", "global")
    }
    for family, factor in coupled_shear_factors.items():
        if factor is None:
            continue
        factor_rows.append(
            {
                "factor": factor["factor"],
                "raw_factor": factor["factor"],
                "capacity_factor": 1.0,
                "label": f"{family}-ritz-combined-shear",
                "family": family,
                "failure_family": "plate-shear" if family == "local" else "global-stiffened-strip",
            }
        )
    web_factor = _stiffener_web_local_buckling(panel, section, stiffener_section, config)
    if web_factor is not None:
        factor_rows.append(
            {
                "factor": web_factor["factor"],
                "label": "stiffener-web-local",
                "family": "stiffener-web",
                "failure_family": "web-local",
            }
        )
    local_interaction = _local_plate_web_interaction(shear_factor, web_factor, config)
    if local_interaction is not None:
        factor_rows.append(
            {
                "factor": local_interaction["factor"],
                "label": "local-plate-web-interaction",
                "family": "local-interaction",
                "failure_family": "plate-web-local-interaction",
            }
        )
    torsional_factor = _stiffener_torsional_buckling(panel, config)
    if torsional_factor is not None:
        factor_rows.append(
            {
                "factor": torsional_factor["factor"],
                "label": "stiffener-torsional",
                "family": "stiffener-torsional",
                "failure_family": "torsional-stiffener",
            }
        )
    flange_critical_stress = _flange_outstand_limit(panel)
    flange_stress = _elastic_flange_stress(panel, section, stiffener_section)
    if flange_critical_stress is not None and not (math.isfinite(flange_stress) and flange_stress <= EPS):
        factor_rows.append(
            {
                "factor": flange_critical_stress / flange_stress,
                "label": "stiffener-flange-outstand",
                "family": "stiffener-flange",
                "failure_family": "flange-local",
            }
        )
    factor_rows = _usable_factor_rows(factor_rows)
    local_plate_rows = [
        row
        for row in factor_rows
        if row["failure_family"] in {"plate", "plate-shear"}
    ]
    local_reference_factor = (
        min(float(row["factor"]) for row in local_plate_rows)
        if local_plate_rows
        else None
    )
    elastic_global_coupling_rows: list[dict[str, float | str]] = []
    if local_reference_factor is not None:
        for row in factor_rows:
            if row["failure_family"] not in (
                "global-stiffened-strip",
                "global-stiffener-cutoff",
            ):
                continue
            raw_factor = float(row.get("raw_factor", row["factor"]))
            adjustment = _global_stiffened_strip_capacity_adjustment(
                panel,
                section,
                raw_factor,
                local_reference_factor,
                config,
            )
            capacity_factor = float(adjustment["capacity_factor"])
            uncoupled_factor = raw_factor * capacity_factor
            interaction_driver = uncoupled_factor / max(local_reference_factor, EPS)
            # Self-consistent reduced GEB with the secant von Karman membrane
            # law: with the longitudinal stiffness reduced by u / (2u - 1) at
            # utilization u = lambda / lambda_local, the eigenvalue condition
            # lambda = raw * scale(lambda) has the closed-form solution
            # lambda = (raw + lambda_local) / 2 once the local mode buckles
            # first.
            if interaction_driver > 1.0:
                coupled_factor = 0.5 * (uncoupled_factor + local_reference_factor)
            else:
                coupled_factor = uncoupled_factor
            scale = coupled_factor / max(uncoupled_factor, EPS)
            row["raw_factor"] = raw_factor
            row["capacity_factor"] = capacity_factor
            row["global_capacity_adjustment"] = adjustment
            row["uncoupled_factor"] = uncoupled_factor
            row["elastic_coupling_scale"] = scale
            row["factor"] = coupled_factor
            elastic_global_coupling_rows.append(
                {
                    "mode": str(row["label"]),
                    "raw_factor": raw_factor,
                    "capacity_factor": capacity_factor,
                    "capacity_adjustment": adjustment,
                    "uncoupled_factor": uncoupled_factor,
                    "coupled_factor": float(row["factor"]),
                    "scale": scale,
                    "interaction_driver": interaction_driver,
                }
            )
    global_shear = _global_panel_shear_buckling(panel, section, local_reference_factor, config)
    if global_shear is not None:
        factor_rows.append(
            {
                "factor": global_shear["factor"],
                "uncoupled_factor": global_shear["uncoupled_factor"],
                "elastic_coupling_scale": global_shear["elastic_coupling_scale"],
                "label": "global-panel-shear",
                "family": "global-panel-shear",
                "failure_family": GLOBAL_PANEL_SHEAR_FAILURE_FAMILY,
            }
        )
    # Again: the coupling has changed factors and added one.
    factor_rows = _usable_factor_rows(factor_rows)
    if not factor_rows:
        return {
            "critical_factor": None,
            "critical_mode": "no-compressive-or-shear-buckling-driver",
            "critical_failure_family": "none",
            "stiffener_column_factor": column_factor,
            "global_panel_shear": global_shear,
            "local_plate_shear": shear_factor,
            "ritz_combined_shear": coupled_shear_factors,
            "stiffener_web_local": web_factor,
            "local_plate_web_interaction": local_interaction,
            "stiffener_torsional": torsional_factor,
            "elastic_global_coupling": {
                "local_reference_factor": local_reference_factor,
                "global_modes": elastic_global_coupling_rows,
            },
            "modeled_failure_families": {},
            "approximate_failure_families": [
                "torsional-stiffener",
                "web-local",
                "plate-web-local-interaction",
            ],
            "unmodeled_failure_families": ["stiffener-local-global-coupling"],
        }

    family_minima: dict[str, dict[str, Any]] = {}
    for row in factor_rows:
        failure_family = str(row["failure_family"])
        current = family_minima.get(failure_family)
        if current is None or row["factor"] < current["factor"]:
            family_minima[failure_family] = dict(row)

    family_usages = {
        name: 1.0 / max(float(row["factor"]), EPS)
        for name, row in family_minima.items()
    }
    usage_total = sum(family_usages.values())
    modeled_failure_families = {}
    for name, row in sorted(family_minima.items()):
        family_summary = {
            "critical_factor": row["factor"],
            "critical_mode": row["label"],
            "usage_share_percent": 100.0 * family_usages[name] / max(usage_total, EPS),
        }
        if "uncoupled_factor" in row:
            family_summary["uncoupled_factor"] = row["uncoupled_factor"]
            family_summary["elastic_coupling_scale"] = row["elastic_coupling_scale"]
        if "global_capacity_adjustment" in row:
            family_summary["raw_factor"] = row["raw_factor"]
            family_summary["capacity_factor"] = row["capacity_factor"]
            family_summary["global_capacity_adjustment"] = row["global_capacity_adjustment"]
        modeled_failure_families[name] = family_summary
    critical = min(factor_rows, key=lambda item: item["factor"])
    return {
        "critical_factor": critical["factor"],
        "critical_mode": critical["label"],
        "critical_failure_family": critical["failure_family"],
        "stiffener_column_factor": column_factor,
        "global_panel_shear": global_shear,
        "local_plate_shear": shear_factor,
        "ritz_combined_shear": coupled_shear_factors,
        "stiffener_web_local": web_factor,
        "local_plate_web_interaction": local_interaction,
        "stiffener_torsional": torsional_factor,
        "elastic_global_coupling": {
            "local_reference_factor": local_reference_factor,
            "global_modes": elastic_global_coupling_rows,
        },
        "modeled_failure_families": modeled_failure_families,
        "approximate_failure_families": [
            "torsional-stiffener",
            "web-local",
            "plate-web-local-interaction",
        ],
        "unmodeled_failure_families": ["stiffener-local-global-coupling"],
    }


def elastic_u3_buckling_factors(
    panel: U3PanelInput,
    modes: Sequence[RitzMode],
    config: S3SolverConfig | None = None,
) -> dict[str, Any]:
    """Return elastic buckling candidates for the U3 unstiffened plate."""

    config = config or S3SolverConfig()
    factor_rows = [
        {
            "factor": mode.linear_stiffness / mode.geometric_stiffness,
            "label": mode.label,
            "family": mode.family,
            "failure_family": "plate",
        }
        for mode in modes
        if not mode.geometric_stiffness <= EPS
    ]
    shear_factor = _plate_strip_shear_buckling(
        panel,
        panel.length,
        panel.width,
        panel.plate_thickness,
        panel.shear_stress,
    )
    if shear_factor is not None:
        factor_rows.append(
            {
                "factor": shear_factor["factor"],
                "label": "plate-shear",
                "family": "plate-shear",
                "failure_family": "plate-shear",
            }
        )
    coupled_shear = {"plate": ritz_combined_buckling_factor(panel, modes, "plate", config)}
    if coupled_shear["plate"] is not None:
        factor_rows.append(
            {
                "factor": coupled_shear["plate"]["factor"],
                "label": "plate-ritz-combined-shear",
                "family": "plate",
                "failure_family": "plate-shear",
            }
        )
    factor_rows = _usable_factor_rows(factor_rows)
    if not factor_rows:
        return {
            "critical_factor": None,
            "critical_mode": "no-compressive-or-shear-buckling-driver",
            "critical_failure_family": "none",
            "local_plate_shear": shear_factor,
            "ritz_combined_shear": coupled_shear,
            "modeled_failure_families": {},
            "approximate_failure_families": [],
            "unmodeled_failure_families": ["production-U3-elasto-plastic-postbuckling-calibration"],
        }

    family_minima: dict[str, dict[str, Any]] = {}
    for row in factor_rows:
        failure_family = str(row["failure_family"])
        current = family_minima.get(failure_family)
        if current is None or row["factor"] < current["factor"]:
            family_minima[failure_family] = dict(row)

    family_usages = {
        name: 1.0 / max(float(row["factor"]), EPS)
        for name, row in family_minima.items()
    }
    usage_total = sum(family_usages.values())
    modeled_failure_families = {
        name: {
            "critical_factor": row["factor"],
            "critical_mode": row["label"],
            "usage_share_percent": 100.0 * family_usages[name] / max(usage_total, EPS),
        }
        for name, row in sorted(family_minima.items())
    }
    critical = min(factor_rows, key=lambda item: item["factor"])
    return {
        "critical_factor": critical["factor"],
        "critical_mode": critical["label"],
        "critical_failure_family": critical["failure_family"],
        "local_plate_shear": shear_factor,
        "ritz_combined_shear": coupled_shear,
        "modeled_failure_families": modeled_failure_families,
        "approximate_failure_families": [],
        "unmodeled_failure_families": ["production-U3-elasto-plastic-postbuckling-calibration"],
    }


def _limit_newton_delta(amplitudes: np.ndarray, delta: np.ndarray, runtime: RitzRuntime) -> np.ndarray:
    largest = np.maximum(runtime.max_delta, 0.5 * np.abs(amplitudes))
    return np.clip(delta, -largest, largest)


def _pairs(group: Any) -> Any:
    """Return the index of the block of a group in a matrix over all modes."""

    return (group, group) if isinstance(group, slice) else np.ix_(group, group)


def _runtime_view(runtime: RitzRuntime, *deflections: np.ndarray) -> _MembraneView:
    """Return the membrane view for the loads and the imperfection of a panel, and these deflections."""

    classes = runtime.membrane.mode_classes
    present = 0
    for values in (runtime.pressure, runtime.imperfection, *deflections):
        present |= _present_classes(classes, values)
    return _membrane_view(runtime.membrane, present, runtime.geometric_classes)


def _solve_equilibrium_amplitudes_python(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
    load_factor: float,
    previous_amplitudes: Sequence[float],
    config: S3SolverConfig,
    runtime: RitzRuntime,
) -> tuple[list[float], bool, int]:
    q = np.asarray(previous_amplitudes, dtype=float)
    if q.shape != (len(modes),):
        q = np.zeros(len(modes), dtype=float)

    linear = runtime.linear
    geometric = runtime.geometric
    membrane = runtime.membrane
    nonlinear = runtime.nonlinear
    pressure = runtime.pressure
    imperfection = runtime.imperfection
    force = pressure + load_factor * (geometric @ imperfection)
    tangent_linear = linear - load_factor * geometric
    tangent_linear_diagonal = np.diagonal(tangent_linear).copy()
    diagonal_stride = len(modes) + 1
    if np.max(np.abs(force)) <= EPS and np.max(np.abs(q)) <= EPS:
        return [0.0 for _ in modes], True, 0
    if membrane is not None:
        view = _runtime_view(runtime, q)
        linear_blocks = [tangent_linear[_pairs(group)] for group in view.groups]

    for iteration in range(1, config.newton_max_iterations + 1):
        if membrane is not None:
            active_response, tangents, _ = view.state(membrane, (q + imperfection)[view.active])
            nonlinear_response = np.zeros(len(q))
            nonlinear_response[view.active] = active_response
        else:
            nonlinear_response = nonlinear * q**3
        linear_response = tangent_linear @ q
        residual = linear_response + nonlinear_response - force
        scale = max(
            float(np.max(np.abs(force))),
            float(np.max(np.abs(linear_response))),
            float(np.max(np.abs(nonlinear_response))),
        )
        if membrane is not None:
            tangent = _Blocks(view.groups, [a + b for a, b in zip(linear_blocks, tangents)])
        if float(np.max(np.abs(residual))) <= config.newton_tolerance * scale:
            if membrane is not None:
                runtime.converged_state[:] = [q, load_factor, tangent]
            return q.tolist(), True, iteration

        if membrane is None:
            tangent = tangent_linear.copy()
            tangent.flat[::diagonal_stride] = (
                tangent_linear_diagonal + 3.0 * nonlinear * q * q
            )
        # The modes of the other groups have no force: they stay zero.
        active, block = _active_block(tangent)
        try:
            _check_other_blocks(tangent)
            step = np.linalg.solve(block, -residual[active])
        except np.linalg.LinAlgError:
            # Of the whole matrix: what counts as zero depends on its largest singular value.
            step = np.linalg.lstsq(np.asarray(tangent), -residual, rcond=None)[0][active]
        delta = np.zeros(len(q))
        delta[active] = step
        delta = _limit_newton_delta(q, delta, runtime)
        q += delta
        if not np.all(np.isfinite(q)):
            return list(previous_amplitudes), False, iteration

    return q.tolist(), False, config.newton_max_iterations


def solve_equilibrium_amplitudes(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
    load_factor: float,
    previous_amplitudes: Sequence[float],
    config: S3SolverConfig,
    runtime: RitzRuntime | None = None,
) -> tuple[list[float], bool, int]:
    """Solve the coupled reduced Ritz continuation equilibrium.

    Normal resultants keep diagonal geometric terms in this basis.  Panel shear
    contributes off-diagonal geometric coupling between opposite-parity modes,
    so the load-path residual and Newton tangent are assembled as vectors and
    matrices instead of solving each amplitude independently.
    """

    if not modes:
        return [], True, 0

    runtime = runtime or _build_ritz_runtime(panel, modes, config)
    return _solve_equilibrium_amplitudes_python(
        panel,
        modes,
        load_factor,
        previous_amplitudes,
        config,
        runtime,
    )


GLOBAL_STABILITY_FAMILIES = ("global", "global-cylindrical")
# Load-step limits (numerical, not calibrated): at least five steps up to the
# local elastic factor and ten per e-fold of load beyond it, and the relative
# accuracy of the first-yield load.
LOAD_STEP_ELASTIC_FRACTION = 0.2
LOAD_STEP_GROWTH_FRACTION = 0.1
FAILURE_LOAD_TOLERANCE = 1.0e-10


def _path_reference(
    panel: S3PanelInput | U3PanelInput,
    elastic_factor: float | None,
    config: S3SolverConfig,
) -> dict[str, Any]:
    """Return the load factors that set the step size and the range of the path.

    ``load_range`` ends beyond yield of the plate.
    """

    share = _plate_transverse_strain_share(panel)
    nominal = _stress_von_mises(
        panel.axial_stress + share * panel.mean_transverse_stress,
        panel.mean_transverse_stress,
        panel.shear_stress,
    )
    largest = max(
        _stress_von_mises(axial + share * transverse, transverse, panel.shear_stress)
        for axial in _axial_edge_stresses(panel)
        for transverse in (panel.transverse_stress_1, panel.transverse_stress_2)
    )
    yield_factor = panel.yield_stress_plate / max(largest, EPS)
    if elastic_factor is not None and elastic_factor <= EPS:
        elastic_factor = None
    return {
        "elastic_factor": elastic_factor,
        "yield_factor": yield_factor,
        # The von Mises stress is convex, so its peak is not below the value of
        # the mean membrane stresses, which are the applied ones: yield is
        # reached before the mean stress yields.  Without a mean stress
        # (opposite stresses at the ends) the largest stress sets the range.
        "load_range": max(
            config.max_load_factor,
            min(
                1.01 * panel.yield_stress_plate / nominal if nominal > 0.0 else math.inf,
                100.0 * yield_factor,
            ),
        ),
    }


def _next_load_step(current_step: float, load_factor: float, reference: Mapping[str, Any]) -> float:
    """Return the largest step allowed from this load.

    ``current_step`` starts at the configured value and grows; the limit comes
    from the panel, so the path beyond the first steps is the same for every
    level of the applied loads.
    """

    scale = min(
        value for value in (reference["elastic_factor"], reference["yield_factor"]) if value is not None
    )
    return min(
        current_step,
        max(LOAD_STEP_ELASTIC_FRACTION * scale, LOAD_STEP_GROWTH_FRACTION * load_factor),
    )


def _refine_failure_load(
    evaluate: Any,
    lower: float,
    lower_ratio: float,
    upper: float,
    upper_ratio: float,
    limit: float,
) -> float | None:
    """Return the load at which ``evaluate(load)`` reaches ``limit``, None when it cannot be evaluated.

    ``lower`` is a passing and ``upper`` a failing load of one checked step,
    between which the ratio is continuous.  Bracketed secant (Illinois).  An
    infinite ratio (a column moment beyond its elastic load) has no slope and
    is bisected.
    """

    low, high = lower_ratio - limit, upper_ratio - limit
    side = 0
    trial = lower
    for _ in range(100):
        if upper - lower <= FAILURE_LOAD_TOLERANCE * upper:
            break
        if math.isfinite(high):
            trial = lower - low * (upper - lower) / (high - low)
            # Inside the bracket also after round-off.
            trial = min(max(trial, lower + 1.0e-3 * (upper - lower)), upper - 1.0e-3 * (upper - lower))
        else:
            trial = 0.5 * (lower + upper)
        value = evaluate(trial)
        if value is None:
            return None
        gap = value - limit
        if abs(gap) <= FAILURE_LOAD_TOLERANCE * limit:
            return trial
        if gap >= 0.0:
            upper, high = trial, gap
            low *= 0.5 if side > 0 else 1.0
            side = 1
        else:
            lower, low = trial, gap
            high *= 0.5 if side < 0 else 1.0
            side = -1
    return lower


def _solve_stable_equilibrium(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
    load_factor: float,
    previous_amplitudes: Sequence[float],
    config: S3SolverConfig,
    runtime: RitzRuntime,
) -> tuple[list[float], bool, int]:
    """Solve the equilibrium; only a minimum of the potential energy is a valid state.

    Newton also converges to saddle points.  When the full tangent stiffness is
    not positive definite, or Newton does not converge, the energy is minimised
    from the previous stable state over all amplitudes.  So it is when Newton
    converges to a minimum beyond an energy barrier: that is another buckled
    shape, and which one it finds depends on rounding.  A converged saddle is
    returned only when no minimum is found: the energy then falls without
    limit, and the load path has no stable start.
    """

    amplitudes, converged, iterations = solve_equilibrium_amplitudes(
        panel, modes, load_factor, previous_amplitudes, config, runtime
    )
    if not modes or runtime.membrane is None:
        return amplitudes, converged, iterations
    if converged and _is_stable_state(runtime, amplitudes, load_factor):
        midpoint = 0.5 * (np.asarray(amplitudes) + np.asarray(previous_amplitudes))
        if _is_stable_state(runtime, midpoint, load_factor):
            return amplitudes, converged, iterations
    minimum = _minimize_potential_energy(
        runtime, load_factor, previous_amplitudes, max(panel.length, panel.width), panel.plate_thickness
    )
    if minimum is not None:
        stable = solve_equilibrium_amplitudes(panel, modes, load_factor, minimum, config, runtime)
        if stable[1] and _is_stable_state(runtime, stable[0], load_factor):
            return stable
    if all(mode.family not in GLOBAL_STABILITY_FAMILIES for mode in modes):
        # A plate always has a stable state, so none was found numerically.
        return list(previous_amplitudes), False, iterations
    return amplitudes, converged, iterations


def _is_stable_state(runtime: RitzRuntime, amplitudes: Sequence[float], load_factor: float) -> bool:
    """Return whether the full tangent stiffness is positive definite."""

    tangent = _continuation_tangent(runtime, amplitudes, load_factor)
    return _is_positive_definite(_scaled_tangent(tangent, runtime))


def _minimize_potential_energy(
    runtime: RitzRuntime,
    load_factor: float,
    start: Sequence[float],
    deflection_limit: float,
    plate_thickness: float,
) -> np.ndarray | None:
    """Descend from ``start`` to a stable equilibrium, or return None.

    Newton steps with the absolute eigenvalues of the scaled tangent and a
    backtracking line search.  At a saddle the state moves along the negative
    eigenvector, to the side with the lower energy.  A deflection above
    ``deflection_limit`` means that the energy has no minimum.
    """

    membrane = runtime.membrane
    stiffness = runtime.linear - load_factor * runtime.geometric
    force = runtime.pressure + load_factor * (runtime.geometric @ runtime.imperfection)
    scale = 1.0 / np.sqrt(np.maximum(np.abs(np.diagonal(runtime.linear)), EPS))

    def energy(q: np.ndarray) -> float:
        amplitudes = _membrane_amplitudes(membrane, q + runtime.imperfection)
        return float(
            0.5 * q @ stiffness @ q
            + 0.5 * amplitudes @ _energy_product(membrane, amplitudes)
            - force @ q
        )

    q = np.asarray(start, dtype=float).copy()
    current = energy(q)
    for _ in range(300):
        _, response, membrane_tangent = _membrane_state_python(membrane, q + runtime.imperfection)
        gradient = (stiffness @ q + response - force) * scale
        hessian = (stiffness + membrane_tangent) * scale[:, None] * scale[None, :]
        eigenvalues, vectors = np.linalg.eigh(hessian)
        magnitude = max(float(np.max(np.abs(force * scale))), float(np.max(np.abs(response * scale))), EPS)
        if float(np.max(np.abs(gradient))) <= 1.0e-6 * magnitude:
            if eigenvalues[0] > 0.0:
                return q
            direction = scale * vectors[:, 0]
            direction = direction / np.max(np.abs(direction))
            trials = [
                (energy(q + sign * share * plate_thickness * direction), sign * share * plate_thickness)
                for share in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
                for sign in (1.0, -1.0)
            ]
            lowest, amplitude = min(trials)
            if lowest >= current:
                return None
            q, current = q + amplitude * direction, lowest
            continue
        unstable = eigenvalues[0] <= 0.0
        floor = (1.0e-3 if unstable else EPS) * float(np.max(np.abs(eigenvalues)))
        step = -scale * (vectors @ ((vectors.T @ gradient) / np.maximum(np.abs(eigenvalues), floor)))
        length = 1.0
        descent = float((stiffness @ q + response - force) @ step)
        for _ in range(40):
            value = energy(q + length * step)
            if value <= current + 1.0e-4 * length * descent:
                break
            length *= 0.5
        else:
            # The energy change is below round-off: the state is converged as
            # far as the energy can tell and the final Newton solve decides.
            return q if eigenvalues[0] > 0.0 else None
        while unstable and length >= 1.0:
            # Go on along a direction of falling energy, to its minimum or
            # until the deflection shows that there is none.
            further = energy(q + 2.0 * length * step)
            if further >= value:
                break
            length, value = 2.0 * length, further
            if float(np.max(np.abs(q + length * step))) > deflection_limit:
                return None
        q, current = q + length * step, value
    return None


def _continuation_tangent(
    runtime: RitzRuntime,
    amplitudes: Sequence[float],
    load_factor: float,
) -> np.ndarray:
    """Return the equilibrium tangent stiffness at a converged continuation state."""

    q = np.asarray(amplitudes, dtype=float)
    if (
        runtime.converged_state
        and runtime.converged_state[1] == load_factor
        and np.array_equal(runtime.converged_state[0], q)
    ):
        return runtime.converged_state[2]
    tangent = runtime.linear - load_factor * runtime.geometric
    if runtime.membrane is not None:
        view = _runtime_view(runtime, q)
        blocks = view.state(runtime.membrane, (q + runtime.imperfection)[view.active])[1]
        return _Blocks(view.groups, [tangent[_pairs(group)] + block for group, block in zip(view.groups, blocks)])
    tangent = tangent.copy()
    tangent.flat[:: len(q) + 1] += 3.0 * runtime.nonlinear * q * q
    return tangent


def _scaled_tangent(tangent: np.ndarray, runtime: RitzRuntime) -> np.ndarray:
    # Congruent scaling with the load-independent linear stiffness keeps the
    # inertia (Sylvester) and makes the smallest eigenvalue roughly linear in
    # the load factor near an elastic instability (1 - lambda / lambda_E for an
    # uncoupled mode), so it can be interpolated between load steps.
    diagonal = np.abs(np.diagonal(runtime.linear))
    scale = 1.0 / np.sqrt(np.maximum(diagonal, EPS))
    if isinstance(tangent, _Blocks):
        parts = [scale[group] for group in tangent.groups]
        return _Blocks(tangent.groups, [b * part[:, None] * part[None, :] for b, part in zip(tangent.blocks, parts)])
    return tangent * scale[:, None] * scale[None, :]


def _is_positive_definite(matrix: np.ndarray | _Blocks) -> bool:
    if isinstance(matrix, _Blocks):
        return all(_is_positive_definite(block) for block in matrix.blocks)
    try:
        factor = np.linalg.cholesky(0.5 * (matrix + matrix.T))
    except np.linalg.LinAlgError:
        return False
    # A value that is not a number gets into every pivot after it, not always with an error.
    return not len(factor) or math.isfinite(factor[-1, -1])


# ---------------------------------------------------------------------------------------------------------------------
# Load path.  The equilibrium path is followed from the unloaded (pressure) state to the first of yield, limit point
# (fold) and loss of stability at a bifurcation that is found.  The path of a plate without stiffeners goes on after
# such a loss, in the next stable form, see :func:`_in_next_form`.  Every step is checked at its two ends and half-way, see
# :func:`_checked_segment`; a pair of limit points close together between these points can still be passed unseen.
# ---------------------------------------------------------------------------------------------------------------------

# A step is accepted when the cubic through both ends meets the equilibrium half-way within this part of the step ...
PATH_MIDPOINT_TOLERANCE = 0.03
# ... and the Newton correction from there changes the tangent stiffness by at most this part of itself, in every
# direction (affine invariant Newton-Kantorovich test: the next correction is then at most half of it).
PATH_STIFFNESS_CHANGE = 0.5
# Eigenvalues of the tangent stiffness are followed when they are below that of the unloaded flat panel, which is 1.
PATH_SOFT_EIGENVALUE = 1.0
# The Newton tolerance is relative to the largest term of all equations.  Steps along the arc are taken where one
# direction is soft; it needs a smaller residual for the same accuracy.
ARC_TOLERANCE_FACTOR = 1.0e-4
# Margin for round-off in the bounds of a step, see :class:`_StepBound`: of the bound, and of the terms that cancel.
BOUND_ROUND_OFF = 1.0 + 1.0e-6
CANCELLED_ROUND_OFF = 1.0e-10
# Round-off of the membrane forces, relative to the terms that cancel.
MEMBRANE_ROUND_OFF = 1.0e-15
# Smallest arc length relative to the size of the state.
PATH_MIN_ARC = 1.0e-7
PATH_MAX_STEPS = 3000
# Load paths whose steps are kept with a membrane field: a stiffened panel has up to 21 plate
# imperfections, each with two yield stresses.  About 0.2 MB each for 300 modes.  A plate without
# stiffeners can have more, and then some steps are taken again.
KNOWN_PATHS = 48
# A state counts as the bifurcation when its lowest eigenvalue is at most this part of that of the unloaded flat panel.
CRITICAL_EIGENVALUE = 1.0e-5
# A limit point is located within this relative distance in load.
LIMIT_POINT_TOLERANCE = 2.0e-5


@dataclass
class _PathState:
    """A converged state; ``y`` are the amplitudes times the root of the linear stiffness."""

    y: np.ndarray
    load: float
    tangent: np.ndarray | _Blocks
    load_gradient: np.ndarray
    near: np.ndarray | None = None
    load_rate: np.ndarray | None = None
    stiffness_load_rate: np.ndarray | None = None

    @cached_property
    def negative(self) -> int:
        """Number of eigenvalues of the tangent stiffness that are not positive."""

        return 0 if _is_positive_definite(self.tangent) else self._lowest_pair[2]

    @cached_property
    def _lowest_pair(self) -> tuple[float, np.ndarray, int]:
        return _lowest_eigenpair(np.asarray(self.tangent), self.near)

    @property
    def lowest(self) -> float:
        return self._lowest_pair[0]

    @property
    def vector(self) -> np.ndarray:
        """A soft direction, for a start value only, see :func:`_lowest_eigenpair`."""

        return self._lowest_pair[1]

    @cached_property
    def spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        """All eigenvalues, the lowest first, and their vectors."""

        return np.linalg.eigh(np.asarray(self.tangent))


class _KnownState(_PathState):
    """The end of a step that was taken before; its tangent stiffness is formed again when it is asked for."""

    def __init__(self, path: "_LoadPath", y: np.ndarray, load: float, load_gradient: np.ndarray, load_rate: Any) -> None:
        self.y, self.load, self.load_gradient, self.load_rate = y, load, load_gradient, load_rate
        self.near = self.stiffness_load_rate = None
        self._path, self._view, self._reduced = path, path.view, path.reduced

    @cached_property
    def negative(self) -> int:
        # Only steps to stable states are kept.
        return 0

    @cached_property
    def tangent(self) -> _Blocks:
        path = self._path
        view, reduced = path.view, path.reduced
        try:
            if view is not self._view:
                path._use(self._view)
            path.reduced = self._reduced
            return path.equations(self.y, self.load)[1]
        finally:
            path.reduced = reduced
            if view is not self._view:
                path._use(view)


@dataclass
class _Segment:
    """Two neighbouring states and the direction in which their distance is measured.

    ``direction`` (one entry per amplitude and one for the load) gives the
    parameter ``s = direction . (x - x_start)``, ``length`` its value at the
    end; ``start_rate`` and ``end_rate`` are ``dx/ds``.
    """

    start: _PathState
    end: _PathState
    direction: np.ndarray
    length: float
    start_rate: np.ndarray
    end_rate: np.ndarray

    def point(self, s: float) -> np.ndarray:
        """Return the cubic Hermite interpolation at ``s``."""

        r = s / self.length
        a = np.append(self.start.y, self.start.load)
        b = np.append(self.end.y, self.end.load)
        return (
            (1.0 + 2.0 * r) * (1.0 - r) ** 2 * a
            + r * r * (3.0 - 2.0 * r) * b
            + self.length * (r * (1.0 - r) ** 2 * self.start_rate - r * r * (1.0 - r) * self.end_rate)
        )

    def load(self, s: float) -> float:
        r = s / self.length
        return (
            (1.0 + 2.0 * r) * (1.0 - r) ** 2 * self.start.load
            + r * r * (3.0 - 2.0 * r) * self.end.load
            + self.length
            * (r * (1.0 - r) ** 2 * float(self.start_rate[-1]) - r * r * (1.0 - r) * float(self.end_rate[-1]))
        )

    def load_maximum(self) -> float | None:
        """Return the first ``s`` at which the load stops growing, or None."""

        first, last = float(self.start_rate[-1]), float(self.end_rate[-1])
        mean = (self.end.load - self.start.load) / self.length
        # d load / d r = first + (6 mean - 4 first - 2 last) r + (3 first + 3 last - 6 mean) r^2
        linear, square = 6.0 * mean - 4.0 * first - 2.0 * last, 3.0 * (first + last - 2.0 * mean)
        if first <= 0.0:
            return 0.0
        roots = []
        if abs(square) <= 1.0e-12 * (abs(first) + abs(last) + abs(mean)):
            if linear < 0.0:
                roots.append(-first / linear)
        else:
            discriminant = linear * linear - 4.0 * square * first
            if discriminant >= 0.0:
                q = -0.5 * (linear + math.copysign(math.sqrt(discriminant), linear))
                roots.extend(([q / square] if square else []) + ([first / q] if q else []))
        roots = [root for root in roots if 0.0 < root <= 1.0]
        if roots:
            return min(roots) * self.length
        return self.length if last <= 0.0 else None

    def at_constant_load(self, load: float) -> np.ndarray:
        """Return the interpolated amplitudes for a load between the ends of a segment with growing load."""

        low, high = 0.0, self.length
        for _ in range(60):
            middle = 0.5 * (low + high)
            if self.load(middle) < load:
                low = middle
            else:
                high = middle
        return self.point(0.5 * (low + high))[:-1]


class _LoadPath:
    """Equilibrium equations of the Ritz model with the load factor as an unknown.

    ``(L(load) - load G) q + N(q + q0) = p + load G q0`` with the membrane
    force ``N``.  In the S3 model the longitudinal stiffness of the global
    modes falls with the load once the plating has buckled
    (:func:`local_global_stiffness_scale`): ``L = L1 - (1 - scale) slope``.
    That law has a kink at the local elastic factor ``kink``; ``reduced``
    selects the side, and no step crosses it.
    """

    def __init__(
        self,
        runtime: RitzRuntime,
        config: S3SolverConfig,
        slope: np.ndarray | None = None,
        kink: float | None = None,
    ) -> None:
        self.runtime = runtime
        self.config = config
        self.linear = np.diagonal(runtime.linear).copy()
        self.slope = slope
        self.kink = kink if slope is not None else None
        self.reduced = False
        self.size = 1.0 / np.sqrt(np.maximum(self.linear, np.finfo(float).tiny))
        self.geometric = runtime.geometric * self.size[:, None] * self.size[None, :]
        self.offset = runtime.imperfection / self.size
        self.pressure = runtime.pressure * self.size
        # The membrane forces of the imperfection alone cancel; what is left of them is
        # round-off.  Terms so small that the tolerance is below that cannot be balanced better.
        # The floor is set for steps along the arc; at a fixed load, where the tolerance is
        # larger, it accepts 1e-11 of the cancelling terms.
        self.smallest_magnitude = 0.0
        if runtime.membrane is not None:
            self._use(_runtime_view(runtime))
            active = self.view.active
            initial = np.asarray(runtime.imperfection, dtype=float)[active]
            flux = self.view.flux(0, initial)
            force = 2.0 * self.size[active] * ((flux @ initial) @ flux)
            round_off = MEMBRANE_ROUND_OFF * float(np.abs(force).max())
            self.smallest_magnitude = round_off / (config.newton_tolerance * ARC_TOLERANCE_FACTOR)

    @cached_property
    def known_steps(self) -> dict[Any, Any] | None:
        """Return the steps taken so far for the same equations, see :func:`_step_from`.

        The equations do not have the yield stress, so that solves with two
        yield stresses, or with loads that differ outside the plate field, take
        many steps in common.  The key holds everything that the steps depend
        on: equal keys give the same numbers to the last digit.  Functions of
        this module are not part of it: who replaces one of the path while the
        program runs has to clear ``_MEMBRANE_FIELD_CACHE``.
        """

        field = self.runtime.membrane if type(self) is _LoadPath else None
        if field is None:
            return None
        key = hashlib.sha256()
        for value in (
            self.linear,
            self.geometric,
            self.runtime.geometric,
            self.runtime.imperfection,
            self.runtime.pressure,
            np.zeros(0) if self.slope is None else np.asarray(self.slope, dtype=float),
        ):
            key.update(repr(value.shape).encode())
            key.update(np.ascontiguousarray(value).tobytes())
        settings = (
            self.kink,
            self.config.newton_tolerance,
            self.config.newton_max_iterations,
            PATH_MIDPOINT_TOLERANCE,
            PATH_STIFFNESS_CHANGE,
            PATH_SOFT_EIGENVALUE,
            ARC_TOLERANCE_FACTOR,
            MEMBRANE_ROUND_OFF,
        )
        key.update(repr(settings).encode())
        # With the field, which has the mode shapes and the membrane stiffness.
        return _remembered(field.views.setdefault("steps", OrderedDict()), key.digest(), KNOWN_PATHS, dict)

    def _use(self, view: _MembraneView) -> None:
        """Take the symmetry of the deflection from ``view``."""

        self.view = view
        sizes = [self.size[group] for group in view.groups]
        self.scales = [size[:, None] * size[None, :] for size in sizes]
        self.geometric_blocks = [self.geometric[_pairs(group)] for group in view.groups]
        self.geometric_norms = [float(np.abs(block).sum(axis=0).max()) for block in self.geometric_blocks]

    def _hold(self, *vectors: np.ndarray) -> None:
        """Widen the symmetry when one of these has a mode without it, as beyond a bifurcation."""

        if any(np.any(vector[self.view.outside]) for vector in vectors):
            self._use(_runtime_view(self.runtime, *vectors, 1.0 * ~self.view.outside))

    def amplitudes(self, state: _PathState) -> np.ndarray:
        return state.y * self.size

    def _stiffness(self, load: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the scaled linear stiffness (diagonal) and its derivative with the load."""

        if not self.reduced or self.kink is None:
            return np.ones(len(self.linear)), np.zeros(len(self.linear))
        ratio = 2.0 * load / self.kink - 1.0
        scale = 0.5 * (1.0 + 1.0 / ratio)
        relative = self.slope / self.linear
        return 1.0 - (1.0 - scale) * relative, -relative / (self.kink * ratio * ratio)

    def equations(
        self, y: np.ndarray, load: float, with_tangent: bool = True
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
        """Return residual, tangent stiffness, derivative with the load and the size of the terms."""

        stiffness, stiffness_rate = self._stiffness(load)
        field = self.runtime.membrane
        tangent = None
        if field is None:
            q = y * self.size
            force = self.size * self.runtime.nonlinear * q**3
            if with_tangent:
                tangent = np.diag(3.0 * self.runtime.nonlinear * (q * self.size) ** 2)
        else:
            self._hold(y)
            view = self.view
            total = ((y + self.offset) * self.size)[view.active]
            if with_tangent:
                active_force, blocks, flux = view.state(field, total)
                for group, block, scale, geometric in zip(view.groups, blocks, self.scales, self.geometric_blocks):
                    block *= scale
                    block -= load * geometric
                    block.flat[:: len(block) + 1] += stiffness[group]
                tangent = _Blocks(view.groups, blocks, y.copy(), flux)
            else:
                active_force = view.force(field, total)
            force = np.zeros(len(y))
            force[view.active] = active_force
            force *= self.size
        drive = self.geometric @ (y + self.offset)
        elastic = stiffness * y
        residual = elastic + force - load * drive - self.pressure
        magnitude = max(
            float(np.abs(elastic).max()),
            float(np.abs(force).max()),
            abs(load) * float(np.abs(drive).max()),
            float(np.abs(self.pressure).max()),
            self.smallest_magnitude,
        )
        if tangent is not None and field is None:
            tangent = tangent - load * self.geometric
            tangent.flat[:: len(y) + 1] += stiffness
        return residual, tangent, stiffness_rate * y - drive, magnitude

    def solve(
        self,
        y: np.ndarray,
        load: float,
        direction: np.ndarray | None = None,
        with_tangent: bool = True,
        polish: int = 0,
    ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | None:
        """Newton from ``(y, load)`` at constant load, or in the plane normal to ``direction``.

        The tangent stiffness is kept while the steps shrink quickly.  Up to
        ``polish`` more steps follow as long as they reduce the residual.
        """

        y = np.array(y, dtype=float)
        residual, tangent, load_gradient, magnitude = self.equations(y, load)
        current = True
        last = math.inf
        factor = None
        tolerance = self.config.newton_tolerance * (1.0 if direction is None else ARC_TOLERANCE_FACTOR)
        for _ in range(self.config.newton_max_iterations):
            if not math.isfinite(magnitude):
                return None
            if float(np.abs(residual).max()) <= tolerance * magnitude:
                for _ in range(polish):
                    if factor is None:
                        try:
                            factor = _Factor(tangent, load_gradient, direction)
                        except np.linalg.LinAlgError:
                            break
                    step, change = factor.correction(residual)
                    better = y.copy()
                    better[factor.active] += step
                    trial = self.equations(better, load + change, False)
                    if not float(np.abs(trial[0]).max()) < float(np.abs(residual).max()):
                        break
                    y, load, residual, load_gradient, current = better, load + change, trial[0], trial[2], False
                if not current and with_tangent:
                    _, tangent, load_gradient, _ = self.equations(y, load)
                return y, load, tangent, load_gradient
            try:
                if factor is None:
                    factor = _Factor(tangent, load_gradient, direction)
            except np.linalg.LinAlgError:
                return None
            step, change = factor.correction(residual)
            size = float(np.abs(step).max())
            if not math.isfinite(size) or size > 2.0 * last:
                return None
            load += change
            y[factor.active] += step
            if size > 0.1 * last:
                residual, tangent, load_gradient, magnitude = self.equations(y, load)
                current, factor = True, None
            else:
                residual, _, load_gradient, magnitude = self.equations(y, load, False)
                current = False
            last = size
        return None

    def state(
        self, y: np.ndarray, load: float, tangent: np.ndarray, load_gradient: np.ndarray, near: np.ndarray | None = None
    ) -> _PathState:
        return _PathState(y, load, tangent, load_gradient, near)

    def norms(self) -> list[tuple[np.ndarray, float]]:
        return self.view.norms(self.size)

    def rate(self, state: _PathState, direction: np.ndarray | None) -> np.ndarray | None:
        """Return the path tangent ``dx/ds`` with ``direction . dx/ds = 1`` (None: load as parameter)."""

        if direction is None and state.load_rate is not None:
            return state.load_rate
        active, block = _active_block(state.tangent)
        gradient = state.load_gradient[active]
        try:
            _check_other_blocks(state.tangent)
            if direction is None:
                state.load_rate = _spread(active, np.append(np.linalg.solve(block, -gradient), 1.0), len(state.y))
                return state.load_rate
            unit = np.zeros(len(gradient) + 1)
            unit[-1] = 1.0
            matrix = _bordered(block, gradient, _gathered(active, direction))
            return _spread(active, np.linalg.solve(matrix, unit), len(state.y))
        except np.linalg.LinAlgError:
            return None

    def tangent_rate(self, state: _PathState, change: np.ndarray) -> np.ndarray:
        """Return the derivative of the tangent stiffness for a change of the amplitudes and the load."""

        if change is state.load_rate:
            if state.stiffness_load_rate is None:
                state.stiffness_load_rate = self._tangent_rate(state, change)
            return state.stiffness_load_rate
        return self._tangent_rate(state, change)

    def _tangent_rate(self, state: _PathState, change: np.ndarray) -> np.ndarray:
        _, stiffness_rate = self._stiffness(state.load)
        load_change, shape = float(change[-1]), change[:-1] * self.size
        field = self.runtime.membrane
        if field is None:
            q = state.y * self.size
            result = np.diag(6.0 * self.runtime.nonlinear * q * shape * self.size**2)
        else:
            self._hold(state.y, shape)
            view = self.view
            tangent = state.tangent
            flux = None
            if isinstance(tangent, _Blocks) and tangent.groups is view.groups and np.array_equal(tangent.at, state.y):
                flux = tangent.flux
            shape = shape[view.active]
            forces, blocks = None, []
            for group, modes in enumerate(view.groups):
                if flux is None:
                    total = ((state.y + self.offset) * self.size)[view.active]
                    own = view.flux(group, total)
                else:
                    own = flux[group]
                change_flux = view.flux(group, shape)
                if forces is None:
                    # The first group has all harmonics that are not zero.
                    forces = view.forces(2.0 * (own @ shape))
                product = change_flux.T @ own
                block = product + product.T
                block *= 4.0
                block += 2.0 * view.weighted(group, forces)
                block *= self.scales[group]
                block -= load_change * self.geometric_blocks[group]
                block.flat[:: len(block) + 1] += load_change * stiffness_rate[modes]
                blocks.append(block)
            return _Blocks(view.groups, blocks)
        result -= load_change * self.geometric
        result.flat[:: len(shape) + 1] += load_change * stiffness_rate
        return result


def _gathered(active: Any, values: np.ndarray) -> np.ndarray:
    """Return the entries of the active modes, and the last one."""

    return np.append(values[:-1][active], values[-1])


def _spread(active: Any, values: np.ndarray, count: int) -> np.ndarray:
    """Return a vector over ``count`` modes and the load, zero for the modes that are not active."""

    if isinstance(active, slice):
        return values
    result = np.zeros(count + 1)
    result[active], result[-1] = values[:-1], values[-1]
    return result


def _check_other_blocks(tangent: Any) -> None:
    """Raise when the tangent stiffness of the modes that are not active is singular to the last digit.

    The equations are solved for the active modes, which do not show it.  The
    whole matrix is singular then, and there is no solution.  Its sign is no
    answer: a Cholesky factor can exist by round-off.
    """

    if isinstance(tangent, _Blocks) and any(dgetrf(block)[2] > 0 for block in tangent.blocks[1:]):
        raise np.linalg.LinAlgError("Singular matrix")


class _Factor:
    """LU factor of the (bordered) tangent stiffness of the active modes; the others are only checked."""

    def __init__(self, tangent: Any, load_gradient: np.ndarray, direction: np.ndarray | None) -> None:
        _check_other_blocks(tangent)
        self.active, block = _active_block(tangent)
        self.count, self.bordered = len(load_gradient), direction is not None
        if direction is not None:
            block = _bordered(block, load_gradient[self.active], _gathered(self.active, direction))
        # The transpose of a C array needs no copy into another order.
        self.factor, self.pivots, info = dgetrf(block.T)
        if info != 0:
            raise np.linalg.LinAlgError("Singular matrix")

    def solve(self, load: np.ndarray) -> np.ndarray:
        return dgetrs(self.factor, self.pivots, load, trans=1)[0]

    def correction(self, residual: np.ndarray) -> tuple[np.ndarray, float]:
        """Return the Newton step of the active modes and of the load."""

        if not self.bordered:
            return self.solve(-residual[self.active]), 0.0
        step = self.solve(np.append(-residual[self.active], 0.0))
        return step[:-1], float(step[-1])


def _bordered(tangent: np.ndarray, load_gradient: np.ndarray, direction: np.ndarray) -> np.ndarray:
    count = len(load_gradient)
    matrix = np.empty((count + 1, count + 1))
    matrix[:count, :count] = tangent
    matrix[:count, count] = load_gradient
    matrix[count] = direction
    return matrix


def _lowest_eigenpair(matrix: np.ndarray, near: np.ndarray | None = None) -> tuple[float, np.ndarray, int]:
    """Return the lowest eigenvalue, a vector and the number of eigenvalues that are not positive.

    Large positive definite matrices use inverse iteration from ``near``.
    That can end at another eigenvalue, so the count of eigenvalues below the
    result is checked: a Cholesky factor of ``matrix - shift I`` exists only
    when all of them are above ``shift``.  Otherwise all are computed.

    The value is never below the lowest eigenvalue and at most 1e-5 of itself
    above it.  The vector has this value as its Rayleigh quotient.  With a
    second eigenvalue within that tolerance it can be any mixture of the two
    vectors, or the second one: it is a soft direction, not a unique shape.
    It is used as the start of the next iteration only; what needs the
    buckling shape itself uses ``_PathState.spectrum``.
    """

    if near is not None and len(matrix) > 60:
        try:
            factor = cho_factor(matrix, check_finite=False)
        except np.linalg.LinAlgError:
            factor = None
        if factor is not None:
            vector = near + 1.0e-2 * np.cos(np.arange(len(near)) ** 2) / math.sqrt(len(near))
            value = math.inf
            for _ in range(12):
                vector = cho_solve(factor, vector, check_finite=False)
                vector /= math.sqrt(float(vector @ vector))
                new = float(vector @ (matrix @ vector))
                if abs(new - value) <= 1.0e-6 * new:
                    shifted = matrix.copy()
                    shifted.flat[:: len(matrix) + 1] -= new * (1.0 - 1.0e-5)
                    if _is_positive_definite(shifted):
                        return new, vector, 0
                    break
                value = new
    values, vectors = np.linalg.eigh(matrix)
    return float(values[0]), vectors[:, 0], int(np.count_nonzero(~(values > 0.0)))


def _stays_stable(state: _PathState, rate: np.ndarray, distance: float) -> bool:
    """Return whether the tangent stiffness of a stable state stays positive definite within ``distance``.

    ``rate`` is the derivative of the stiffness along the path, which is
    extrapolated linearly.  Only directions that are softer than the unloaded
    flat panel are followed (``PATH_SOFT_EIGENVALUE``), all of them together:
    the stiffness of others grows with the square of the deflection, and a
    straight line through it would reach zero without a loss of stability.
    """

    tangent = state.tangent
    if isinstance(tangent, _Blocks) and isinstance(rate, _Blocks) and tangent.groups is rate.groups:
        parts = zip(tangent.blocks, rate.blocks)
    else:
        parts = iter([(np.asarray(tangent), np.asarray(rate))])
    for block, change in parts:
        if _is_positive_definite(block + distance * change):
            continue
        values, vectors = np.linalg.eigh(block)
        soft = ~(values >= PATH_SOFT_EIGENVALUE)
        vectors = vectors[:, soft]
        if not _is_positive_definite(np.diag(values[soft]) + distance * vectors.T @ change @ vectors):
            return False
    return True


def _correction_is_small(tangent: Any, corrected: Any, factor: _Factor, stable: bool) -> bool:
    """Return whether a Newton correction changes the tangent stiffness by a small part of itself.

    ``tangent`` and ``corrected`` belong to the states before and after the
    correction.  Every direction counts for itself: a large regular
    displacement does not hide a small one.  Where the stiffness is not
    positive definite the inverse of the bordered matrix takes its place;
    ``factor`` has the active modes only, the load does not act on the others.
    """

    change = corrected - tangent
    if stable:
        limit = PATH_STIFFNESS_CHANGE * tangent
        return _is_positive_definite(limit - change) and _is_positive_definite(limit + change)
    active = _active_block(change)[1]
    parts = [factor.solve(np.vstack([active, np.zeros((1, len(active)))]))[:-1]]
    if isinstance(change, _Blocks):
        try:
            parts += [np.linalg.inv(block) @ other for block, other in zip(tangent.blocks[1:], change.blocks[1:])]
        except np.linalg.LinAlgError:
            return False
    return all(float(np.linalg.norm(part, 2)) <= PATH_STIFFNESS_CHANGE for part in parts)


class _StepBound:
    """Bounds that show without a matrix product that the checks of a step hold.

    The membrane part of the scaled tangent stiffness is a quadratic form of
    the total deflection ``y``, ``B(y, y)``, with the symmetric bilinear

        2 B(u, v) = 4 (f_u^T f_v + f_v^T f_u) + 4 C : R^T (f_u v),

    ``f`` the flux.  For a group with ``Q`` and ``o`` (:meth:`_MembraneView.norms`)
    and ``F(u) = sqrt(u^T Q u)``, the Frobenius norm of ``f_u``, no eigenvalue of
    it is larger than ``8 F(u) F(v) + 4 o min(F0(u) |v|, F0(v) |u|)``, with
    ``F0`` of the first group, which has all harmonics.

    The change from one end of the step to the other is ``D = 2 B(h, d)`` and
    the load terms, ``h`` the mean of the ends and ``d`` their difference.  It
    is known.  The derivative at a state ``x`` in the direction ``r``, over the
    distance ``t``, is ``2 B(x, t r)``.  It differs from ``k D``, ``k`` the part of
    the step in ``t``, by ``2 B(x - h, t r) + 2 B(h, t r - k d)``, which is small and
    bounded as above.  A matrix that is positive definite after the bound is
    subtracted from its diagonal is so with the exact derivative too.  A margin
    for round-off is subtracted as well: a matrix that is singular to the last
    digits is left to the exact one, as is every other that the bound does not
    show to be positive definite.
    """

    def __init__(self, path: _LoadPath, segment: _Segment, tangent: _Blocks) -> None:
        self.path, self.segment, self.tangent = path, segment, tangent
        active = self.active = path.view.active
        start, end = segment.start, segment.end
        self.middle = (0.5 * (start.y + end.y) + path.offset)[active]
        self.change = (end.y - start.y)[active]
        self.load_change = end.load - start.load
        self.stiffness_change = path._stiffness(end.load)[0] - path._stiffness(start.load)[0]
        self.changes = [b - a for a, b in zip(start.tangent.blocks, end.tangent.blocks)]
        self.norms = path.norms()
        # Size of the terms that the exact matrix is the difference of: near zero its sign is that of their round-off.
        load = max(abs(start.load), abs(end.load))
        self.terms = [
            max(float(np.abs(block).max()) for block in blocks) + 1.0 + load * geometric
            for blocks, geometric in zip(
                zip(start.tangent.blocks, end.tangent.blocks, tangent.blocks), path.geometric_norms
            )
        ]

    @staticmethod
    def of(path: Any, segment: _Segment, tangent: Any) -> "_StepBound | None":
        """Return the bounds, or None when the matrices do not have the same groups."""

        view = getattr(path, "view", None)
        matrices = (segment.start.tangent, segment.end.tangent, tangent)
        if view is None or not all(isinstance(m, _Blocks) and m.groups is view.groups for m in matrices):
            return None
        return _StepBound(path, segment, tangent)

    def _sizes(self, values: np.ndarray) -> tuple[float, list[float]]:
        """Return ``|u|`` and ``F(u)`` of every group."""

        return math.sqrt(float(values @ values)), [
            math.sqrt(max(float(values @ (square @ values)), 0.0)) for square, _ in self.norms
        ]

    def _products(self, u: tuple[float, list[float]], v: tuple[float, list[float]]) -> list[float]:
        """Return the bound of ``2 B(u, v)`` for every group."""

        whole = 4.0 * min(u[1][0] * v[0], v[1][0] * u[0])
        return [8.0 * a * b + weight * whole for a, b, (_, weight) in zip(u[1], v[1], self.norms)]

    def _holds(self, blocks: Iterable[np.ndarray], bounds: Iterable[float]) -> bool:
        for block, bound, terms in zip(blocks, bounds, self.terms):
            block.flat[:: len(block) + 1] -= BOUND_ROUND_OFF * bound + CANCELLED_ROUND_OFF * terms
            if not _is_positive_definite(block):
                return False
        return True

    def stays_stable(self, state: _PathState, rate: np.ndarray, distance: float) -> bool:
        """Return whether the bound shows what :func:`_stays_stable` asks for."""

        path = self.path
        part = distance / self.segment.length
        step = abs(distance) * rate[:-1][self.active]
        offset = (state.y + path.offset)[self.active] - self.middle
        first = self._products(self._sizes(offset), self._sizes(step))
        second = self._products(self._sizes(self.middle), self._sizes(step - abs(part) * self.change))
        load = abs(abs(distance) * float(rate[-1]) - abs(part) * self.load_change)
        stiffness = np.abs(
            abs(distance) * float(rate[-1]) * path._stiffness(state.load)[1] - abs(part) * self.stiffness_change
        ).max()
        bounds = [a + b + load * c + float(stiffness) for a, b, c in zip(first, second, path.geometric_norms)]
        return self._holds((a + part * b for a, b in zip(state.tangent.blocks, self.changes)), bounds)

    def correction_is_small(self, state: _PathState, correction: np.ndarray) -> bool:
        """Return whether the bound shows what :func:`_correction_is_small` asks for a stable state."""

        path = self.path
        step = self._sizes(correction[:-1][self.active])
        first = self._products(self._sizes((state.y + path.offset)[self.active]), step)
        second = self._products(step, step)
        load = float(correction[-1])
        stiffness = np.abs(path._stiffness(state.load + load)[0] - path._stiffness(state.load)[0]).max()
        bounds = [
            a + 0.5 * b + abs(load) * c + float(stiffness) for a, b, c in zip(first, second, path.geometric_norms)
        ]
        return self._holds((PATH_STIFFNESS_CHANGE * block for block in state.tangent.blocks), bounds)


def _step_stays_stable(
    path: _LoadPath, bound: _StepBound | None, state: _PathState, rate: np.ndarray, distance: float
) -> bool:
    """Return :func:`_stays_stable` for the derivative of the stiffness in the direction ``rate``."""

    if bound is not None and bound.stays_stable(state, rate, distance):
        return True
    return _stays_stable(state, path.tangent_rate(state, rate), distance)


def _checked_segment(
    path: _LoadPath,
    start: _PathState,
    start_rate: np.ndarray,
    end: _PathState,
    direction: np.ndarray | None,
    length: float,
) -> tuple[_Segment, _PathState] | None:
    """Return the segment between two states when they belong to the same branch, or None.

    Two converged states may lie on different branches with limit points
    between them.  The segment is accepted when

    * the cubic through both states and their tangents meets the equilibrium
      half-way: the Newton correction there is below
      ``PATH_MIDPOINT_TOLERANCE`` of the step;
    * that correction changes the tangent stiffness by at most
      ``PATH_STIFFNESS_CHANGE`` of itself in every direction.  A jump of one
      amplitude shows here, however large the displacement of the others is;
    * the tangent stiffness is positive definite at the end and half-way, and
      none of its eigenvalues below that of the unloaded flat panel
      extrapolates to zero, from either end or from the middle, within the
      whole step (constant load) or the half next to it (arc).  Towards a
      limit point an eigenvalue falls with the root of the distance in load,
      and linearly with the distance along the path.

    This is a check at three points of the step with first derivatives, not a
    proof for every nonlinear system.  Not checked: the path between these
    points where all of them agree (a pair of limit points within a small part
    of the step, without an effect on the stiffness, its derivative and the
    equilibrium at the ends and half-way), and eigenvalues that start above
    that of the unloaded panel and fall below zero and back within one step.
    After a critical point in an arc step (one negative eigenvalue) only the
    part before it is followed; the point itself is located separately.
    """

    end_rate = path.rate(end, direction)
    if end_rate is None or (direction is None and end.negative):
        return None
    line = np.zeros(len(start.y) + 1)
    if direction is None:
        line[-1] = 1.0
    segment = _Segment(start, end, line if direction is None else direction, length, start_rate, end_rate)
    middle = segment.point(0.5 * length)
    residual, tangent, load_gradient, magnitude = path.equations(middle[:-1], float(middle[-1]))
    try:
        factor = _Factor(tangent, load_gradient, segment.direction)
    except np.linalg.LinAlgError:
        return None
    first = _spread(factor.active, np.append(*factor.correction(residual)), len(residual))
    weight = path_weight(path, end)
    chord = np.append(end.y - start.y, weight * (end.load - start.load))
    distance = math.sqrt(float(chord @ chord))
    first_size = math.sqrt(float(first[:-1] @ first[:-1]) + (weight * float(first[-1])) ** 2)
    if not first_size <= PATH_MIDPOINT_TOLERANCE * distance:
        return None
    between = path.state(middle[:-1], float(middle[-1]), tangent, load_gradient)
    if direction is None and between.negative:
        return None
    bound = _StepBound.of(path, segment, tangent)
    if bound is None or between.negative or not bound.correction_is_small(between, first):
        corrected = path.equations(middle[:-1] + first[:-1], float(middle[-1] + first[-1]))[1]
        if not _correction_is_small(tangent, corrected, factor, not between.negative):
            return None
    reach = length if direction is None else 0.5 * length
    if not start.negative and not between.negative:
        if not _step_stays_stable(path, bound, start, start_rate, reach):
            return None
        unit = np.zeros(len(factor.pivots))
        unit[-1] = 1.0
        # Kept with the state, as the derivative of the stiffness is needed in both directions.
        between.load_rate = middle_rate = _spread(factor.active, factor.solve(unit), len(residual))
        if not _step_stays_stable(path, bound, between, middle_rate, -reach):
            return None
        if not end.negative:
            if not _step_stays_stable(path, bound, between, middle_rate, reach):
                return None
            if not _step_stays_stable(path, bound, end, end_rate, -reach):
                return None
    return segment, between


def _step_from(
    path: _LoadPath,
    state: _PathState,
    rate: np.ndarray,
    guess: np.ndarray,
    load: float,
    direction: np.ndarray | None,
    length: float,
) -> tuple[_Segment, bool] | None:
    """Solve for the next state and check the step; None when it is not accepted.

    Returned with the step is whether the stiffness is not positive definite
    half-way.  A step that was taken before from the same state is not solved
    again (:attr:`_LoadPath.known_steps`).  Kept are the vectors only, of steps
    between stable states that do not change the symmetry of the deflection.
    """

    known, key, view = path.known_steps, None, getattr(path, "view", None)
    if known is not None and state.near is None:
        key = (view, path.reduced, state.y.tobytes(), state.load, guess.tobytes(), load, length)
        key += (None if direction is None else direction.tobytes(),)
        if key in known:
            if known[key] is None:
                return None
            *end, end_rate, line = known[key]
            return _Segment(state, _KnownState(path, *end), line, length, rate, end_rate), False
    found = path.solve(guess, load, direction)
    end = None if found is None else path.state(*found)
    checked = None
    if end is not None and (direction is None or end.negative <= 1):
        checked = _checked_segment(path, state, rate, end, direction, length)
    if key is not None and path.view is view:
        if checked is None:
            known[key] = None
        elif not state.negative and not end.negative and not checked[1].negative:
            end_rate = path.rate(end, None)
            if end_rate is not None:
                kept = (end.y, end.load, end.load_gradient, end_rate, checked[0].end_rate, checked[0].direction)
                for value in (kept[0], *kept[2:]):
                    value.setflags(write=False)
                known[key] = kept
    return None if checked is None else (checked[0], bool(checked[1].negative))


def path_weight(path: _LoadPath, state: _PathState) -> float:
    """Return the weight of the load factor in the arc length (same size as the state)."""

    total = state.y + path.offset
    return max(math.sqrt(float(total @ total)) / max(abs(state.load), EPS), EPS)


@dataclass
class _PathResult:
    """End of a load path: ``kind`` is yield, stability, passed, range or non-convergence."""

    kind: str
    load: float
    amplitudes: np.ndarray
    steps: int = 0
    rejected: int = 0
    smallest: float | None = None
    largest: float | None = None
    stability: dict[str, Any] | None = None
    # The loads at which the path went over into another buckled form.
    changes: tuple[float, ...] = ()


class _NotANumber(ArithmeticError):
    """A check on the load path has no value."""


def _follow_load_path(
    path: _LoadPath,
    amplitudes: Sequence[float],
    start_ratio: float,
    yield_ratio: Any,
    limit: float,
    reference: Mapping[str, Any],
    stop: float | None = None,
    next_form: Any = None,
) -> _PathResult:
    """Follow the path from zero load to the first failure, see :func:`_followed_load_path`.

    A yield ratio that is not a number passes every comparison, or fails it,
    by chance, and a negative one is none.  Nothing is known about the panel then: the kind is
    ``non-convergence``, and the panel is refused.  The same goes for an
    eigenvalue problem without a solution.  An infinite ratio is a failure.
    """

    def checked(state: Sequence[float], load: float) -> float:
        value = yield_ratio(state, load)
        if not value >= 0.0:
            raise _NotANumber
        return value

    if start_ratio >= 0.0:
        try:
            return _followed_load_path(path, amplitudes, start_ratio, checked, limit, reference, stop, next_form)
        except (_NotANumber, np.linalg.LinAlgError):
            pass
    return _PathResult("non-convergence", 0.0, np.asarray(amplitudes, dtype=float))


def _followed_load_path(
    path: _LoadPath,
    amplitudes: Sequence[float],
    start_ratio: float,
    yield_ratio: Any,
    limit: float,
    reference: Mapping[str, Any],
    stop: float | None = None,
    next_form: Any = None,
) -> _PathResult:
    """Follow the path from zero load to the first failure.

    ``yield_ratio(amplitudes, load)`` fails at ``limit``.  Steps are taken at
    constant load first and along the arc when such a step is not accepted
    (near a limit point or a change of the buckled shape).  Without failure
    up to ``stop`` the kind is ``passed``.  With ``next_form`` the path goes on
    after a loss of stability, see :func:`_in_next_form`.
    """

    config = path.config
    y = np.asarray(amplitudes, dtype=float) / path.size
    residual_state = path.equations(y, 0.0)
    state = path.state(y, 0.0, residual_state[1], residual_state[2])
    ratio = start_ratio
    end_load = reference["load_range"] if stop is None else min(stop, reference["load_range"])
    result = _PathResult("range" if stop is None else "passed", 0.0, path.amplitudes(state))
    largest_step = math.inf if config.max_load_step is None else max(config.max_load_step, EPS)
    step = min(max(config.initial_load_step, EPS), largest_step)
    arc: float | None = None
    branch_direction: np.ndarray | None = None

    def locate_yield(
        start: _PathState, between: Any, low_ratio: float, high_load: float, high_ratio: float
    ) -> _PathResult | None:
        """Return the load from ``start`` to ``high_load`` at which yield is reached; ``between(load)`` is a guess.

        None when an equilibrium between them is not found: that says nothing
        about yield, and the step has to be shorter.
        """

        def amplitudes_at(load: float) -> np.ndarray | None:
            # Closer than on the path: the yield load is located to FAILURE_LOAD_TOLERANCE.
            found = path.solve(between(load), load, None, False, polish=2)
            return None if found is None else found[0] * path.size

        def evaluate(load: float) -> float | None:
            state = amplitudes_at(load)
            return None if state is None else yield_ratio(state, load)

        load = _refine_failure_load(evaluate, start.load, low_ratio, high_load, high_ratio, limit)
        final = None if load is None else path.solve(between(load), load, None, True, polish=2)
        if final is None or not _is_positive_definite(final[2]):
            return None
        result.kind, result.load, result.amplitudes = "yield", load, final[0] * path.size
        return result

    def arc_length(state: _PathState, rate: np.ndarray, length: float) -> float:
        """Return the length along the arc of a step ``length`` in the load."""

        weight = path_weight(path, state) if state.load > 0.0 else path_weight(
            path, replace(state, y=state.y + length * rate[:-1], load=state.load + length)
        )
        return length * math.sqrt(float(rate[:-1] @ rate[:-1]) + weight * weight)

    while state.load < end_load * (1.0 - 1.0e-9) and result.steps + result.rejected < PATH_MAX_STEPS:
        if path.kink is not None and not path.reduced and state.load >= path.kink * (1.0 - 1.0e-12):
            path.reduced = True
            fresh = path.equations(state.y, state.load)
            state = path.state(state.y, state.load, fresh[1], fresh[2])
        barrier = end_load if path.kink is None or path.reduced else min(end_load, path.kink)
        allowed = _next_load_step(step, state.load, reference)
        segment = None
        if arc is None:
            rate = path.rate(state, None)
            target = min(state.load + allowed, barrier)
            if barrier - target < 1.0e-6 * barrier:
                target = barrier
            length = target - state.load
            if rate is not None:
                checked = _step_from(path, state, rate, state.y + length * rate[:-1], target, None, length)
                segment = None if checked is None else checked[0]
            if segment is None:
                result.rejected += 1
                if rate is None:
                    result.kind = "non-convergence"
                    return result
                arc = 0.5 * arc_length(state, rate, length)
                continue
            shorter = 0.5 * arc_length(state, rate, length)
        else:
            weight = path_weight(path, state) if state.load > 0.0 else 1.0 / max(allowed, EPS)
            rate = path.rate(state, None)
            if rate is None:
                result.kind = "non-convergence"
                return result
            if arc < PATH_MIN_ARC * max(weight * state.load, math.sqrt(float(state.y @ state.y)), EPS):
                result.kind = "non-convergence"
                return result
            metric = np.append(np.ones(len(state.y)), weight * weight)
            speed = math.sqrt(float(rate @ (metric * rate)))
            arc = min(arc, allowed * speed)
            unit = rate / speed
            direction = metric * unit
            guess = np.append(state.y, state.load) + arc * unit
            checked = _step_from(path, state, unit, guess[:-1], float(guess[-1]), direction, arc)
            if checked is None:
                result.rejected += 1
                arc *= 0.5
                continue
            segment, soft_middle = checked
            shorter = 0.5 * arc
            top = segment.load_maximum()
            if top is not None or segment.end.negative or soft_middle:
                outcome = _critical_point(path, segment, top)
                if outcome is None:
                    result.rejected += 1
                    arc *= 0.5
                    continue
                critical, kind = outcome
                if critical.load >= barrier:
                    # The critical point is beyond the end of this part of the path.
                    segment = _segment_to_load(path, segment, barrier)
                    if (
                        segment is None
                        and barrier == stop
                        and yield_ratio(path.amplitudes(critical), critical.load) < limit
                    ):
                        # Just below a critical point no state may be found, but the path has passed the load asked for.
                        return result
                    if segment is None:
                        result.rejected += 1
                        arc *= 0.5
                        continue
                else:
                    value = yield_ratio(path.amplitudes(critical), critical.load)
                    if value >= limit:
                        short = _segment_to_load(path, segment, critical.load, critical)
                        located = locate_yield(state, (short or segment).at_constant_load, ratio, critical.load, value)
                        if located is not None:
                            return located
                        result.rejected += 1
                        arc = shorter
                        continue
                    before, share, branch = value, math.inf, None
                    while kind == "bifurcation":
                        branch = _stable_branch(path, critical, share)
                        if branch is None:
                            break
                        value = yield_ratio(path.amplitudes(branch[0]), branch[0].load)
                        if value < limit:
                            break
                        guess = _branch_guess(critical, branch[0])
                        located = locate_yield(critical, guess, before, branch[0].load, value)
                        if located is not None:
                            return located
                        share = branch[0].load / critical.load - 1.0
                    landing = None
                    if branch is None and next_form is not None and not math.isfinite(share):
                        branch = _in_next_form(path, critical, next_form)
                        value = math.inf if branch is None else yield_ratio(path.amplitudes(branch[0]), branch[0].load)
                        if value < limit:
                            result.changes += (critical.load,)
                        else:
                            # No other form is found, or it yields at once: the plate has reached its capacity.
                            landing = {"found": branch is not None, "yield_utilization": None if branch is None else value}
                            branch = None
                    if branch is None:
                        result.kind, result.load = "stability", critical.load
                        if math.isfinite(share):
                            # The branch is stable, but yield on it was not located.
                            result.kind = "non-convergence"
                        result.amplitudes = path.amplitudes(critical)
                        result.stability = _stability_record(path, critical, state, kind)
                        if landing is not None:
                            result.stability["next_form"] = landing
                        return result
                    result.steps += 1
                    state, arc = branch
                    ratio = value
                    if next_form is not None:
                        result.load, result.amplitudes = state.load, path.amplitudes(state)
                    continue
            elif segment.end.load > barrier:
                segment = _segment_to_load(path, segment, barrier)
                if segment is None:
                    result.rejected += 1
                    arc *= 0.5
                    continue
            if arc >= 0.5 * allowed * speed:
                arc = None
            else:
                arc *= 2.0

        taken = segment.end.load - segment.start.load
        value = yield_ratio(path.amplitudes(segment.end), segment.end.load)
        if value >= limit:
            located = locate_yield(segment.start, segment.at_constant_load, ratio, segment.end.load, value)
            if located is None:
                result.rejected += 1
                arc = shorter
                continue
        result.steps += 1
        result.smallest = taken if result.smallest is None else min(result.smallest, taken)
        result.largest = taken if result.largest is None else max(result.largest, taken)
        if value >= limit:
            return located
        state, ratio = segment.end, value
        result.load, result.amplitudes = state.load, path.amplitudes(state)
        step = min(step * config.load_step_growth, largest_step)
    if state.load < end_load * (1.0 - 1.0e-9):
        result.kind = "non-convergence"
    return result


def _segment_to_load(
    path: _LoadPath, segment: _Segment, load: float, end: _PathState | None = None
) -> _Segment | None:
    """Return the part of a checked segment up to a load."""

    if end is None:
        top = segment.load_maximum()
        low, high = 0.0, segment.length if top is None else top
        for _ in range(60):
            middle = 0.5 * (low + high)
            low, high = (middle, high) if segment.load(middle) < load else (low, middle)
        found = path.solve(segment.point(0.5 * (low + high))[:-1], load)
        if found is None:
            return None
        end = path.state(*found)
        if end.negative:
            return None
    length = float(segment.direction @ np.append(end.y - segment.start.y, end.load - segment.start.load))
    rate = path.rate(end, segment.direction)
    if rate is None or length <= 0.0:
        return None
    return _Segment(segment.start, end, segment.direction, length, segment.start_rate, rate)


def _critical_point(
    path: _LoadPath, segment: _Segment, top: float | None
) -> tuple[_PathState, str] | None:
    """Return the first point of the segment at which the tangent stiffness is singular.

    At a limit point the load is stationary; at a bifurcation the load still
    grows.  Of the states found on both sides of a bifurcation the one closest
    to it counts; its lowest eigenvalue is at most ``CRITICAL_EIGENVALUE``,
    positive, negative or exactly zero.  None when there is no such state, when
    the point is not isolated, or when there is none and only the interpolated
    state half-way is unstable (shorter step needed).
    """

    low, high = 0.0, segment.length
    if top is not None:
        # The load maximum of the cubic, corrected until it stays in place.
        part, base = segment, 0.0
        state = None
        for _ in range(12):
            if top <= 0.0 or top > part.length:
                return None
            point = part.point(top)
            found = path.solve(point[:-1], float(point[-1]), segment.direction)
            if found is None:
                return None
            state = path.state(*found)
            rate = path.rate(state, segment.direction)
            if rate is None:
                return None
            if abs(float(rate[-1])) * segment.length <= LIMIT_POINT_TOLERANCE * state.load:
                break
            if float(rate[-1]) < 0.0:
                part = _Segment(part.start, state, segment.direction, top, part.start_rate, rate)
            else:
                remaining = part.length - top
                part = _Segment(state, part.end, segment.direction, remaining, rate, part.end_rate)
                base += top
            top = part.load_maximum()
            if top is None:
                return None
        if state is None or state.negative > 1:
            return None
        if state.negative and abs(state.lowest) > 1.0e-2:
            # The stiffness is singular before the load is stationary.
            high = base + (top or 0.0)
        else:
            return state, "limit-point"
    best, passed, near = None, segment.end.negative > 0, None
    for _ in range(60):
        middle = 0.5 * (low + high)
        point = segment.point(middle)
        found = path.solve(point[:-1], float(point[-1]), segment.direction)
        if found is None:
            return None
        state = path.state(*found, near)
        near = state.vector
        if state.negative > 1:
            return None
        if best is None or abs(state.lowest) < abs(best.lowest):
            best = state
        if state.negative:
            high, passed = middle, True
        else:
            low = middle
        if abs(state.lowest) <= 1.0e-7 or high - low <= 1.0e-9 * segment.length:
            break
    if not passed or best is None or abs(best.lowest) > CRITICAL_EIGENVALUE:
        return None
    return best, "bifurcation"


def _stable_branch(
    path: _LoadPath, critical: _PathState, below: float = math.inf
) -> tuple[_PathState, float] | None:
    """Return a state on the stable branch beyond a symmetric bifurcation, or None.

    Its load is above the critical one by less than the part ``below``.

    A deflection that is symmetric in the imperfection and the loads reaches a
    point where an antimetric shape ``v`` joins it.  Koiter's reduced energy
    ``b eps^4`` at that load decides: with ``b > 0`` stable states continue at
    growing load without a jump; otherwise the state is lost.
    """

    field = path.runtime.membrane
    # The stiffness is singular, or almost, in the direction v alone.  The path
    # of the symmetric deflection has no part in it: the other directions give
    # its rate, whatever the last digits of the eigenvalue are.
    values, vectors = critical.spectrum
    if not np.all(values[1:] > 0.0):
        return None
    v = vectors[:, 0]
    primary = -vectors[:, 1:] @ ((vectors[:, 1:].T @ critical.load_gradient) / values[1:])
    along = float(v @ critical.load_gradient)
    fall = float(v @ np.asarray(path.tangent_rate(critical, np.append(primary, 1.0))) @ v)
    if not fall < 0.0:
        return None
    shape = v * path.size
    if field is None:
        q = critical.y * path.size
        cubic = float(np.sum(path.runtime.nonlinear * q * shape**3))
        load_vector = 3.0 * path.size * path.runtime.nonlinear * q * shape**2
        own_energy = 0.25 * float(np.sum(path.runtime.nonlinear * shape**4))
    else:
        gradients = _coupling_gradients(field, (critical.y + path.offset) * path.size)
        shape_gradients = _coupling_gradients(field, shape)
        linear, square = 2.0 * gradients @ shape, shape_gradients @ shape
        energy_linear, energy_square = _energy_product(field, linear), _energy_product(field, square)
        cubic = float(linear @ energy_square)
        load_vector = path.size * (2.0 * gradients.T @ energy_square + 2.0 * shape_gradients.T @ energy_linear)
        own_energy = 0.5 * float(square @ energy_square)
    # The other shapes follow the deflection in ``v`` and lower its energy; a single mode has none.
    parts = (vectors.T @ load_vector)[1:]
    second = -vectors[:, 1:] @ (parts / values[1:])
    quartic = own_energy - 0.5 * float(np.sum(parts * parts / values[1:]))
    if not quartic > 0.0:
        return None
    direction = np.append(v, 0.0)
    for share in (1.0e-3, 1.0e-4, 1.0e-5):
        if share >= 0.5 * below:
            continue
        growth = share * critical.load
        size = math.sqrt(-fall * growth / (4.0 * quartic))
        if abs(cubic) > 1.0e-2 * quartic * size or abs(along) > 1.0e-2 * abs(fall) * size:
            # Not symmetric in v: no branch point.
            return None
        guess = critical.y + primary * growth + size * v + size * size * second
        found = path.solve(guess, critical.load + growth, direction)
        if found is None:
            continue
        state = path.state(*found)
        gap = state.y - guess
        if state.negative or state.load <= critical.load or math.sqrt(float(gap @ gap)) > 0.2 * size:
            continue
        return state, 2.0 * size
    return None


def _in_next_form(path: _LoadPath, critical: _PathState, next_form: Any) -> tuple[_PathState, None] | None:
    """Return the stable state that the plate takes just above the load at which it lost its stability, or None.

    ``next_form(amplitudes, load)`` returns its amplitudes, or None.
    """

    load = critical.load * (1.0 + NEXT_FORM_LOAD_STEP)
    amplitudes = next_form(path.amplitudes(critical), load)
    if amplitudes is None:
        return None
    y = np.asarray(amplitudes, dtype=float) / path.size
    equations = path.equations(y, load)
    state = path.state(y, load, equations[1], equations[2])
    return None if state.negative else (state, None)


def _branch_guess(critical: _PathState, end: _PathState) -> Any:
    """Return the amplitudes as a function of the load on a branch between its start and the state ``end``.

    The share of the buckling shape grows with the root of the load beyond the
    bifurcation, the rest linearly.
    """

    change = end.y - critical.y
    vector = critical.spectrum[1][:, 0]
    shape = float(vector @ change) * vector

    def guess(load: float) -> np.ndarray:
        part = max(0.0, (load - critical.load) / (end.load - critical.load))
        return critical.y + math.sqrt(part) * shape + part * (change - shape)

    return guess


def _stability_record(
    path: _LoadPath, critical: _PathState, last: _PathState, kind: str
) -> dict[str, Any]:
    modes = path.runtime.modes
    # All directions that are singular together count: which vectors they are
    # described by is arbitrary.
    values, vectors = critical.spectrum
    weights = np.sum(vectors[:, values <= values[0] + 1.0e-3] ** 2, axis=1)
    share = float(
        sum(weight for mode, weight in zip(modes, weights) if mode.family in GLOBAL_STABILITY_FAMILIES)
    ) / max(float(np.sum(weights)), EPS)
    return {
        "load_factor": critical.load,
        "last_stable_load_factor": last.load,
        "first_unstable_load_factor": critical.load,
        "lowest_scaled_eigenvalue": critical.lowest,
        "previous_lowest_scaled_eigenvalue": last.lowest,
        "global_share": share,
        "dominant_mode": modes[int(np.argmax(weights))].label,
        "type": kind,
    }


def _mode_amplitude_summary(
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
) -> dict[str, Any]:
    family_maxima: dict[str, dict[str, float | str]] = {}
    max_amplitude = 0.0
    for mode, amplitude in zip(modes, amplitudes):
        magnitude = abs(amplitude)
        max_amplitude = max(max_amplitude, magnitude)
        current = family_maxima.get(mode.family)
        if current is None or magnitude > float(current["amplitude"]):
            family_maxima[mode.family] = {
                "mode": mode.label,
                "amplitude": magnitude,
                "signed_amplitude": amplitude,
            }
    return {
        "max_amplitude": max_amplitude,
        "families": family_maxima,
    }


def _largest_ratio(*values: float | None) -> float:
    """Return the largest ratio, NaN when one of them is missing, negative or not a number: ``max`` would drop it.

    An infinite one stays: the load is beyond a stability limit.
    """

    return max(values) if all(value is not None and value >= 0.0 for value in values) else math.nan


def _largest_stress(*values: float) -> float:
    """Return the largest stress, of either sign, NaN when one of them is not a number: ``max`` would drop it."""

    return math.nan if any(math.isnan(value) for value in values) else max(values)


def _stress_von_mises(sigma_x: float, sigma_y: float, tau_xy: float) -> float:
    return math.sqrt(max(sigma_x**2 - sigma_x * sigma_y + sigma_y**2 + 3.0 * tau_xy**2, 0.0))


def _mode_curvatures(
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    x: float,
    y: float,
    family: str | Sequence[str] | None = None,
) -> tuple[float, float, float]:
    families = (
        None
        if family is None
        else {family}
        if isinstance(family, str)
        else set(family)
    )
    d2x = 0.0
    d2y = 0.0
    dxy = 0.0
    for mode, amplitude in zip(modes, amplitudes):
        if families is not None and mode.family not in families:
            continue
        sin_x = math.sin(mode.kx * x)
        sin_y = math.sin(mode.ky * y) if mode.n > 0 else 1.0
        cos_x = math.cos(mode.kx * x)
        cos_y = math.cos(mode.ky * y)
        d2x -= amplitude * mode.kx * mode.kx * sin_x * sin_y
        d2y -= amplitude * mode.ky * mode.ky * sin_x * sin_y
        dxy += amplitude * mode.kx * mode.ky * cos_x * cos_y
    return d2x, d2y, dxy


def _pressure_stiffener_bending_moment(panel: S3PanelInput) -> float:
    """Return the first-order pressure bending moment at the frame, or at midspan of sniped stiffeners.

    The clamped continuous beam carries ``p s L^2 / 12`` at the frame support
    and ``p s L^2 / 24`` at midspan; :func:`_clamped_beam_column_shape` gives
    the moments between and the amplification by the axial force.  Sniped
    stiffeners are simply supported with the midspan moment ``p s L^2 / 8``.
    """

    if panel.pressure <= 0.0:
        return 0.0
    span_factor = 12.0 if panel.stiffener_boundary == "Cont" else 8.0
    return panel.pressure * panel.width * panel.length**2 / span_factor


def s3_pressure_capacity_limits(
    panel: S3PanelInput,
    section: S3SectionProperties,
) -> dict[str, float]:
    """Return the PULS S3 lateral pressure limits from linear beam/strip theory.

    PULS User Manual Sec.3.13 defines three maximum pressure criteria:

    * ``stiffener_bending``: first bending stress yield at the support of the
      stiffener/plate unit, ``p_Fs = 12 sigma_F W_min / (s L^2)`` with the
      section modulus taken at the stiffener flange mid-plane.  The clamped
      span factor 12 applies to continuous stiffeners; simply supported beam
      theory gives 8 for sniped stiffeners.
    * ``web_shear``: first pure shear yield in the stiffener web for the
      clamped stiffener, ``p_s = 2 V_s / (s L)`` with
      ``V_s = sigma_F t_w I / (sqrt(3) S_p)`` and the first moment of area
      ``S_p = s t_p z_g + t_w (z_g - t_p / 2)^2 / 2`` at the neutral axis.
    * ``plate_bending``: first surface yield from pure local bending of the
      clamped plate strip between stiffeners, ``p_F = 2 (t / s)^2 sigma_F``.

    The manual enforces the two stiffener limits ("Two different pressure
    limits are specified ...") while the plate strip value is reported as
    being "of practical interest" only, so ``minimum`` covers the enforced
    pair and ``plate_bending`` stays informational.
    """

    span_factor = 12.0 if panel.stiffener_boundary == "Cont" else 8.0
    spacing = max(panel.width, EPS)
    span = max(panel.length, EPS)
    centroid = section.centroid_from_plate_midplane
    flange_mid_distance = (
        0.5 * panel.plate_thickness
        + panel.stiffener_height
        + 0.5 * (0.0 if panel.stiffener_type == "Flatbar" else panel.flange_thickness)
        - centroid
    )
    minimum_section_modulus = section.inertia_x / max(abs(flange_mid_distance), EPS)
    stiffener_bending = (
        span_factor
        * panel.yield_stress_stiffener
        * minimum_section_modulus
        / (spacing * span**2)
    )

    first_moment = spacing * panel.plate_thickness * abs(centroid) + 0.5 * max(
        panel.web_thickness, EPS
    ) * max(abs(centroid) - 0.5 * panel.plate_thickness, 0.0) ** 2
    shear_yield_force = (
        panel.yield_stress_stiffener
        * panel.web_thickness
        * section.inertia_x
        / (math.sqrt(3.0) * max(first_moment, EPS))
    )
    web_shear = 2.0 * shear_yield_force / (spacing * span)

    plate_bending = (
        2.0
        * (panel.plate_thickness / spacing) ** 2
        * panel.yield_stress_plate
    )
    return {
        "stiffener_bending": stiffener_bending,
        "web_shear": web_shear,
        "plate_bending": plate_bending,
        "minimum": min(stiffener_bending, web_shear),
        "span_factor": span_factor,
        "minimum_section_modulus": minimum_section_modulus,
        "first_moment_of_area": first_moment,
    }


def u3_pressure_capacity_limit(panel: U3PanelInput) -> dict[str, float]:
    """Return the PULS U3 lateral pressure limit from linear strip theory.

    PULS User Manual Sec.2.10: ``p_f = 2 (t / s)^2 sigma_F`` corresponds to
    first material yielding in the extreme fibre along the long edges of a
    clamped plate unit strip, with ``s`` the shortest plate dimension.
    """

    short_side = max(min(panel.length, panel.width), EPS)
    plate_bending = (
        2.0 * (panel.plate_thickness / short_side) ** 2 * panel.yield_stress_plate
    )
    return {
        "plate_bending": plate_bending,
        "minimum": plate_bending,
        "short_side": short_side,
    }


def _sniped_column_force(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    local_reference_factor: float | None,
) -> float:
    """Return the elastic column force of a sniped stiffener with its plating.

    Euler force over the span.  In axial compression it is reduced when the
    plating buckles first, by the same rule as the global elastic factors: the
    mean of the uncoupled and the local buckling load.
    """

    euler_force = (
        math.pi**2 * panel.elastic_modulus * stiffener_section.inertia_x / max(panel.length**2, EPS)
    )
    if panel.axial_stress <= EPS or local_reference_factor is None:
        return euler_force
    local_force = local_reference_factor * panel.axial_stress * gross_section.area
    return min(euler_force, 0.5 * (euler_force + local_force))


def _sniped_stiffener_moments(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    load_factor: float,
    column_force: float,
) -> dict[str, Any]:
    """Return the bending moments of a sniped stiffener with its attached plating.

    Simply supported beam-column over the span.  Outside the snipe only the
    plate carries stress, so the axial force ``N = sigma_x A`` (compression
    positive) enters at the plate mid-plane, at the distance ``e`` from the
    centroid.  Moments that compress the plate are positive.  With
    ``r = N / N_E`` and ``u = (pi / 2) sqrt(|r|)``:

    * at the ends ``M = N e``, and from the transverse stress of the plate
      ``- nu sigma_y A_p e``: the pair of stresses of
      :func:`_transverse_strain_shares` has this moment, which a hinged end
      releases (``strain_ends``, one value per end);
    * at midspan ``M = N e S + (p s L^2 / 8) 2 |S - 1| / u^2`` with ``S = sec(u)``
      in compression and ``sech(u)`` in tension (1 and 1 without axial force);
    * the bow ``w0 = L / 1000`` in either direction, ``N w0 / (1 - r)``.

    Only the axial force amplifies; global buckling under transverse stress
    and shear is limited separately.  Lateral pressure on the plate side bends
    the span so that the plate is compressed; on the stiffener side the
    pressure moment changes sign.
    """

    eccentricity = float(stiffener_section.centroid_from_plate_midplane)
    force = load_factor * panel.axial_stress * gross_section.area
    end_moment = force * eccentricity
    strain_ends = tuple(
        -load_factor * panel.poisson_ratio * transverse * stiffener_section.plate_area * eccentricity
        for transverse in (panel.transverse_stress_1, panel.transverse_stress_2)
    )
    ratio = force / max(column_force, EPS)
    if ratio >= 1.0:
        return {
            "eccentricity": eccentricity,
            "parameter": math.inf,
            "end": end_moment,
            "strain_ends": strain_ends,
            "eccentric_midspan": math.inf,
            "pressure_midspan": math.inf,
            "bow_midspan": math.inf,
        }
    parameter = 0.5 * math.pi * math.sqrt(abs(ratio))
    # sech(u) underflows harmlessly for long spans in tension
    secant = 1.0 / math.cos(parameter) if ratio > 0.0 else 1.0 / math.cosh(min(parameter, 700.0))
    pressure_factor = 2.0 * abs(secant - 1.0) / parameter**2 if parameter > 1.0e-4 else 1.0
    return {
        "eccentricity": eccentricity,
        "parameter": math.copysign(parameter, ratio),
        "end": end_moment,
        "strain_ends": strain_ends,
        "eccentric_midspan": end_moment * secant,
        "pressure_midspan": _pressure_stiffener_bending_moment(panel) * pressure_factor,
        "bow_midspan": 0.001 * panel.length * force / (1.0 - ratio),
    }


def _sniped_stiffener_yield_ratios(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    load_factor: float,
    effective_axial_stress: float,
    torsional: Mapping[str, Any],
    column_force: float,
    global_elastic_factor: float | None,
) -> dict[str, Any]:
    """Return the first-yield ratios of a sniped stiffener with its plating.

    Checked are the snipe, where the plate alone carries the axial force
    together with the transverse and shear stress (von Mises), and every
    section of the beam-column of :func:`_sniped_stiffener_moments`:
    the free edge and the root of the stiffener and, with the shear stress and
    the transverse stress of that section, both plate surfaces.  The bow is
    checked in both directions and the span with and without the lateral
    pressure (on ``pressure_side``), so that no load relieves another that may
    be absent.

    ``stiffener_induced_stress`` and ``plate_induced_stress`` describe the
    governing place: ``ratio`` is ``|stress| / limit``, with the von Mises
    stress in the plate.

    The governing section is searched for every combination on
    ``SNIPED_STATIONS`` stations, closer towards the ends where the moment in
    tension changes fastest, and refined by the parabola through the highest
    station and its neighbours.
    """

    moments = _sniped_stiffener_moments(
        panel, gross_section, stiffener_section, load_factor, column_force
    )
    shear = load_factor * panel.shear_stress
    transverse_ends = [load_factor * panel.transverse_stress_1, load_factor * panel.transverse_stress_2]
    plate_only_stress = (
        load_factor
        * panel.axial_stress
        * gross_section.area
        / max(panel.width * panel.plate_thickness, EPS)
    )
    snipe_stress = _largest_stress(
        *(_stress_von_mises(plate_only_stress, transverse, shear) for transverse in transverse_ends)
    )
    snipe_ratio = snipe_stress / max(panel.yield_stress_plate, EPS)

    result = {
        "snipe": {"plate_stress": plate_only_stress, "ratio": snipe_ratio},
        "moments": moments,
        "stiffener_induced": 0.0,
        "plate_induced": snipe_ratio,
        "stiffener_moment": moments["end"],
        "plate_moment": moments["end"],
        "stiffener_induced_stress": {"stress": 0.0, "ratio": 0.0, "limit": max(panel.yield_stress_stiffener, EPS)},
        "plate_induced_stress": {
            "check": "snipe",
            "stress": snipe_stress,
            "ratio": snipe_ratio,
            "limit": max(panel.yield_stress_plate, EPS),
        },
    }
    if math.isinf(moments["bow_midspan"]) or (
        global_elastic_factor is not None and load_factor >= global_elastic_factor - EPS
    ):
        # No equilibrium at the elastic column load, nor beyond global buckling
        # under any other stress.
        beyond = {"check": "elastic buckling", "stress": math.inf, "ratio": math.inf}
        return {
            **result,
            "stiffener_induced": math.inf,
            "plate_induced": math.inf,
            "stiffener_induced_stress": {**result["stiffener_induced_stress"], **beyond},
            "plate_induced_stress": {**result["plate_induced_stress"], **beyond},
        }

    end_axial_stress = load_factor * panel.axial_stress * gross_section.area / max(stiffener_section.area, EPS)
    # One row per combination: membrane stress shed by the plate field (never
    # credited as a relief), pressure moment and bow, all at midspan.
    pressure_moments = {(0.0, 0.0)} | {
        (sign * moments["pressure_midspan"], sign) for sign in PRESSURE_SIDE_SIGNS[panel.pressure_side]
    }
    shed, pressure_moment, bow_moment, pressure_signs = np.asarray(
        [
            (shed, pressure, bow, sign)
            for shed in sorted({0.0, effective_axial_stress - end_axial_stress})
            for pressure, sign in sorted(pressure_moments)
            for bow in sorted({moments["bow_midspan"], -moments["bow_midspan"]})
        ]
    ).T[:, :, None]
    flange_critical_stress = _flange_outstand_limit(panel)
    inertia = max(stiffener_section.inertia_x, EPS)
    plate_yield = max(panel.yield_stress_plate, EPS)
    stiffener_yield = max(panel.yield_stress_stiffener, EPS)
    transverse_change = transverse_ends[1] - transverse_ends[0]
    stiffener_share = _transverse_strain_shares(panel, stiffener_section)[0]
    strain_ends = moments["strain_ends"]
    end_mean = moments["end"] + 0.5 * (strain_ends[0] + strain_ends[1])
    end_difference = 0.5 * (strain_ends[0] - strain_ends[1])

    names = ["flange edge", "flange edge", "root"] + ["flange outstand"] * (flange_critical_stress is not None)
    limits = [stiffener_yield] * 3 + [flange_critical_stress] * (flange_critical_stress is not None)
    names += ["plate, outer surface", "plate, stiffener side"]
    limits += [plate_yield] * 2

    def ratios(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return moments (combination, station) and usage (check, combination, station) at x / L."""

        end_share, pressure_share = _beam_column_shapes(moments["parameter"], x)
        half_wave = np.sin(math.pi * x)
        transverse = transverse_ends[0] + transverse_change * x
        moment = end_mean * end_share + pressure_moment * pressure_share + bow_moment * half_wave
        if end_difference != 0.0:
            moment = moment + end_difference * _beam_column_end_difference_shape(moments["parameter"], x)
        axial = end_axial_stress + shed * half_wave + stiffener_share * transverse
        # The torsional stress has opposite signs at the two flange edges.
        # The twist of a pressure direction goes with the moment of that direction only.
        envelope = _tripping_stress_envelope(torsional, x)
        warping = _with_varying_stress(torsional, x, envelope, 0.0)
        for sign in PRESSURE_SIDE_SIGNS[panel.pressure_side]:
            warping = np.where(
                pressure_signs == sign, _with_varying_stress(torsional, x, envelope, sign), warping
            )
        edge = axial - moment / max(stiffener_section.top_section_modulus, EPS)
        outer = axial + moment / max(stiffener_section.attached_plate_section_modulus, EPS)
        root = axial + moment * (moments["eccentricity"] - 0.5 * panel.plate_thickness) / inertia
        checks = [
            np.abs(edge + warping) / stiffener_yield,
            np.abs(edge - warping) / stiffener_yield,
            np.abs(root) / stiffener_yield,
        ]
        if flange_critical_stress is not None:
            checks.append((edge + warping) / flange_critical_stress)
        # The von Mises stress is convex in the axial stress, so the two plate
        # surfaces bound the plate mid-plane.
        checks.extend(
            np.sqrt(np.maximum(stress**2 - stress * transverse + transverse**2 + 3.0 * shear**2, 0.0))
            / plate_yield
            # sigma_x of the plate at the axial strain of the section
            for stress in (
                outer + panel.poisson_ratio * transverse,
                root + panel.poisson_ratio * transverse,
            )
        )
        return moment, np.broadcast_to(np.asarray(checks), (len(checks), *moment.shape))

    stations = _SNIPED_STATION_FRACTIONS
    moment, usage = ratios(stations[None, :])
    peak = np.clip(np.argmax(usage, axis=2), 1, len(stations) - 2)
    x0, x1, x2 = stations[peak - 1], stations[peak], stations[peak + 1]
    f0, f1, f2 = (np.take_along_axis(usage, (peak + k)[:, :, None], 2)[:, :, 0] for k in (-1, 0, 1))
    slope_low, slope_high = (f1 - f0) / (x1 - x0), (f2 - f1) / (x2 - x1)
    curvature = (slope_high - slope_low) / (x2 - x0)
    with np.errstate(divide="ignore", invalid="ignore"):
        vertex = np.where(curvature < 0.0, 0.5 * (x0 + x1) - 0.5 * slope_low / curvature, x1)
    vertex = np.clip(np.nan_to_num(vertex, nan=0.5), x0, x2)
    # One column per check: each has its own vertices.
    fine_moment, fine_usage = ratios(vertex.T)
    if math.isnan(snipe_ratio) or np.isnan(usage).any() or np.isnan(fine_usage).any():
        return {
            **result,
            "stiffener_induced": math.nan,
            "plate_induced": math.nan,
            "stiffener_induced_stress": {**result["stiffener_induced_stress"], "ratio": math.nan},
            "plate_induced_stress": {**result["plate_induced_stress"], "ratio": math.nan},
        }
    for check in range(len(usage)):
        name, key = (
            ("plate_induced", "plate_moment")
            if check >= len(usage) - 2
            else ("stiffener_induced", "stiffener_moment")
        )
        for values, places, at in (
            (usage[check], stations, moment),
            (fine_usage[check, :, check, None], None, fine_moment[:, check, None]),
        ):
            row, column = np.unravel_index(int(np.argmax(values)), values.shape)
            # Not a number counts as the largest.
            if values[row, column] > result[name] or math.isnan(values[row, column]):
                position = vertex[check][row] if places is None else places[column]
                result.update(
                    {
                        name: float(values[row, column]),
                        key: float(np.broadcast_to(at, values.shape)[row, column]),
                        name + "_position": float(position),
                        name + "_stress": {
                            "check": names[check],
                            "stress": float(values[row, column] * limits[check]),
                            "ratio": float(values[row, column]),
                            "limit": limits[check],
                            "moment": float(np.broadcast_to(at, values.shape)[row, column]),
                            "position": float(position),
                        },
                    }
                )
    return result


def _sniped_plate_bar(panel: S3PanelInput, section: S3SectionProperties) -> tuple[float, float]:
    """Return a sniped stiffener as a bar on the plate: its area and the length of the force transfer.

    The hinged ends release every moment but that of the axial force, which
    stays in the plate mid-plane.  The stiffener is thus loaded at its root
    and strains there like a bar of the area ``A_s / (1 + A_s d^2 / I_s)`` (its
    own centroid; its own inertia and that of the plate about its mid-plane;
    about ``A_s / 4`` for a flat bar).  With the
    centroid ``e`` and the inertia ``I`` of the whole section it is
    ``A / (1 + A e^2 / I) - A_p``.

    Its force grows from zero at the snipe with ``1 - exp(-x / l)``.  The
    length ``l`` minimises the complementary energy of assumed shear stresses:
    linear across the plate from the stiffener to the middle of the bay
    (``s / (12 t)``), in the web in equilibrium with the linear stress of the
    bar over its height.
    """

    plate_area = panel.width * panel.plate_thickness
    eccentricity = section.centroid_from_plate_midplane
    inertia = max(section.inertia_x, EPS)
    whole = section.area / (1.0 + section.area * eccentricity**2 / inertia)
    area = whole - plate_area
    if area <= EPS * plate_area:
        return 0.0, 0.0

    def stress(z: float) -> float:
        # In the stiffener at the height z, per unit force in it.
        return whole / area * (1.0 / section.area + eccentricity * (eccentricity - z) / inertia)

    root, height = 0.5 * panel.plate_thickness, panel.stiffener_height
    flange_area = 0.0 if panel.stiffener_type == "Flatbar" else panel.flange_width * panel.flange_thickness
    flange_force = flange_area * stress(root + height + 0.5 * panel.flange_thickness)
    top_stress = stress(root + height)
    offset = math.sqrt(0.15)
    # Square of the force above a height, over the height: a polynomial of
    # degree four, exact with three Gauss points.
    web = 0.0
    for fraction, weight in ((0.5 - offset, 5.0 / 18.0), (0.5, 8.0 / 18.0), (0.5 + offset, 5.0 / 18.0)):
        web_force = 0.5 * panel.web_thickness * height * (1.0 - fraction) * (
            stress(root + fraction * height) + top_stress
        )
        web += weight * (flange_force + web_force) ** 2
    compliance = panel.width / (12.0 * panel.plate_thickness) + height / panel.web_thickness * web
    return area, math.sqrt(2.0 * (1.0 + panel.poisson_ratio) * compliance * plate_area * area / whole)


def _sniped_plate_stress(
    panel: S3PanelInput,
    section: S3SectionProperties,
    load_factor: float,
    column_force: float,
    bar_area: float,
    transfer: float,
) -> float:
    """Return the mean axial stress of the plate of a sniped panel where it is highest.

    The moment ``N e`` of the axial force acts over the whole span, so the
    plate carries ``N (1 / A + e^2 / I) = N / (A_p + A_b)`` with the bar area
    ``A_b`` of :func:`_sniped_plate_bar`, amplified by the axial force.  Added
    are the pressure on the side that compresses the plate, the bow, and
    ``nu sigma_y A_b / (A_p + A_b)`` from the bar, which holds back the plate
    that transverse compression (of the more compressed end) makes longer;
    none of them is credited as a relief.  Stations: the crest of the first
    buckle, half a spacing from the frame, where the bar has only the share
    ``transfer`` of its force, and midspan.
    """

    plate_area = panel.width * panel.plate_thickness
    moments = _sniped_stiffener_moments(panel, section, section, load_factor, column_force)
    if math.isinf(moments["bow_midspan"]):
        return math.inf
    lever = section.centroid_from_plate_midplane / max(section.inertia_x, EPS)
    mean = load_factor * panel.axial_stress
    stations = np.asarray([min(0.5 * panel.width / panel.length, 0.5), 0.5])
    ends, pressure = _beam_column_shapes(moments["parameter"], stations)
    compressing = 1.0 in PRESSURE_SIDE_SIGNS[panel.pressure_side]
    bending = (
        moments["end"] * ends
        + (moments["pressure_midspan"] * pressure if compressing else 0.0)
        + abs(moments["bow_midspan"]) * np.sin(math.pi * stations)
    )
    bar = transfer * bar_area
    not_transferred = mean * section.area * (1.0 / (plate_area + bar) - 1.0 / (plate_area + bar_area))
    transverse = max(panel.transverse_stress_1, panel.transverse_stress_2, 0.0)
    held_back = panel.poisson_ratio * load_factor * transverse * bar_area / (plate_area + bar_area)
    return float(np.max(mean + lever * bending + np.asarray([not_transferred, 0.0]))) + held_back


def _with_edge_bar(
    field: MembraneField, modes: Sequence[RitzMode], length: float, plate_area: float, bar_area: float
) -> MembraneField:
    """Add a bar on the long edges of the plate to the membrane field.

    A deflected plate gets shorter than its straight edges by the mean ``g`` of
    ``w,x^2 / 2`` (sine products are orthogonal here).  At a given total force
    the bar then takes ``E g A_p A_b / (A_p + A_b)`` from the plate, with the
    energy ``E L g^2 / 2 A_p A_b / (A_p + A_b)``.  That is one more harmonic, of
    order (0, 0), with a uniform longitudinal stress.
    """

    bars = field.views.setdefault("edge bars", OrderedDict())
    key = (length, plate_area, bar_area)
    known = _remembered(bars, key, _MEMBRANE_FIELD_CACHE_SIZE, lambda: _build_edge_bar(field, modes, *key))
    return replace(known, recent=[])


def _build_edge_bar(
    field: MembraneField, modes: Sequence[RitzMode], length: float, plate_area: float, bar_area: float
) -> MembraneField:
    """See :func:`_with_edge_bar`."""

    harmonics, count, _ = field.coupling_shape
    shortening = np.asarray([0.125 * mode.kx**2 for mode in modes])
    rows = np.arange(count)
    coupling = sparse.csr_matrix((shortening, (rows, rows)), (count, count))
    column = sparse.csr_matrix((shortening, (rows * (count + 1), np.zeros(count, dtype=int))), (count * count, 1))
    share = bar_area / (plate_area + bar_area)
    energy = np.zeros((harmonics + 1, harmonics + 1))
    energy[:-1, :-1] = field.energy_matrix
    energy[-1, -1] = field.elastic_modulus * length * plate_area * share
    stress = -field.elastic_modulus * share
    return replace(
        field,
        imperfection_offset=np.zeros(harmonics + 1),
        energy_matrix=energy,
        energy_sparse=sparse.csr_matrix(energy),
        p_counts=np.append(field.p_counts, 0),
        q_counts=np.append(field.q_counts, 0),
        is_cos_cos=np.append(field.is_cos_cos, True),
        sigma_x_factors=np.append(field.sigma_x_factors, stress),
        sigma_y_factors=np.append(field.sigma_y_factors, 0.0),
        tau_factors=np.append(field.tau_factors, 0.0),
        edge_mean_axial_factors=np.hstack([field.edge_mean_axial_factors, np.full((2, 1), stress)]),
        coupling_shape=(harmonics + 1, count, count),
        coupling_rows=sparse.vstack([field.coupling_rows, coupling]).tocsr(),
        coupling_flat_transposed=sparse.hstack([field.coupling_flat_transposed, column]).tocsr(),
        harmonic_classes=np.append(field.harmonic_classes, 0),
        views={},
        recent=[],
    )


class _SnipedPlate:
    """The plate between two sniped stiffeners under the axial stress that it carries itself.

    ``capacity(load)`` follows the load path of the plate field alone (the
    local modes of the panel, simply supported) for the stresses
    ``(sigma_p(load), load sigma_y, load tau)`` in proportion and returns the
    load factor at which the redistributed membrane stress yields or stability
    is lost; with the convention "mechanical" also the yield of a section with
    the bending of the plate (:func:`_plate_section_ratio`).  The stresses do not grow in proportion, but up to
    that limit the plate is elastic, so only the end state counts: the panel
    fails at ``capacity(load) = load``.

    Left out: yield at the root of the stiffener under the load that the plate
    sheds, the shear between the end of the stiffener and the plate, and the
    spread of the axial stress over the span of a short bay.  They are local;
    in nonlinear shell models of panels where each is large the usage factor
    without them is not more than 5 % below the one at the maximum load (in
    one of nine 7 %, of which 5 % is in the plate without stiffeners), and
    with them it would be up to 1.3 times that.
    """

    def __init__(
        self,
        panel: S3PanelInput,
        section: S3SectionProperties,
        modes: Sequence[RitzMode],
        column_force: float,
        config: S3SolverConfig,
    ) -> None:
        self.panel, self.section, self.column_force, self.config = panel, section, column_force, config
        self.limit = _s3_major_yield_utilization_limit(config)
        # Whether the yield of a section counts, which the load path of the panel does not check.
        self.sections = config.sniped_stress_convention != "puls"
        self.yield_ratio = _plate_section_ratio if self.sections else _plate_yield_ratio
        self.plate_area = panel.width * panel.plate_thickness
        self.bar_area, length = _sniped_plate_bar(panel, section)
        self.transfer = 1.0
        if length != 0.0:  # also not a number
            # 1 - cosh(middle) / cosh(half): the two ends of a short panel share the span.
            half = 0.5 * panel.length / length
            middle = half - 0.5 * min(panel.width, panel.length) / length
            self.transfer = 1.0 - math.exp(middle - half) * (1.0 + math.exp(-2.0 * middle)) / (
                1.0 + math.exp(-2.0 * half)
            )
        self.modes = [mode for mode in modes if mode.family == "local"]
        self.runtime: RitzRuntime | None = None
        # End of the governing load path and yield ratio without in-plane loads, of the last capacity.
        self.failure: tuple[str, float] = ("", 0.0)

    def stress(self, load: float) -> float:
        return _sniped_plate_stress(
            self.panel, self.section, load, self.column_force, self.bar_area, self.transfer
        )

    def loaded(self, load: float) -> tuple[S3PanelInput, list[RitzMode], np.ndarray, float]:
        """Return panel, modes, geometric stiffness and elastic factor of the stresses at ``load``, per unit load."""

        stress = self.stress(load) / load
        panel = replace(self.panel, axial_stress=stress)
        # Axial tension is no relief, as in the modes themselves.
        added = 0.25 * panel.length * self.plate_area * (max(stress, 0.0) - max(self.panel.axial_stress, 0.0))
        modes = [
            replace(mode, geometric_stiffness=mode.geometric_stiffness + added * mode.kx**2) for mode in self.modes
        ]
        geometric, _ = _ritz_geometric_matrix(panel, modes)
        size = 1.0 / np.sqrt(np.asarray([mode.linear_stiffness for mode in modes]))
        largest = float(np.linalg.eigvalsh(geometric * size[:, None] * size[None, :])[-1])
        return panel, modes, geometric, math.inf if largest <= 0.0 else 1.0 / largest

    def shapes(self, panel: S3PanelInput, modes: Sequence[RitzMode]) -> list[np.ndarray]:
        return _plate_imperfection_shapes(
            panel, modes, "local", self.config.plate_imperfection_breadth_fraction * panel.width
        )

    def capacity(self, load: float, stop: float = math.inf) -> float | None:
        """Return the capacity for the stresses at ``load``, infinite above ``stop``; None when no failure is found.

        Without a finite ``stop`` it is never infinite: the membrane stress
        yields before the mean stress does.
        """

        config = self.config
        panel, modes, geometric, elastic = self.loaded(load)
        if math.isnan(elastic):
            return None
        if self.runtime is None:
            self.runtime = _build_ritz_runtime(panel, modes, config)
            if self.runtime.membrane is not None and self.bar_area > 0.0:
                bar_area = self.transfer * self.bar_area
                membrane = _with_edge_bar(self.runtime.membrane, modes, panel.length, self.plate_area, bar_area)
                self.runtime = replace(self.runtime, membrane=membrane)
        runtime = replace(self.runtime, modes=modes, geometric=geometric)
        reference = _path_reference(panel, elastic if math.isfinite(elastic) else None, config)
        lowest = math.inf
        for imperfection in self.shapes(panel, modes):
            current = _runtime_with_plate_imperfection(runtime, imperfection)
            start, converged, _ = _solve_stable_equilibrium(
                panel, current.modes, 0.0, [0.0] * len(modes), config, current
            )
            if not converged:
                return None

            def ratio(state: Sequence[float], at: float) -> float:
                return self.yield_ratio(panel, current.modes, state, at, config, current)

            first = ratio(start, 0.0)
            if not first >= 0.0:
                return None
            if not first < self.limit:
                return 0.0
            end = min(lowest, stop)
            followed = _follow_load_path(
                _LoadPath(current, config),
                start,
                first,
                ratio,
                self.limit,
                reference,
                end if math.isfinite(end) else None,
            )
            if followed.kind in ("yield", "stability"):
                if not 0.0 <= followed.load < math.inf:
                    return None
                if followed.load < lowest:
                    lowest, self.failure = followed.load, (followed.kind, first)
            elif followed.kind != "passed" or end > reference["load_range"]:
                # No failure found, and no load up to which that holds.
                return None
        return lowest

    def surely_holds(self, load: float, runtime: RitzRuntime) -> bool:
        """Return whether a bound without the nonlinear equilibrium shows that the plate carries ``load``.

        Below the elastic load the membrane stresses stiffen the plate, so its
        deflections are at most those of linear theory.  The membrane stress
        of these, without the relief by the bar, is the bound.  ``runtime`` is
        the one of the panel, whose membrane field is used again.
        """

        panel, modes, geometric, elastic = self.loaded(load)
        if not 1.0 < 0.9 * elastic / load:
            return False
        others = [replace(mode, imperfection=0.0) for mode in runtime.modes if mode.family != "local"]
        runtime = replace(runtime, modes=list(modes) + others)
        count = len(modes)
        stiffness = np.diag([mode.linear_stiffness for mode in modes]) - load * geometric
        pressure = np.asarray([mode.pressure_force for mode in modes])
        initial = np.asarray([mode.imperfection for mode in modes])
        for imperfection in self.shapes(panel, modes):
            full = np.zeros(len(runtime.modes))
            full[:count] = imperfection
            current = _runtime_with_plate_imperfection(runtime, full)
            state = np.zeros(len(full))
            state[:count] = np.linalg.solve(stiffness, pressure + load * (geometric @ (initial + imperfection)))
            if not 0.0 <= self.yield_ratio(panel, current.modes, state, load, self.config, current) < self.limit:
                return False
        return True


# The load at which the plate of a sniped panel fails is interpolated once the
# capacity for the stresses at a load is this close to that load (relative; the
# error is then about a tenth of it or less), with at most this many load paths.
SNIPED_PLATE_TOLERANCE = 1.0e-3
SNIPED_PLATE_MAX_PATHS = 40
# Below this share of the capacity without the check the panel is refused.
SNIPED_PLATE_LOWEST_LOAD = 1.0e-4


def _sniped_plate_capacity(plate: _SnipedPlate, capacity: float, runtime: RitzRuntime) -> float | None:
    """Return the load factor at which the plate fails if that is below ``capacity``, else ``capacity``.

    None when no value is found, also when a value on the way is not a number.
    """

    try:
        found = _sniped_plate_failure(plate, capacity, runtime)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        return None
    return found if found is not None and 0.0 < found < math.inf else None


def _sniped_plate_failure(plate: _SnipedPlate, capacity: float, runtime: RitzRuntime) -> float | None:
    """Return the value of :func:`_sniped_plate_capacity`.

    None when no value is found.  ``plate.capacity(load)`` is above ``load``
    below the failure load and below it above.  Between two loads it varies
    with a power of the axial stress per unit load, from 0 (the other stresses
    decide) to -1 (the axial stress alone).

    The load path of the panel has the same check of the membrane stress under
    the mean axial stress.  So nothing is left to find where the plate carries
    no more than that, unless the yield of its sections counts.
    """

    stress = plate.stress(capacity)
    if not math.isfinite(stress):
        return None
    mean = capacity * max(plate.panel.axial_stress, 0.0)
    if (not plate.sections and stress <= mean * (1.0 + 1.0e-12)) or plate.surely_holds(capacity, runtime):
        return capacity

    def axial(load: float) -> float:
        value = plate.stress(load) / load
        if not math.isfinite(value):
            raise _NotANumber
        # No axial compression: hardly any.
        return math.log(value) if value > 0.0 else math.log(EPS)

    def predicted(load: float, value: float, power: float, highest: float) -> float | None:
        """Return the failure load for that power law through one known point."""

        def excess(at: float) -> float:
            return math.log(value / at) + power * (axial(at) - axial(load))

        high, low = highest, 1.0e-6 * highest
        if excess(high) >= 0.0:
            return high
        if not excess(low) > 0.0:
            return None
        for _ in range(44):
            middle = math.sqrt(low * high)
            if excess(middle) > 0.0:
                low = middle
            else:
                high = middle
        return low

    load, power = capacity, -1.0
    lowest, highest = 0.0, capacity
    known: tuple[float, float] | None = None
    for count in range(SNIPED_PLATE_MAX_PATHS):
        value = plate.capacity(load, capacity if count == 0 else math.inf)
        if value is None or not value > 0.0:
            return None
        if count == 0 and value >= capacity * (1.0 - 1.0e-9):
            return capacity
        if math.isinf(value):
            return None
        gap = math.log(value / load)
        point = (axial(load), math.log(value))
        if known is not None and abs(point[0] - known[0]) > 1.0e-9:
            power = min(max((point[1] - known[1]) / (point[0] - known[0]), -1.0), 0.0)
        known = point
        if gap > 0.0:
            lowest = max(lowest, load)
        else:
            highest = min(highest, load)
        following = predicted(load, value, power, capacity)
        if following is None:
            # No failure load with this power, which is a guess at first: with
            # pressure and hardly any axial force it is not -1.
            following = value
        if abs(gap) <= SNIPED_PLATE_TOLERANCE:
            return following
        if not lowest < following < highest or count > 8:
            following = math.sqrt(lowest * highest) if lowest > 0.0 else 0.5 * highest
        if following < SNIPED_PLATE_LOWEST_LOAD * capacity:
            return None  # the pressure alone is too much for the plate
        load = following
    return None


# Longest span of a stiffener as a multiple of its web height: tripping needs
# 1.5 half-waves per web height.  The second one holds with pressure or uneven
# transverse stress, where twice as many are in one matrix.  Such bars do not
# stiffen the plate; those of the PULS sample stay below 100.
MAX_SPAN_TO_WEB_HEIGHT = 2500.0
MAX_SPAN_TO_WEB_HEIGHT_VARYING_STRESS = 150.0

# Stations of the search along a sniped stiffener, x / L.
SNIPED_STATIONS = 41
_SNIPED_STATION_FRACTIONS = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, SNIPED_STATIONS)))


def _beam_column_shapes(parameter: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the moments along a hinged beam-column due to end moments and uniform load.

    ``parameter`` is ``u = (pi / 2) sqrt(|N| / N_E)``, negative in tension.
    With ``z = 1 - 2 x`` from -1 to 1 over the span the end moment is
    multiplied by ``cos(u z) / cos(u)`` (``cosh`` in tension); the moment of
    the uniform load is returned relative to its value at midspan,
    ``(cos(u z) - cos(u)) / (1 - cos(u))``.
    """

    z = 1.0 - 2.0 * x
    if abs(parameter) <= 1.0e-4:
        return np.ones_like(x), 1.0 - z * z
    if parameter > 0.0:
        shape, end = np.cos(parameter * z), math.cos(parameter)
        # 1 - cos and the difference of cosines as products: no cancellation
        difference = np.sin(0.5 * parameter * (1.0 - z)) * np.sin(0.5 * parameter * (1.0 + z))
        return shape / end, difference / math.sin(0.5 * parameter) ** 2
    u = -parameter
    # cosh(u z) / cosh(u) without overflow for long spans
    decay = 1.0 + math.exp(-2.0 * u)
    shape = (np.exp(-u * (1.0 - z)) + np.exp(-u * (1.0 + z))) / decay
    half = 1.0 - math.exp(-u)
    return shape, (1.0 - np.exp(-u * (1.0 - z))) * (1.0 - np.exp(-u * (1.0 + z))) / half**2


def _beam_column_end_difference_shape(parameter: float, x: np.ndarray) -> np.ndarray:
    """Return the moments along a hinged beam-column due to opposite end moments, 1 at x = 0 and -1 at x = L.

    ``sin(u z) / sin(u)`` (``sinh`` in tension), see :func:`_beam_column_shapes`.
    """

    z = 1.0 - 2.0 * x
    if abs(parameter) <= 1.0e-4:
        return z
    if parameter > 0.0:
        return np.sin(parameter * z) / math.sin(parameter)
    u = -parameter
    return (np.exp(-u * (1.0 - z)) - np.exp(-u * (1.0 + z))) / (1.0 - math.exp(-2.0 * u))


def _clamped_beam_column_shape(parameter: float, x: np.ndarray) -> np.ndarray:
    """Return the moments along a beam-column with clamped ends due to uniform load.

    They are relative to ``q L^2 / 12`` and have the sign of the midspan moment.
    ``parameter`` is ``u = (pi / 2) sqrt(|N| / N_E)`` as in
    :func:`_beam_column_shapes`, and ``z = 1 - 2 x``:
    ``3 (u cos(u z) / sin(u) - 1) / u^2``, in tension
    ``3 (1 - u cosh(u z) / sinh(u)) / u^2``.  Without axial force this is
    ``(1 - 3 z^2) / 2``: -1 at the supports and 1 / 2 at midspan.  Equal spans
    under equal pressure do not rotate at the supports.
    """

    z = 1.0 - 2.0 * x
    if abs(parameter) <= 1.0e-2:
        # First term of the series: the closed form loses digits.
        square = z * z
        correction = 3.0 * (7.0 / 360.0 - square / 12.0 + square * square / 24.0)
        return 0.5 * (1.0 - 3.0 * square) + math.copysign(parameter**2, parameter) * correction
    if parameter > 0.0:
        return 3.0 * (parameter * np.cos(parameter * z) / math.sin(parameter) - 1.0) / parameter**2
    u = -parameter
    shape = (np.exp(-u * (1.0 - z)) + np.exp(-u * (1.0 + z))) / (1.0 - math.exp(-2.0 * u))
    return 3.0 * (1.0 - u * shape) / u**2


# Sections of a continuous stiffener, x / L.  With a uniform transverse stress
# the largest stress is at a support or at midspan: from the support to the
# inflection point the pressure moment falls and the bow moment rises, with one
# change of sign of the slope, and from there to midspan both rise.  A
# transverse stress that varies along the stiffener can move it.
_CONTINUOUS_SECTIONS = np.asarray([0.0, 0.5])
_CONTINUOUS_STATIONS = np.linspace(0.0, 1.0, 41)


def _continuous_stiffener_yield_ratios(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    load_factor: float,
    force_stress: float,
    torsional: Mapping[str, Any],
    bow_moment: float,
    column_force: float,
    pressure_side: str = "both",
    elastic_up_to: float = math.inf,
) -> dict[str, Any]:
    """Return the first-yield ratios of a continuous stiffener with its plating.

    Every section is checked with the moments that act there together:

    * the lateral pressure on equal spans, clamped at the frames and amplified
      by the axial force (:func:`_clamped_beam_column_shape`);
    * the bow, amplified up to global buckling, which alternates from span to
      span: ``bow_moment`` sin(pi x / L), nothing at the frames;
    * the warping stress of tripping on its half-waves, nothing at the frames
      (:func:`_tripping_stress_envelope`).

    The pressure may act on either side or be absent in the span considered,
    and the bow has both directions.  Each direction of the pressure goes with
    its own moment and the twist that this moment causes.  With
    ``pressure_side`` "plate" or "stiffener" the pressure acts on that side or
    is absent.  Checked are the free edge and the root of
    the stiffener and the outer surface of the plate; axial stresses of
    :func:`_transverse_strain_shares`.

    Where the largest ratio reaches ``elastic_up_to`` a flange that yields may
    pass moment on to the rest of the span, :func:`_move_moments`.
    """

    uniform = panel.transverse_stress_1 == panel.transverse_stress_2
    pressure_moment = _pressure_stiffener_bending_moment(panel)
    # The stress of tripping can be largest where the pressure moment is not at a peak.
    x = _CONTINUOUS_SECTIONS if uniform and pressure_moment <= 0.0 else _CONTINUOUS_STATIONS
    transverse = load_factor * (
        panel.transverse_stress_1 + (panel.transverse_stress_2 - panel.transverse_stress_1) * x
    )
    stiffener_share, plate_share = _transverse_strain_shares(panel, stiffener_section)
    axial = force_stress + stiffener_share * transverse
    plate_axial = force_stress + plate_share * transverse
    # An infinite bow (load beyond the global elastic factor) is infinite at every section.
    bow = bow_moment * np.sin(math.pi * x) if math.isfinite(bow_moment) else np.full(len(x), math.inf)
    # Moments that compress the flange are positive.
    envelope = _tripping_stress_envelope(torsional, x)
    warping = _with_varying_stress(torsional, x, envelope, 0.0)
    moments, warpings, sides = [bow, -bow], [warping, warping], [0.0, 0.0]
    if pressure_moment > 0.0:
        ratio = load_factor * panel.axial_stress * gross_section.area / max(column_force, EPS)
        parameter = math.copysign(0.5 * math.pi * math.sqrt(abs(ratio)), ratio)
        # Beyond the column load there is no equilibrium: the bow is infinite there.
        shape = _clamped_beam_column_shape(min(parameter, 0.5 * math.pi), x)
        for side in PRESSURE_SIDE_SIGNS[pressure_side]:
            # Pressure on the plate side compresses the flange at the frames.
            signed = -side * pressure_moment * shape
            warping = _with_varying_stress(torsional, x, envelope, side)
            moments += [signed + bow, signed - bow]
            warpings += [warping, warping]
            sides += [side, side]
    # One row per case.
    moment, warping = np.array(moments), np.array(warpings)
    top_modulus = max(stiffener_section.top_section_modulus, EPS)
    plate_modulus = max(stiffener_section.attached_plate_section_modulus, EPS)
    # Positive where the root is on the plate side of the centroid.
    root_distance = stiffener_section.centroid_from_plate_midplane - 0.5 * panel.plate_thickness
    inertia = max(stiffener_section.inertia_x, EPS)
    stiffener_yield = max(panel.yield_stress_stiffener, EPS)
    # A flange in compression reaches its outstand buckling stress before yield
    # when c / t_f is large.  The stiffener has then lost its flange, so no
    # reserve is credited.
    flange_critical_stress = _flange_outstand_limit(panel)
    compression_limit = (
        stiffener_yield
        if flange_critical_stress is None
        # First in ``min``, so that a value that is not a number stays.
        else min(flange_critical_stress, stiffener_yield)
    )

    def branch(checks: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]) -> dict[str, float]:
        largest: dict[str, float] | None = None
        for stress, bending, moment, sign, limit in checks:
            total = sign * stress + bending
            index = np.unravel_index(int(np.argmax(total)), total.shape)
            usage = float(total[index]) / limit
            # Not a number counts as the largest.
            if largest is None or usage > largest["ratio"] or math.isnan(usage):
                largest = {
                    "stress": sign * float(total[index]),
                    "signed_bending_stress": sign * float(bending[index]),
                    "ratio": usage,
                    "position": float(x[index[1]]),
                    "moment": float(moment[index]),
                }
                if math.isnan(usage):
                    break
        return largest

    plate_yield = max(panel.yield_stress_plate, EPS)

    def ratios() -> dict[str, dict[str, float]]:
        stiffener_checks, plate_checks = [], []
        for sign, edge_limit in ((1.0, compression_limit), (-1.0, stiffener_yield)):
            along = sign * moment
            stiffener_checks.append((axial, along / top_modulus + warping, moment, sign, edge_limit))
            stiffener_checks.append((axial, -along * root_distance / inertia, moment, sign, stiffener_yield))
            plate_checks.append((plate_axial, -along / plate_modulus, moment, sign, plate_yield))
        return {"stiffener_induced": branch(stiffener_checks), "plate_induced": branch(plate_checks)}

    result = {**ratios(), "plastic_moments": {}}
    largest = _largest_ratio(result["stiffener_induced"]["ratio"], result["plate_induced"]["ratio"])
    if (
        pressure_moment <= 0.0
        or not elastic_up_to <= largest < math.inf
        or torsional["tripped"]
        or torsional["plastic_varying_stress"] is None
        or parameter >= 0.5 * math.pi * (1.0 - 1.0e-9)
    ):
        return result
    plate_ratio = _plate_ratio_under_pressure(panel, load_factor)
    if not plate_ratio >= 0.0:
        return {**result, "plate_induced": {**result["plate_induced"], "ratio": math.nan}}
    # The same checks as straight lines: ratio of the axial stress, per moment, per warping stress.
    lines = [
        (sign * stress / limit, sign * per_moment / limit, twisted / limit)
        for sign, edge_limit in ((1.0, compression_limit), (-1.0, stiffener_yield))
        for stress, per_moment, limit, twisted in (
            (axial, 1.0 / top_modulus, edge_limit, 1.0),
            (axial, -root_distance / inertia, stiffener_yield, 0.0),
            (plate_axial, -1.0 / plate_modulus, plate_yield, 0.0),
        )
    ]
    moment, warping, plastic = _move_moments(
        lines, np.array(sides), moment, warping, parameter, envelope, torsional["plastic_varying_stress"], elastic_up_to,
        plate_ratio,
    )
    if not plastic:
        return result
    twists = {sign: tuple(map(float, warping[sides.index(sign)])) for sign in (1.0, -1.0) if _SIDE_NAMES[sign] in plastic}
    return {**ratios(), "plastic_moments": plastic, "plastic_varying_stress": twists}


_SIDE_NAMES = {1.0: "plate", -1.0: "stiffener"}
# From this part of the yield limit on, moments may move from a flange that yields.  Below, the elastic
# moments show that the panel holds; the capacity does not depend on the value.
ELASTIC_MOMENTS_UP_TO = 0.9
# The twist follows from the moments: its slope is taken from the last trial.  Every trial is a state in equilibrium.
MOMENT_TRIALS = 2


def _move_moments(
    lines: Sequence[tuple[np.ndarray, float, float]],
    sides: np.ndarray,
    moment: np.ndarray,
    warping: np.ndarray,
    parameter: float,
    envelope: np.ndarray,
    varying_stress: Any,
    enough: float,
    plate_ratio: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, _PlasticMoment]]:
    """Return moments, warping stresses and plastic moments after a flange that yields has passed moment on.

    The pressure ``q`` per length and the axial force fix the moments of a
    span but for the end moment.  Elastic spans have ``q L^2 / 12`` at the
    frames and ``q L^2 / 24`` at midspan, together ``q L^2 / 8``.  When the
    flange yields in tension, at the frame (pressure on the stiffener side) or
    at midspan (pressure on the plate side), or in compression at the frame
    (pressure on the plate side), that section goes on turning at
    the moment it has, and more load is carried by the others.  The moments
    then differ from the elastic ones by those of :class:`_PlasticMoment`,
    which need no load: the state is in equilibrium, also of second order, and
    no stress is above yield, so the span carries the load (lower bound theorem).

    The yielding section is credited with its moment at first yield of the
    flange, not with the plastic moment.  Every other section is checked as
    before with the moment it then has: compression of the flange with its
    outstand buckling, tripping with the new moments along the span, the bow,
    the root of the web and the plate.  Moment is moved only until one of these
    has the same ratio.  Steel that yields in tension does not buckle.  A
    flange in compression at the frame keeps its limit stress, yield or the
    outstand buckling stress if that is lower (a buckled outstand carries on
    at that stress), and its tripping is checked with the moments after the
    move.  At midspan it passes nothing on: the bow grows there.  So there is
    no condition on the section.  The shear force at the frame is ``q L / 2``
    with any end moment.

    ``lines`` are the checks: ratio of the axial stress, change with the moment
    and with the warping stress.  The second half of them is for tension.
    ``varying_stress`` as in :func:`_stiffener_torsional_deformation_stress`.
    Below the ratio ``enough``, which passes, no more moment is moved, and not
    below ``plate_ratio``, :func:`_plate_ratio_under_pressure`.
    """

    base = np.stack([np.broadcast_to(line[0], moment.shape[1:]) for line in lines])[:, None, :]
    per_moment, per_twist = (np.array([line[index] for line in lines])[:, None, None] for index in (1, 2))
    moved: dict[str, _PlasticMoment] = {}
    done = sides == 0.0
    for _ in range(2):
        ratios = base + per_moment * moment + per_twist * warping
        check, row, station = np.unravel_index(int(np.argmax(ratios)), ratios.shape)
        side, at_frames = float(sides[row]), int(station) in (0, len(envelope) - 1)
        name = _SIDE_NAMES.get(side)
        tension = check in (len(lines) // 2, len(lines) // 2 + 1) and moment[row, station] < 0.0 and at_frames == (side < 0.0)
        compression = check == 0 and moment[row, station] > 0.0 and at_frames and side > 0.0
        if side == 0.0 or name in moved or not (tension or compression):
            break
        rows = sides == side
        # Away from the yielding flange: the moment that is added relieves it.
        direction = 1.0 if tension else -1.0
        shape = direction * _PlasticMoment(1.0, at_frames).shape(parameter, _CONTINUOUS_STATIONS)[0]
        held, elastic_twist = moment[rows], warping[row]
        start = ratios[:, rows]
        # Without pressure nothing can move, and the other side of the pressure has its own moments.
        floor = max(enough, plate_ratio, float(np.max(ratios[:, ~rows & done])))
        best, twist_rate, twist = float(ratios[check, row, station]), np.zeros(len(shape)), None
        for _ in range(MOMENT_TRIALS):
            end = _least_largest(start, per_moment * shape + per_twist * twist_rate, floor)
            if not end > 0.0:
                break
            plastic = _PlasticMoment(float(direction * end), at_frames)
            varying = varying_stress(side, plastic)
            if varying is None:
                break
            trial = np.maximum(envelope, varying)
            found = float(np.max(base + per_moment * (held + end * shape) + per_twist * trial))
            # Not a number is kept: it refuses the panel.
            if not found >= best:
                best, twist, moved[name] = found, trial, plastic
            if found <= max(floor, 0.5 * enough * (1.0 + 1.0 / ELASTIC_MOMENTS_UP_TO)):
                break
            twist_rate = (trial - elastic_twist) / end
        if twist is None:
            break
        moment, warping = moment.copy(), warping.copy()
        moment[rows] += abs(moved[name].end) * shape
        warping[rows] = twist
        done = done | rows
    return moment, warping, moved


def _plate_ratio_under_pressure(panel: S3PanelInput, load_factor: float) -> float:
    """Return the load factor over the largest one at which every section of the plate carries the pressure.

    Moments that move along the stiffener count on the plate as its flange, up
    to yield, where they are largest.  There the plate has its own transverse
    stress, and it does not hang between the stiffeners.
    """

    largest = _plate_factor_under_pressure(panel, shared=False)
    if largest == 0.0:
        return math.inf
    return load_factor / largest if 0.0 < largest < math.inf else math.nan


@lru_cache(maxsize=32)
def _plate_factor_under_pressure(panel: S3PanelInput, shared: bool = True) -> float:
    """Return the largest load factor at which the plate carries the in-plane stresses and the pressure together.

    The stiffeners get the pressure through the plate, whatever their own
    moments are.  The plate is a row of strips across the spacing ``s``,
    clamped at the stiffeners, with hinges at the edges and in the middle.
    Near a frame a strip has only the load up to the lines at 45 degrees, the
    rest goes to the frame: at the distance ``x`` it needs
    ``p x^2 / 2 = 2 M``, from ``x = s / 2`` on ``p s^2 / 8``.  (A plate shorter
    than ``s`` has such strips only.)

    Section of a strip, von Mises, plane stress: the longitudinal stress
    ``sx`` and the shear stress are uniform over the thickness, and the
    transverse stress is ``sx / 2 + R`` in one part of it and ``sx / 2 - R`` in
    the other, ``R^2 = fy^2 - 3 tau^2 - 3 sx^2 / 4``.  With the mean ``n`` it
    has the moment

        M = t^2 / 4 (R^2 - (n - sx / 2)^2) / R = t^2 / 4 (fy^2 - vm^2) / R,

    ``t^2 fy / 4`` without in-plane stress.  Every point is at yield.

    The edges stay straight, so the strips share the transverse force as they
    can.  One that cannot carry its load in bending hangs between the
    stiffeners with a small tension and takes no transverse compression.  The
    mean of the largest ``n`` over the strips has to reach the applied stress,
    in each half of the span with that half's stress.  The size of the
    deflection is no part of this: the pressure alone is not judged here, see
    ``plate_bending`` of :func:`s3_pressure_capacity_limits`.

    Not ``shared``: every strip has the applied stress at its place and carries
    its load in bending; 0 where it cannot at any load factor.  The moment
    ``M`` above is a concave function of the transverse stress, which varies
    linearly along the span, and the load falls with ``x^2`` towards a frame.
    So the strips that decide are the ones at ``s / 2`` from the frames, with
    the whole load, and the ones at the frames, without any.
    """

    strength = max(panel.yield_stress_plate, EPS)
    short = min(panel.length, panel.width)
    demand = abs(panel.pressure) / (4.0 * strength * (panel.plate_thickness / max(short, EPS)) ** 2)
    ends = short / max(panel.length, EPS)
    plate_share = _transverse_strain_shares(panel, build_section_properties(panel))[1]
    first, second = panel.transverse_stress_1, panel.transverse_stress_2
    if shared:
        strips = {(0.75 * first + 0.25 * second, demand), (0.25 * first + 0.75 * second, demand)}
    else:
        place = 0.5 * ends
        strips = {(first + place * (second - first), demand), (second + place * (first - second), demand)}
        if first != second:
            strips |= {(first, 0.0), (second, 0.0)}
    lowest = math.inf
    for transverse, load in strips:
        axial = panel.axial_stress + plate_share * transverse
        stresses = axial / strength, transverse / strength, panel.shear_stress / strength
        mises = _stress_von_mises(*stresses)
        if math.isnan(mises) or math.isnan(demand):
            return math.nan
        if mises <= EPS:
            continue
        # From the von Mises limit down: tension can make the lower loads the harder ones.
        parts = 64
        step = next(
            (n for n in range(parts) if _strips_carry(1.0 / mises * (1.0 - n / parts), stresses, load, ends, shared)), parts
        )
        low, high = (1.0 / mises * (1.0 - n / parts) for n in (step, max(step - 1, 0)))
        while high - low > 1.0e-13 * high:
            middle = 0.5 * (low + high)
            if not low < middle < high:
                break
            if _strips_carry(middle, stresses, load, ends, shared):
                low = middle
            else:
                high = middle
        lowest = min(lowest, low)
    return lowest


def _strips_carry(
    load_factor: float, stresses: tuple[float, float, float], demand: float, ends: float, shared: bool
) -> bool:
    """Return whether the strips of :func:`_plate_factor_under_pressure` are in equilibrium, stresses over ``fy``.

    ``demand`` is the pressure over the one that a strip carries without
    in-plane stress, ``ends`` the part of the span with less load.
    """

    axial, transverse, shear = (load_factor * stress for stress in stresses)
    centre = 0.5 * axial
    square = 1.0 - 3.0 * shear**2 - 3.0 * centre**2
    if not square > 0.0:
        return False
    reach = math.sqrt(square)
    if abs(transverse - centre) > reach * (1.0 + 1.0e-12):
        return False
    if not shared:
        return (square - (transverse - centre) ** 2) / reach >= demand
    if centre <= -reach:
        # Every strip is in tension and can hang.
        return True
    # A strip at zero transverse stress or above it carries this in bending.
    limit = reach if centre >= 0.0 else (square - centre**2) / reach
    bent = 1.0 if demand <= limit else math.sqrt(limit / demand)
    # Integral of sqrt(1 - (rate xi)^2) from 0 to ``bent``.
    rate = math.sqrt(demand / reach)
    edge = math.sqrt(max(1.0 - (rate * bent) ** 2, 0.0))
    root = 0.5 * (bent * edge + (math.asin(min(rate * bent, 1.0)) / rate if rate > 1.0e-6 else bent))
    middle = centre + reach * edge if demand <= limit else 0.0
    if transverse > ends * (centre * bent + reach * root) + (1.0 - ends) * middle + 1.0e-12:
        return False
    if centre >= reach:
        # No strip can be in tension.
        return demand <= limit and transverse >= centre - reach * (ends * root + (1.0 - ends) * edge) - 1.0e-12
    return True


def _least_largest(values: np.ndarray, slopes: np.ndarray, floor: float) -> float:
    """Return the ``t >= 0`` at which the largest of ``values + slopes t`` is least, or first down to ``floor``."""

    values, slopes = values.ravel(), np.broadcast_to(slopes, values.shape).ravel()
    now, t = int(np.argmax(values)), 0.0
    while slopes[now] < 0.0:
        # The largest line falls until a less steep one crosses it.
        other = np.flatnonzero(slopes > slopes[now])
        crossings = (values[now] - values[other]) / (slopes[other] - slopes[now])
        first = int(np.argmin(crossings)) if len(other) else 0
        reached = (floor - values[now]) / slopes[now]
        if not len(other) or reached <= crossings[first]:
            return max(reached, t)
        now, t = int(other[first]), max(float(crossings[first]), t)
    return t


def _tripping_stress_shape(half_waves: int, x: np.ndarray) -> np.ndarray:
    """Return the warping stress of tripping along the span (x / L), 1 at the crests.

    ``sin(m pi x / L)``: zero at both ends.  Between the outer crests the
    envelope counts, because the stress has both signs at the two flange edges.
    """

    phase = half_waves * np.minimum(x, 1.0 - x)
    return np.where(phase < 0.5, np.sin(math.pi * phase), 1.0)


def _stiffener_torsional_edge_distance(
    panel: S3PanelInput,
    stiffener_section: S3SectionProperties,
) -> float:
    """Return a reduced free-edge distance for SI torsional deformation."""

    if panel.stiffener_type == "Flatbar":
        return 0.5 * panel.web_thickness
    if panel.stiffener_type == "T-bar":
        return 0.5 * panel.flange_width

    stiffener_area = max(stiffener_section.stiffener_area, EPS)
    edge_distance = panel.flange_width - (
        panel.stiffener_height * panel.web_thickness**2
        + panel.flange_thickness * panel.flange_width**2
    ) / (
        2.0 * stiffener_area
    )
    return max(edge_distance, EPS)


def _stiffener_torsional_deformation_stress(
    panel: S3PanelInput,
    stiffener_section: S3SectionProperties,
    effective_axial_stress: float,
    config: S3SolverConfig,
    load_factor: float | None = None,
    shed_stress: float = 0.0,
    column_force: float | None = None,
) -> dict[str, Any]:
    """Return the SI-only torsional deformation stress used in stiffener yield.

    The stiffener rotates about its connection with the plate by
    ``phi0 sin(k x)``, ``k = m pi / l``, initially and by ``phi0 r / (1 - r) sin(k x)`` more under
    load, ``r`` being the axial stress over the torsional reference stress.
    The flange, at the distance ``z_f`` from the plate, follows sideways and
    bends in its own plane: ``E y_w z_f phi''`` at its free edge (warping
    stress, sectorial coordinate ``y_w z_f``).  This is the stress
    ``sigma_w = E y_w (t_f / 2 + h_w) Phi_0 (m pi / l)^2 (1 / (1 - r) - 1)`` of
    DNV-CG-0128 and IACS CSR, with ``Phi_0 = 1e-4 l / (m h_w)``.

    The rules take the ``m`` that buckles first.  Two half-wave numbers with
    nearly the same critical stress have very different warping stresses, so
    the stress would jump with the smallest change of a dimension.  Therefore
    every ``m`` counts with its own critical stress, the plate being as it is
    when the first one buckles (:func:`_tripping_stresses`), and the largest
    stress of every section is used: ``wave_stresses`` holds the crests,
    :func:`_tripping_stress_envelope` gives the stress along the span.  The
    initial movement ``Phi_0 z_f`` is the largest one over the height; in short
    waves that is the web, and the flange has only its share of it.

    With ``load_factor`` the stresses that vary along the span are added,
    ``varying_stress`` from :meth:`_CoupledTripping.warping_stress` for every
    direction of the pressure, with the plate at this load; ``plastic_varying_stress`` gives it for one direction
    with the moment of a plastic hinge; ``shed_stress`` is the compression that the buckled
    plate has shed into the stiffener.  ``tripped`` tells that no equilibrium
    is left.  The moments grow by the axial force up to ``column_force``, as in
    :func:`_continuous_stiffener_yield_ratios` and
    :func:`_sniped_stiffener_yield_ratios`.
    """

    axial_compression = max(effective_axial_stress, 0.0)
    edge_distance = _stiffener_torsional_edge_distance(panel, stiffener_section)
    flange_thickness = 0.0 if panel.stiffener_type == "Flatbar" else panel.flange_thickness
    flange_distance = panel.stiffener_height + 0.5 * flange_thickness
    result: dict[str, Any] = {
        "stress": 0.0,
        "edge_distance": edge_distance,
        "flange_distance": flange_distance,
        "half_waves": 1,
        "effective_length": panel.length,
        "imperfection_rotation": 0.0,
        "reference_stress": 0.0,
        "stress_ratio": 0.0,
        "wave_stresses": (),
        "varying_stress": None,
        "plastic_varying_stress": None,
        "tripped": False,
    }

    def flange_stress(waves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the initial rotation and the warping stress at the crests that it alone would have."""

        lengths = panel.length / waves
        rotation = config.torsional_imperfection_scale * 1.0e-4 * lengths / max(panel.stiffener_height, EPS)
        return rotation, (
            panel.elastic_modulus * edge_distance * flange_distance * rotation * (math.pi / lengths) ** 2
        )

    if not axial_compression <= EPS:
        # Also without applied axial compression: the buckled plating sheds
        # compression into the stiffener.
        applied = panel.axial_stress + _tripping_transverse_strain_stress(panel, build_section_properties(panel))
        try:
            _, critical, share = _tripping_stresses(panel, max(applied, 0.0))
        except _NotANumber:
            return {**result, "stress": math.nan}
        critical = config.torsional_restraint_factor * critical
        ratios = np.minimum(axial_compression / np.maximum(critical, EPS), 1.0 - 1.0e-6)
        waves = np.arange(1, len(critical) + 1)
        rotation, crests = flange_stress(waves)
        stresses = share * crests * ratios / (1.0 - ratios)
        largest = int(np.argmax(stresses))
        result.update(
            stress=float(stresses[largest]),
            half_waves=largest + 1,
            effective_length=panel.length / (largest + 1),
            imperfection_rotation=float(rotation[largest]),
            reference_stress=float(critical[largest]),
            stress_ratio=float(ratios[largest]),
            wave_stresses=tuple(stresses.tolist()),
        )

    model = None if load_factor is None else _coupled_tripping(panel)
    if model is not None:
        amplitudes = flange_stress(model.waves)[1] / np.square(model.k)

        def plastic_varying_stress(pressure_sign: float, plastic: _PlasticMoment) -> np.ndarray | None:
            try:
                return model.plastic_warping_stress(
                    load_factor, shed_stress, pressure_sign, config.torsional_restraint_factor, amplitudes, plastic,
                    column_force,
                )
            except _NotANumber:
                return np.full(len(_CONTINUOUS_STATIONS), math.nan)

        result["plastic_varying_stress"] = plastic_varying_stress
        try:
            varying = model.warping_stress(
                load_factor,
                shed_stress,
                _tripping_pressure_signs(panel, config),
                config.torsional_restraint_factor,
                amplitudes,
                column_force,
            )
        except _NotANumber:
            return {**result, "stress": math.nan, "wave_stresses": ()}
        if varying is None:
            result.update(stress=math.inf, tripped=True)
        else:
            result.update(
                stress=_largest_ratio(result["stress"], *(float(np.max(values)) for values in varying.values())),
                varying_stress={sign: tuple(values.tolist()) for sign, values in varying.items()},
            )
    return result


def _tripping_stress_envelope(torsional: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """Return the largest warping stress of tripping of one half-wave number at x / L.

    See :func:`_stiffener_torsional_deformation_stress`; :func:`_with_varying_stress` adds the coupled half-waves.
    """

    crests = np.asarray(torsional["wave_stresses"])
    if not len(crests):
        return np.zeros(np.shape(x))
    if np.isnan(crests).any():
        return np.full(np.shape(x), math.nan)
    # Only half-wave numbers whose crest is above those of all lower and all higher ones can govern:
    # a lower one reaches its crest later, a higher one earlier.
    waves = np.flatnonzero(crests >= np.maximum.accumulate(crests[::-1])[::-1]) + 1
    column = (-1, *(1,) * np.ndim(x))
    return np.maximum(
        np.max(crests[waves - 1].reshape(column) * _tripping_stress_shape(waves.reshape(column), x), axis=0), 0.0
    )


def _with_varying_stress(
    torsional: Mapping[str, Any], x: np.ndarray, envelope: np.ndarray, pressure_sign: float
) -> np.ndarray:
    """Return the larger of ``envelope`` and the warping stress of the coupled half-waves at x / L.

    ``pressure_sign`` is the direction of the pressure whose moment acts together with it: 1 plate side, -1
    stiffener side, 0 absent.
    """

    varying = (torsional["varying_stress"] or {}).get(pressure_sign)
    if varying is None:
        return envelope
    return np.maximum(
        envelope, varying if x is _CONTINUOUS_STATIONS else np.interp(x, _CONTINUOUS_STATIONS, varying)
    )


def _plate_membrane_field(
    panel: S3PanelInput | U3PanelInput,
    modes: Sequence[RitzMode],
    config: S3SolverConfig,
    runtime: RitzRuntime | None,
) -> MembraneField | None:
    if runtime is not None and runtime.membrane is not None:
        return runtime.membrane
    return build_membrane_field(
        modes,
        panel.length,
        panel.width,
        panel.plate_thickness,
        panel.elastic_modulus,
        [mode.imperfection for mode in modes],
        config.membrane_hot_spot_fractions,
        poisson_ratio=panel.poisson_ratio,
    )


def _plate_yield_ratio(
    panel: S3PanelInput,
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    load_factor: float,
    config: S3SolverConfig,
    runtime: RitzRuntime | None = None,
) -> float:
    """Return the redistributed membrane stress control ratio for the plating.

    PULS evaluates its plate limit states on the redistributed membrane
    stresses (mid-plane stresses of each component plate); bending stresses
    across the plate thickness are explicitly excluded from the yield criteria
    (PULS User Manual Sec.3.1 and Sec.3.10.1).  The second-order membrane
    stresses follow from the exact Airy solution of the Marguerre
    compatibility equation for the Ritz deflection field, evaluated on a grid
    that includes the supported edges where the redistribution concentrates
    compression.
    """

    field = _plate_membrane_field(panel, modes, config, runtime)
    if field is None:
        return _first_order_von_mises_ratio(panel, load_factor, config)

    total_deflection = np.asarray(amplitudes, dtype=float) + np.asarray(
        [mode.imperfection for mode in modes], dtype=float
    )
    membrane_amplitudes = _membrane_amplitudes(field, total_deflection)
    sigma_x2, sigma_y2, tau2 = _membrane_stress_components(field, membrane_amplitudes)
    sigma_x1, sigma_y1 = applied_plate_stress_field(
        panel,
        field.grid_x_fractions,
        field.grid_y_fractions,
    )
    sigma_x1 = sigma_x1 + _plate_transverse_strain_share(panel) * sigma_y1
    sigma_x = load_factor * sigma_x1 + sigma_x2
    sigma_y = load_factor * sigma_y1 + sigma_y2
    tau = load_factor * panel.shear_stress + tau2
    return _max_von_mises_ratio(sigma_x, sigma_y, tau, panel.yield_stress_plate)


# Halvings of the range of the share of twist and bending in :func:`_plate_section_ratio`.
MOMENT_SHARE_STEPS = 16


def _plate_section_ratio(
    panel: S3PanelInput,
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    load_factor: float,
    config: S3SolverConfig,
    runtime: RitzRuntime,
) -> float:
    """Return the load ratio at which a section of the plate yields through its thickness, at least the membrane ratio.

    :func:`_plate_yield_ratio` leaves the bending of the plate out.  In a plate
    that buckles near yield (``s / t`` 30 to 50) the bending of the buckles
    takes a part of the section.  Ilyushin's condition for membrane forces and
    moments together:

        |N|^2 / (fy t)^2 + |M|^2 / (fy t^2 / 4)^2 + |(N, M)| / (sqrt(3) fy t fy t^2 / 4) = 1,

    ``|.|`` von Mises and ``(N, M)`` its scalar product.

    The deflection is the elastic one.  It fixes the lateral load on the plate,
    ``p`` and the membrane forces times the curvature, but not how bending and
    twisting share it: with ``w = a sin(k x) sin(l y)`` the moments

        M_x = D a (k^2 + n l^2) sin sin,  M_y = D a (l^2 + n k^2) sin sin,  M_xy = -D a (1 - n) k l cos cos

    carry ``D a (k^2 + l^2)^2 sin sin`` with every ``n``, not only with Poisson's
    ratio, and need no moment at the edges.  Twist that yields at the corner of
    a buckle passes load on to bending in its middle.  Every state in
    equilibrium below yield would count (lower bound theorem), so ``n`` is the
    one from 0 to 1 with the lowest ratio.  It is an estimate and no proven
    lower bound: Ilyushin's condition is itself an approximation (up to 0.3 %
    above a stress block found) and is checked at the grid points only.  The
    evidence is the comparison with shell models.
    """

    membrane = _plate_yield_ratio(panel, modes, amplitudes, load_factor, config, runtime)
    field = _plate_membrane_field(panel, modes, config, runtime)
    if field is None:
        return membrane
    added = np.asarray(amplitudes, dtype=float)
    deflection = added + np.asarray([mode.imperfection for mode in modes], dtype=float)
    second = _membrane_stress_components(field, _membrane_amplitudes(field, deflection))
    first_x, first_y = applied_plate_stress_field(panel, field.grid_x_fractions, field.grid_y_fractions)
    first_x = first_x + _plate_transverse_strain_share(panel) * first_y
    sigma_x = load_factor * first_x + second[0]
    sigma_y = load_factor * first_y + second[1]
    tau = load_factor * panel.shear_stress + second[2]
    kx, ky = (np.asarray([getattr(mode, name) for mode in modes]) for name in ("kx", "ky"))
    m, n = (np.asarray([getattr(mode, name) for mode in modes]) for name in ("m", "n"))
    # Sums over the modes at the stations, first over the waves along x and then along y.
    stations = field.y_shapes[0].shape[0]
    x_phase = math.pi * np.outer(field.grid_x_fractions[::stations], np.arange(int(m.max()) + 1))
    y_phase = math.pi * np.outer(field.grid_y_fractions[:stations], np.arange(int(n.max()) + 1))

    def summed(x_shapes: np.ndarray, values: np.ndarray, y_shapes: np.ndarray) -> np.ndarray:
        table = np.zeros((x_shapes.shape[1], y_shapes.shape[1]))
        np.add.at(table, (m, n), values)
        return (x_shapes @ table @ y_shapes.T).ravel()

    x_sines, y_sines = np.sin(x_phase), np.sin(y_phase)
    # Stress at the surface times 2 / 3: the moment over the one of the plastic section, times the yield stress.
    poisson = panel.poisson_ratio
    scale = panel.elastic_modulus * panel.plate_thickness / (3.0 * (1.0 - poisson**2))
    across_x = summed(x_sines, scale * added * kx**2, y_sines)
    across_y = summed(x_sines, scale * added * ky**2, y_sines)
    twist = summed(np.cos(x_phase), -scale * added * kx * ky, np.cos(y_phase))
    alone = sigma_x**2 - sigma_x * sigma_y + sigma_y**2 + 3.0 * tau**2

    def squares(share: float) -> tuple[np.ndarray, ...]:
        """Return the left side of the condition at the stations, times ``fy^2``, for ``n = share``, and its terms."""

        bending_x, bending_y = across_x + share * across_y, across_y + share * across_x
        torsion = (1.0 - share) * twist
        both = (
            sigma_x * bending_x
            + sigma_y * bending_y
            - 0.5 * (sigma_x * bending_y + sigma_y * bending_x)
            + 3.0 * tau * torsion
        )
        square = (
            alone
            + bending_x**2 - bending_x * bending_y + bending_y**2 + 3.0 * torsion**2
            + np.abs(both) / math.sqrt(3.0)
        )
        return square, bending_x, bending_y, torsion, both

    def largest(share: float) -> tuple[float, float]:
        """Return the largest left side of the condition, times ``fy^2``, for ``n = share`` and its slope by ``n``."""

        square, bending_x, bending_y, torsion, both = squares(share)
        at = np.unravel_index(int(np.argmax(square)), square.shape)
        x_, y_, mx, my, mxy = (values[at] for values in (across_x, across_y, bending_x, bending_y, torsion))
        nx, ny, nxy = (np.broadcast_to(values, square.shape)[at] for values in (sigma_x, sigma_y, tau))
        slope = (2.0 * mx - my) * y_ + (2.0 * my - mx) * x_ - 6.0 * mxy * twist[at]
        slope += math.copysign(1.0, both[at]) / math.sqrt(3.0) * (
            nx * y_ + ny * x_ - 0.5 * (nx * x_ + ny * y_) - 3.0 * nxy * twist[at]
        )
        return float(square[at]), float(slope)

    # The largest of convex functions is convex: its slope tells on which side the lowest value is.  Every value is
    # that of a state in equilibrium.
    least, slope = largest(poisson)
    low, high = (0.0, poisson) if slope > 0.0 else (poisson, 1.0)
    # The left side is convex in n at every station too.  The largest one is nowhere in the range below its tangent
    # here, so a station that stays below that at both ends of the range is never the largest and is left out (with
    # a margin for round-off).  One that is not a number stays.
    floor = min(least + slope * (low - poisson), least + slope * (high - poisson))
    kept = ~(np.maximum(squares(low)[0], squares(high)[0]) < floor * (1.0 - 1.0e-9))
    sigma_x, sigma_y, tau, alone, across_x, across_y, twist = (
        values[kept] for values in (sigma_x, sigma_y, tau, alone, across_x, across_y, twist)
    )
    for _ in range(MOMENT_SHARE_STEPS):
        if not least >= 0.0 or high - low <= 0.0:
            break
        middle = 0.5 * (low + high)
        value, slope = largest(middle)
        # Not a number stays: it refuses the panel.
        least = value if not value >= least else least
        low, high = (low, middle) if slope > 0.0 else (middle, high)
    root = math.sqrt(least) if least >= 0.0 else math.nan
    return _largest_ratio(membrane, root / max(panel.yield_stress_plate, EPS))


def applied_plate_stress_field(
    panel: S3PanelInput | U3PanelInput,
    x_fractions: np.ndarray,
    y_fractions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the applied (first-order) sigma_x, sigma_y at unit load factor.

    The linear distributions follow the input definitions (and DNV-RP-C201
    Figs 6-5 and 6-6): sigma_y varies along the length (x), from
    ``transverse_stress_1`` at x = 0 to ``transverse_stress_2`` at x = length;
    for U3 sigma_x varies across the width (y), from ``axial_stress_1`` at
    y = 0 to ``axial_stress_2`` at y = width.  S3 sigma_x is uniform.  Each
    normal stress therefore varies only transverse to its own direction,
    which satisfies in-plane equilibrium without shear.
    """

    x_fractions = np.asarray(x_fractions, dtype=float)
    y_fractions = np.asarray(y_fractions, dtype=float)
    first, second = _axial_edge_stresses(panel)
    sigma_x = first + (second - first) * y_fractions
    sigma_y = panel.transverse_stress_1 + (
        panel.transverse_stress_2 - panel.transverse_stress_1
    ) * x_fractions
    return sigma_x, sigma_y


def _first_order_von_mises_ratio(
    panel: S3PanelInput | U3PanelInput,
    load_factor: float,
    config: S3SolverConfig,
) -> float:
    """Return the first-order plate von Mises ratio over the hot-spot grid."""

    fractions = np.asarray(config.membrane_hot_spot_fractions, dtype=float)
    grid_x = np.repeat(fractions, len(fractions))
    grid_y = np.tile(fractions, len(fractions))
    sigma_x, sigma_y = applied_plate_stress_field(panel, grid_x, grid_y)
    sigma_x = sigma_x + _plate_transverse_strain_share(panel) * sigma_y
    tau = np.full_like(sigma_x, panel.shear_stress)
    return _max_von_mises_ratio(
        load_factor * sigma_x,
        load_factor * sigma_y,
        load_factor * tau,
        panel.yield_stress_plate,
    )


def _u3_plate_yield_ratio(
    panel: U3PanelInput,
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    load_factor: float,
    config: S3SolverConfig,
    runtime: RitzRuntime | None = None,
) -> float:
    """Return the redistributed membrane stress control ratio for the plate.

    Same membrane-stress limit-state form as the S3 plate criterion; sigma_x
    varies linearly across the width and sigma_y along the length (see
    :func:`applied_plate_stress_field`).
    """

    return _plate_yield_ratio(panel, modes, amplitudes, load_factor, config, runtime)


def u3_yield_utilization(
    panel: U3PanelInput,
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    load_factor: float,
    config: S3SolverConfig,
    runtime: RitzRuntime | None = None,
) -> dict[str, Any]:
    plate_ratio = _u3_plate_yield_ratio(panel, modes, amplitudes, load_factor, config, runtime)
    return {
        "max": _largest_ratio(plate_ratio),
        "plate": plate_ratio,
        "stiffener": None,
        "stiffener_induced": None,
        "plate_induced": None,
    }


def _transverse_strain_shares(panel: S3PanelInput, section: S3SectionProperties) -> tuple[float, float]:
    """Return the axial stress in stiffener and plate per unit transverse stress of the plate.

    Plate and stiffener have the same axial strain,
    ``sigma_p - nu sigma_y = sigma_s``, and carry the applied force together,
    ``sigma_p A_p + sigma_s A_s = sigma_x A``.  Hence
    ``sigma_s = sigma_x - nu sigma_y A_p / A`` and
    ``sigma_p = sigma_x + nu sigma_y A_s / A``.  This holds for edges that stay
    straight and move freely ("Integrated"); the girder supports are treated
    alike, see :func:`_support_model_notes`.
    """

    share = panel.poisson_ratio / max(section.area, EPS)
    return -share * section.plate_area, share * section.stiffener_area


def _plate_transverse_strain_share(panel: S3PanelInput | U3PanelInput) -> float:
    """Return the plate share of :func:`_transverse_strain_shares` for the membrane check of the plate.

    Zero without stiffeners, and for sniped stiffeners: their hinged ends
    release the bending moment of the pair of stresses and with it most of the
    share of the plate.  :func:`_sniped_stiffener_yield_ratios` checks both
    plate surfaces with the exact value.
    """

    if not isinstance(panel, S3PanelInput) or panel.stiffener_boundary == "Sniped":
        return 0.0
    return _transverse_strain_shares(panel, build_section_properties(panel))[1]


def _tripping_transverse_strain_stress(panel: S3PanelInput, section: S3SectionProperties) -> float:
    """Return the compression that the applied transverse stress adds to the stiffener in tripping.

    One half-wave over the span: the mean transverse stress counts.  Continuous
    stiffeners have the uniform stress of :func:`_transverse_strain_shares`.
    In a sniped stiffener the hinged ends release its moment, so the stress is
    linear over the height (first order).  Tripping weights it with the squared
    distance from the plate; the higher of the values at the centroid of the
    section and at the free edge is used.
    """

    centroid = _transverse_strain_shares(panel, section)[0] * panel.mean_transverse_stress
    if panel.stiffener_boundary != "Sniped":
        return centroid
    return _largest_stress(
        centroid,
        centroid
        * (
            1.0
            - section.centroid_from_plate_midplane
            * section.top_distance
            * section.area
            / max(section.inertia_x, EPS)
        ),
    )


def _sniped_tripping_relief(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    load_factor: float,
    column_force: float,
) -> float:
    """Return the stress that the bending of a sniped stiffener adds to the compression that drives tripping.

    The axial force enters at the plate, so its moment ``N e`` bends the
    stiffener: the compression falls with the distance ``z`` from the plate and
    the flange is mostly in tension.  In tripping the stiffener rotates about
    the plate, and the work of a stress goes with ``z^2``.  Returned is the
    mean of ``-M (z - z_c) / I`` over the stiffener with this weight, a
    negative value.  Zero where the moments compress the flange, as under axial
    tension: that compression is in the stress check of the flange, and as for
    continuous stiffeners it is not counted here.

    ``M`` is the lowest moment that counts: the end moment without its growth
    in the span, less the bow towards the plate and less the pressure on the
    stiffener side, both at midspan.  Pressure on the plate side is not
    credited, it may be absent.  The released transverse strain is in
    :func:`_tripping_transverse_strain_stress`.
    """

    moments = _sniped_stiffener_moments(panel, gross_section, stiffener_section, load_factor, column_force)
    if math.isinf(moments["bow_midspan"]):
        return 0.0  # no equilibrium: the yield check fails anyway
    moment = moments["end"] - abs(moments["bow_midspan"])
    if -1.0 in PRESSURE_SIDE_SIGNS[panel.pressure_side]:
        moment -= moments["pressure_midspan"]
    root = 0.5 * panel.plate_thickness
    top = root + panel.stiffener_height
    square = panel.web_thickness * (top**3 - root**3) / 3.0
    cube = panel.web_thickness * (top**4 - root**4) / 4.0
    if panel.stiffener_type != "Flatbar":
        flange_area, level = panel.flange_width * panel.flange_thickness, top + 0.5 * panel.flange_thickness
        square += flange_area * level**2
        cube += flange_area * level**3
    lever = cube / max(square, EPS) - moments["eccentricity"]
    stress = -moment * lever / max(stiffener_section.inertia_x, EPS)
    return 0.0 if stress >= 0.0 else stress


def _stiffener_effective_axial_stress(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    load_factor: float,
    runtime: RitzRuntime | None = None,
    amplitudes: Sequence[float] | None = None,
) -> dict[str, float]:
    """Return attached-plating effective axial stress for stiffener checks.

    When the nonlinear response is available the redistributed membrane edge
    stress along the plate/stiffener junction lines is added.  Averaging the
    second-order Airy field along a junction keeps only its ``p = 0``
    harmonics, which is the analytic form of the load shed from the buckled
    plating into the stiffeners (compatibility of junction strain).

    ``stress`` is the stress in the stiffener with the mean transverse stress
    (:func:`_transverse_strain_shares`), ``force_stress`` the part without
    transverse stress and ``plate_stress`` the mean stress of the plate, without
    the shed stress.  The second-order transverse stress has no mean along a
    junction and adds nothing.
    """

    nominal_stress = load_factor * panel.axial_stress
    area_factor = gross_section.area / max(stiffener_section.area, EPS)
    shed_stress = 0.0
    if (
        runtime is not None
        and runtime.membrane is not None
        and amplitudes is not None
        and len(amplitudes) == len(runtime.imperfection)
    ):
        field = runtime.membrane
        total_deflection = np.asarray(amplitudes, dtype=float) + runtime.imperfection
        membrane_amplitudes = _membrane_amplitudes(field, total_deflection)
        edge_means = field.edge_mean_axial_factors @ membrane_amplitudes
        shed_stress = float(np.max(edge_means))
    transverse = load_factor * panel.mean_transverse_stress
    stiffener_share, plate_share = _transverse_strain_shares(panel, stiffener_section)
    force_stress = nominal_stress * area_factor + shed_stress
    return {
        "stress": force_stress + stiffener_share * transverse,
        "force_stress": force_stress,
        "plate_stress": nominal_stress * area_factor + plate_share * transverse,
        "nominal_stress": nominal_stress,
        "area_factor": area_factor,
        "membrane_shed_stress": shed_stress,
    }


def _global_slenderness_reduction(
    panel: S3PanelInput,
    global_elastic_factor: float | None,
) -> dict[str, float | None]:
    """Return the public stiffener lateral-deformation reduction terms."""

    if global_elastic_factor is None or global_elastic_factor <= EPS:
        return {
            "gamma_reh": None,
            "global_elastic_factor": global_elastic_factor,
            "slenderness": None,
            "reduction_factor": 0.0,
        }

    reference_stress = _stress_von_mises(
        panel.axial_stress,
        panel.mean_transverse_stress,
        panel.shear_stress,
    )
    if reference_stress <= EPS:
        return {
            "gamma_reh": None,
            "global_elastic_factor": global_elastic_factor,
            "slenderness": None,
            "reduction_factor": 0.0,
        }

    gamma_reh = min(panel.yield_stress_plate, panel.yield_stress_stiffener) / reference_stress
    slenderness = math.sqrt(max(gamma_reh / global_elastic_factor, 0.0))
    if slenderness <= 1.56:
        reduction = 1.0 - slenderness**4 / 12.0
    else:
        reduction = 3.0 / max(4.0 * slenderness, EPS)
    return {
        "gamma_reh": gamma_reh,
        "global_elastic_factor": global_elastic_factor,
        "slenderness": slenderness,
        "reduction_factor": min(1.0, max(reduction, 0.0)),
    }


def _stiffener_lateral_deformation_moment(
    panel: S3PanelInput,
    stiffener_section: S3SectionProperties,
    load_factor: float,
    global_elastic_factor: float | None,
    amplification_by: str = "global",
) -> dict[str, float | None]:
    """Return guide-style stiffener moment from lateral deformation.

    ``amplification_by="stiffener"``: moment ``N w0 / (1 - N / F_E)`` of the
    axial force in the bow ``w0 = L / 1000``; none in tension.
    """

    slenderness = _global_slenderness_reduction(panel, global_elastic_factor)
    if (
        load_factor <= EPS
        or global_elastic_factor is None
        or slenderness["reduction_factor"] <= EPS
    ):
        return {
            "moment": 0.0,
            "ideal_elastic_buckling_force": 0.0,
            "assumed_imperfection": panel.length / 1000.0,
            "amplification": 0.0,
            **slenderness,
        }
    if global_elastic_factor <= load_factor + EPS:
        # The bow grows without limit when the load reaches the global elastic
        # factor; no equilibrium exists beyond it.
        return {
            "moment": math.inf,
            "ideal_elastic_buckling_force": 0.0,
            "assumed_imperfection": panel.length / 1000.0,
            "amplification": math.inf,
            **slenderness,
        }

    effective_length = panel.length
    ideal_elastic_force = (
        math.pi**2
        * panel.elastic_modulus
        * stiffener_section.inertia_x
        / max(effective_length**2, EPS)
    )
    amplification = load_factor / max(global_elastic_factor - load_factor, EPS)
    assumed_imperfection = effective_length / 1000.0
    if amplification_by == "stiffener":
        share = max(load_factor * panel.axial_stress * stiffener_section.area, 0.0) / max(ideal_elastic_force, EPS)
        amplification = share / (1.0 - share) if share < 1.0 else math.inf
        return {
            "moment": ideal_elastic_force * amplification * assumed_imperfection,
            "ideal_elastic_buckling_force": ideal_elastic_force,
            "assumed_imperfection": assumed_imperfection,
            "amplification": amplification,
            **slenderness,
        }
    moment = (
        ideal_elastic_force
        * float(slenderness["reduction_factor"])
        * amplification
        * assumed_imperfection
    )
    return {
        "moment": moment,
        "ideal_elastic_buckling_force": ideal_elastic_force,
        "assumed_imperfection": assumed_imperfection,
        "amplification": amplification,
        **slenderness,
    }


def _stiffener_yield_ratios(
    panel: S3PanelInput,
    gross_section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    load_factor: float,
    config: S3SolverConfig,
    global_elastic_factor: float | None = None,
    runtime: RitzRuntime | None = None,
    column_force: float | None = None,
) -> dict[str, Any]:
    pressure_moment = _pressure_stiffener_bending_moment(panel)
    elastic_up_to = ELASTIC_MOMENTS_UP_TO * min(_s3_major_yield_utilization_limit(config), config.pressure_yield_limit)
    effective_axial = _stiffener_effective_axial_stress(
        panel,
        gross_section,
        stiffener_section,
        load_factor,
        runtime,
        amplitudes,
    )
    if column_force is None:
        column_force = _sniped_column_force(panel, gross_section, stiffener_section, None)
    torsional_deformation = _stiffener_torsional_deformation_stress(
        panel,
        stiffener_section,
        effective_axial["force_stress"]
        + load_factor * _tripping_transverse_strain_stress(panel, stiffener_section)
        + (
            _sniped_tripping_relief(panel, gross_section, stiffener_section, load_factor, column_force)
            if panel.stiffener_boundary == "Sniped"
            else 0.0
        ),
        config,
        load_factor,
        effective_axial["membrane_shed_stress"],
        column_force,
    )
    lateral_deformation = _stiffener_lateral_deformation_moment(
        panel,
        stiffener_section,
        load_factor,
        global_elastic_factor,
        config.continuous_bow_amplification,
    )
    max_curvature = 0.0
    if runtime is not None:
        amplitude_array = np.asarray(amplitudes, dtype=float)
        if runtime.global_centerline_d2x.size:
            max_curvature = float(np.max(np.abs(runtime.global_centerline_d2x @ amplitude_array)))
    else:
        for x_fraction in config.hot_spot_grid:
            d2x, _, _ = _mode_curvatures(
                modes,
                amplitudes,
                panel.length * x_fraction,
                0.5 * panel.width,
                family=("global", "global-cylindrical"),
            )
            max_curvature = max(max_curvature, abs(d2x))
    si_deflection_stress = panel.elastic_modulus * stiffener_section.top_distance * max_curvature
    pi_deflection_stress = panel.elastic_modulus * stiffener_section.bottom_distance * max_curvature
    # The Ritz response deflection stresses stay diagnostic: the guide-style
    # Perry lateral-deformation moment (with its slenderness reduction)
    # carries the global bending in the SI/PI branches, while the cylindrical
    # response enters the limit states through the membrane field.
    sniped, plastic_moments = None, {}
    if panel.stiffener_boundary == "Sniped":
        sniped = _sniped_stiffener_yield_ratios(
            panel,
            gross_section,
            stiffener_section,
            load_factor,
            effective_axial["force_stress"],
            torsional_deformation,
            column_force,
            global_elastic_factor,
        )
        si_moment, pi_moment = -sniped["stiffener_moment"], sniped["plate_moment"]
        si_stress, pi_stress = sniped["stiffener_induced_stress"], sniped["plate_induced_stress"]
    else:
        branches = _continuous_stiffener_yield_ratios(
            panel,
            gross_section,
            stiffener_section,
            load_factor,
            effective_axial["force_stress"],
            torsional_deformation,
            float(lateral_deformation["moment"]),
            column_force,
            "both" if config.continuous_pressure_side == "both" else panel.pressure_side,
            # The pressure alone is judged with the elastic moments: a stiffener that yields or trips then is refused.
            elastic_up_to if load_factor > 0.0 else math.inf,
        )
        plastic_moments = branches["plastic_moments"]
        if plastic_moments:
            varying = {**(torsional_deformation["varying_stress"] or {}), **branches["plastic_varying_stress"]}
            torsional_deformation["varying_stress"] = varying
            # The twist of the moments that are left, not of the elastic ones.
            torsional_deformation["stress"] = _largest_ratio(
                0.0, *torsional_deformation["wave_stresses"], *(max(values) for values in varying.values())
            )
        si_stress, pi_stress = branches["stiffener_induced"], branches["plate_induced"]
        si_moment, pi_moment = si_stress["moment"], pi_stress["moment"]
    # A function: not for the diagnostics.
    del torsional_deformation["plastic_varying_stress"]
    si_moment_stress = si_moment / max(stiffener_section.top_section_modulus, EPS)
    pi_moment_stress = pi_moment / max(stiffener_section.attached_plate_section_modulus, EPS)
    if math.isnan(torsional_deformation["stress"]):
        si_stress = {**si_stress, "ratio": math.nan}
    elif torsional_deformation["tripped"]:
        si_stress = {**si_stress, "ratio": math.inf}
    si_ratio = si_stress["ratio"]
    pi_ratio = pi_stress["ratio"]
    largest_ratio = _largest_ratio(si_ratio, pi_ratio)
    if plastic_moments and largest_ratio < elastic_up_to:
        # The elastic moments decide up to here: no step in the ratio along the load path.
        largest_ratio = elastic_up_to
    return {
        "max": largest_ratio,
        "stiffener_induced": si_ratio,
        "plate_induced": pi_ratio,
        "effective_axial_stress": effective_axial,
        "stiffener_induced_stress": si_stress,
        "plate_induced_stress": pi_stress,
        "signed_bending_stress": {
            "stiffener_moment": si_moment_stress,
            "plate_moment": pi_moment_stress,
            "ritz_stiffener_deflection": si_deflection_stress,
            "ritz_plate_deflection": -pi_deflection_stress,
        },
        "pressure_moment": pressure_moment,
        "plastic_moments": {side: plastic._asdict() for side, plastic in plastic_moments.items()},
        "sniped_stiffener": sniped,
        "lateral_deformation_moment": lateral_deformation,
        "torsional_deformation_stress": torsional_deformation["stress"],
        "torsional_deformation": torsional_deformation,
    }


def yield_utilization(
    panel: S3PanelInput,
    section: S3SectionProperties,
    stiffener_section: S3SectionProperties,
    modes: Sequence[RitzMode],
    amplitudes: Sequence[float],
    load_factor: float,
    config: S3SolverConfig,
    global_elastic_factor: float | None = None,
    runtime: RitzRuntime | None = None,
    column_force: float | None = None,
) -> dict[str, Any]:
    plate_ratio = _plate_yield_ratio(panel, modes, amplitudes, load_factor, config, runtime)
    stiffener_ratios = _stiffener_yield_ratios(
        panel,
        section,
        stiffener_section,
        modes,
        amplitudes,
        load_factor,
        config,
        global_elastic_factor,
        runtime,
        column_force,
    )
    return {
        "max": _largest_ratio(plate_ratio, stiffener_ratios["max"]),
        "plate": plate_ratio,
        "stiffener": stiffener_ratios["max"],
        "stiffener_induced": stiffener_ratios["stiffener_induced"],
        "plate_induced": stiffener_ratios["plate_induced"],
        "effective_axial_stress": stiffener_ratios["effective_axial_stress"],
        "stiffener_induced_stress": stiffener_ratios["stiffener_induced_stress"],
        "plate_induced_stress": stiffener_ratios["plate_induced_stress"],
        "signed_bending_stress": stiffener_ratios["signed_bending_stress"],
        "pressure_moment": stiffener_ratios["pressure_moment"],
        "plastic_moments": stiffener_ratios["plastic_moments"],
        "sniped_stiffener": stiffener_ratios["sniped_stiffener"],
        "lateral_deformation_moment": stiffener_ratios["lateral_deformation_moment"],
        "torsional_deformation_stress": stiffener_ratios["torsional_deformation_stress"],
        "torsional_deformation": stiffener_ratios["torsional_deformation"],
    }


def _continuation_summary(followed: _PathResult, config: S3SolverConfig) -> dict[str, Any]:
    return {
        "end": followed.kind,
        "accepted_steps": followed.steps,
        "rejected_steps": followed.rejected,
        "last_accepted_load_factor": followed.load,
        "min_accepted_step": followed.smallest,
        "max_accepted_step": followed.largest,
        "configured_initial_step": config.initial_load_step,
        "configured_max_step": config.max_load_step,
        "configured_step_growth": config.load_step_growth,
    }


def _notes() -> list[str]:
    return [
        "regular S3 unit strip only; T1, K3, corrugation and FRP are outside this milestone",
        "positive PULS CSV normal stress is compression; signed stresses scale while lateral pressure remains fixed",
        "Rayleigh-Ritz sine modes use a reduced local/global strip basis, not the full production PULS basis",
        "plate limit state uses redistributed membrane stresses from the exact Marguerre/Airy solution of the reduced deflection field; through-thickness plate bending is excluded per the PULS limit-state definition",
        "nonlinear membrane stiffness on the continuation path is the energy-consistent von Karman term from the same Airy solution; lateral pressure validity follows the PULS manual linear beam/strip limits",
        "buckling usage is the reduced buckling-strength envelope over ultimate capacity and elastic local/global buckling limits; fixed-pressure material preload contribution is reported in ultimate diagnostics but excluded from buckling-strength control by default",
        "shear-normal Ritz coupling is truncated in elastic and continuation checks; classical local plate shear remains a fallback candidate",
        "web-local compression-shear uses a reduced stiffener-section web-edge compression envelope and a reduced local plate-web interaction; torsional stiffener remains a reduced gross-section estimate",
        "stiffener flange outstand buckles at k = 0.425 without post-buckling reserve",
        "stiffener yield exposes SI/PI section branches, lateral-deformation and sniped bending, SI-only torsional stress, and effective attached plate width; moments add at the section where they act",
        "plate and stiffener have the same axial strain, so transverse stress in the plate changes the axial stress in both (panel edges straight and free to move)",
        "global longitudinal strip stiffness degrades from local elastic utilization on the nonlinear load path",
        "ultimate capacity is capped at the column-type global elastic buckling factor (no post-buckling reserve for global column buckling) and is never lifted to the elastic envelope",
        "transverse stress varies linearly along the stiffener in the yield checks; elastic buckling uses the DNV-RP-C201 Sec 6.8 design value; the local plate Ritz basis adapts to the aspect ratio",
        "PULS user manual S3 limits are reported as diagnostics; covered-domain gates remain controlled by solver config",
    ]


def _u3_notes() -> list[str]:
    return [
        "regular U3 unstiffened rectangular panels only; T1, K3, corrugation and FRP are outside this milestone",
        "positive PULS export normal stress is compression; signed stresses scale while lateral pressure remains fixed",
        "Rayleigh-Ritz sine modes use an isotropic plate basis with simply-supported trigonometric shapes",
        "buckling usage is the reduced buckling-strength envelope over first-yield capacity and elastic plate/shear buckling limits",
        "plate limit state uses redistributed membrane stresses from the exact Marguerre/Airy solution; through-thickness plate bending is excluded per the PULS limit-state definition, while the manual clamped-strip pressure limit gates lateral pressure",
        "U3 edge stresses vary linearly in the yield checks (sigma_x across the width, sigma_y along the length); elastic buckling uses the DNV-RP-C201 equivalent drivers (Sec 6.6 k_sigma(psi) for sigma_x, Sec 6.8 for sigma_y)",
        "Ritz plate basis adapts to the aspect ratio (about a/b half-waves); rotational support CL is analysed as simply supported and FS is rejected",
        "PULS user manual U3 limits are reported as diagnostics; covered-domain gates remain controlled by solver config",
    ]


def _invalid_result(reason: str, diagnostics: dict[str, Any] | None = None) -> S3Result:
    return S3Result(
        buckling_usage_factor=None,
        ultimate_usage_factor=None,
        valid=False,
        elastic_buckling_usage_factor=None,
        invalid_reason=reason,
        diagnostics=diagnostics or {},
        covered_domain_notes=_notes(),
    )


def _invalid_u3_result(reason: str, diagnostics: dict[str, Any] | None = None) -> S3Result:
    return S3Result(
        buckling_usage_factor=None,
        ultimate_usage_factor=None,
        valid=False,
        elastic_buckling_usage_factor=None,
        invalid_reason=reason,
        diagnostics=diagnostics or {},
        covered_domain_notes=_u3_notes(),
    )


def _pressure_dominated_yield_limit(
    panel: S3PanelInput,
    pressure_yield: Mapping[str, Any],
    final_yield: Mapping[str, Any],
    config: S3SolverConfig,
) -> bool:
    if panel.pressure <= EPS:
        return False
    preload_max = float(pressure_yield.get("max") or 0.0)
    if preload_max <= EPS:
        return False
    preload_share = preload_max / max(_s3_major_yield_utilization_limit(config), EPS)
    return preload_share >= config.pressure_dominated_yield_preload_ratio


GLOBAL_COLUMN_CAP_FAILURE_FAMILIES = (
    "global-stiffener-cutoff",
    GLOBAL_PANEL_SHEAR_FAILURE_FAMILY,
    "torsional-stiffener",
)


# Confidence only: a capacity this close to the global elastic factor depends
# on the assumed bow and has no reserve.
GLOBAL_CAP_PROXIMITY = 0.95


def _global_column_elastic_cap(buckling: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the column-type global elastic factor that bounds the S3 ultimate capacity.

    Column-type global buckling of the stiffener with its attached plating has
    no post-buckling reserve, so the reported ultimate capacity factor may not
    exceed its elastic factor.  In :func:`elastic_buckling_factors` the
    column-type candidates are the ``global-stiffener-cutoff`` failure family:

    * ``global-cylindrical:m,0`` -- y-uniform modes of the stiffener and its
      full attached plate width, simply supported over the span; for m = 1 the
      raw factor is the Euler column ``pi^2 E I / (A L^2) / sigma_x``;
    * ``stiffener-column`` -- the wide-panel orthotropic candidate, which
      reduces to the same Euler column when no transverse stress acts.  Under
      transverse stress it is the global orthotropic sigma_y mode, in which
      the stiffeners bend over the span.  That mode is not in the
      continuation basis (the n >= 1 strip modes vanish at the stiffener
      lines and the cylindrical modes carry no sigma_y drive), so the
      continuation cannot follow it past its elastic load; capping at its
      factor is the only place the ultimate sees global transverse buckling.
      This matches DNV-RP-C201 Sec 7, which turns transverse compression
      into stiffener bending through the equivalent lateral load p0 (7.9)
      with no post-buckling reserve.  The cap is conservative where the mode
      would in fact develop some membrane reserve.

    ``global-panel-shear`` is overall shear buckling of the stiffened panel
    between the girders, combined with the axial and transverse compression
    (:func:`_global_panel_shear_buckling`).  It is not in the continuation
    basis either and gets the same treatment: DNV-RP-C201 Sec 7 gives no
    post-buckling reserve for global shear (7.6, tau_crg), so tension-field
    action of the stiffened panel is not credited.

    The family factor is taken as reported in ``modeled_failure_families``,
    i.e. after the elastic local-global (secant) coupling, which is the global
    factor the continuation's lateral-deformation (Perry) term uses.  The
    ``torsional-stiffener`` (tripping) elastic factor is included as well:
    tripping is the other global stiffener mode without post-buckling reserve
    (the SI torsional-deformation stress already diverges at it, so it acts
    as a safety net).  Local plate, plate-shear and web modes are not used:
    plating has post-buckling reserve.  The ``global-stiffened-strip`` family
    (n >= 1 orthotropic strip modes whose shapes vanish at the stiffener
    lines) is not a column mode and is not used either.
    """

    families = buckling.get("modeled_failure_families") or {}
    candidates = []
    for name in GLOBAL_COLUMN_CAP_FAILURE_FAMILIES:
        row = families.get(name)
        if not row:
            continue
        factor = _optional_float(row.get("critical_factor"))
        if factor is None or factor <= EPS or not math.isfinite(factor):
            continue
        candidates.append(
            {
                "factor": factor,
                "failure_family": name,
                "critical_mode": row.get("critical_mode"),
                "uncoupled_factor": row.get("uncoupled_factor"),
            }
        )
    if not candidates:
        return None
    governing = min(candidates, key=lambda item: item["factor"])
    return {
        **governing,
        "applied": False,
        "basis": "no post-buckling reserve for column-type global buckling",
    }


def _s3_major_yield_utilization_limit(config: S3SolverConfig) -> float:
    """Return the S3 utilization target for major yield/collapse detection."""

    reserve = max(config.s3_major_yield_reserve_factor, EPS)
    return max(config.yield_utilization_limit, EPS) * reserve


def _relative_drift(reference: float | None, candidate: float | None) -> float | None:
    if reference is None or candidate is None:
        return None
    return abs(candidate - reference) / max(abs(reference), EPS)


def _mode_convergence_config(
    config: S3SolverConfig,
    longitudinal_modes: tuple[int, ...],
    transverse_modes: tuple[int, ...],
) -> S3SolverConfig:
    return replace(
        config,
        longitudinal_modes=longitudinal_modes,
        transverse_modes=transverse_modes,
        check_mode_convergence=False,
        auto_mode_count=False,
    )


def _refined_mode_convergence_configs(
    panel: S3PanelInput | U3PanelInput,
    config: S3SolverConfig,
) -> tuple[S3SolverConfig, S3SolverConfig]:
    """Return the medium and high refined bases for the mode-convergence check.

    The refined bases must be richer than the basis actually solved.  With the
    aspect-ratio adaptive plate basis the configured medium/high tuples can be
    smaller than the base, so each refined basis is the configured tuple
    extended to one (medium) or two (high) half-waves beyond the base plate
    basis in each direction.  The refined solves use exactly these tuples.
    """

    base_longitudinal, base_transverse = plate_mode_tuples(panel, config)
    longitudinal_top = max(base_longitudinal, default=0)
    transverse_top = max(base_transverse, default=0)

    def refined(longitudinal: Sequence[int], transverse: Sequence[int], extra: int) -> S3SolverConfig:
        return _mode_convergence_config(
            config,
            _merged_mode_tuple(longitudinal, longitudinal_top + extra),
            _merged_mode_tuple(transverse, transverse_top + extra),
        )

    return (
        refined(config.medium_longitudinal_modes, config.medium_transverse_modes, 1),
        refined(config.high_longitudinal_modes, config.high_transverse_modes, 2),
    )


def _summarize_mode_convergence(
    base_result: S3Result,
    medium_result: S3Result,
    high_result: S3Result,
    config: S3SolverConfig,
    medium_config: S3SolverConfig | None = None,
    high_config: S3SolverConfig | None = None,
) -> dict[str, Any]:
    medium_modes = (
        (list(medium_config.longitudinal_modes), list(medium_config.transverse_modes))
        if medium_config is not None
        else (list(config.medium_longitudinal_modes), list(config.medium_transverse_modes))
    )
    high_modes = (
        (list(high_config.longitudinal_modes), list(high_config.transverse_modes))
        if high_config is not None
        else (list(config.high_longitudinal_modes), list(config.high_transverse_modes))
    )
    medium_buckling = _relative_drift(
        base_result.buckling_usage_factor,
        medium_result.buckling_usage_factor,
    )
    medium_ultimate = _relative_drift(
        base_result.ultimate_usage_factor,
        medium_result.ultimate_usage_factor,
    )
    high_buckling = _relative_drift(
        base_result.buckling_usage_factor,
        high_result.buckling_usage_factor,
    )
    high_ultimate = _relative_drift(
        base_result.ultimate_usage_factor,
        high_result.ultimate_usage_factor,
    )
    finite_drifts = [
        value
        for value in (
            medium_buckling,
            medium_ultimate,
            high_buckling,
            high_ultimate,
        )
        if value is not None and math.isfinite(value)
    ]
    return {
        "enabled": True,
        "medium_basis": {
            "longitudinal_modes": medium_modes[0],
            "transverse_modes": medium_modes[1],
            "valid": medium_result.valid,
            "buckling_usage_factor": medium_result.buckling_usage_factor,
            "ultimate_usage_factor": medium_result.ultimate_usage_factor,
            "buckling_relative_drift": medium_buckling,
            "ultimate_relative_drift": medium_ultimate,
        },
        "high_basis": {
            "longitudinal_modes": high_modes[0],
            "transverse_modes": high_modes[1],
            "valid": high_result.valid,
            "buckling_usage_factor": high_result.buckling_usage_factor,
            "ultimate_usage_factor": high_result.ultimate_usage_factor,
            "buckling_relative_drift": high_buckling,
            "ultimate_relative_drift": high_ultimate,
        },
        "max_relative_drift": max(finite_drifts) if finite_drifts else None,
        "high_confidence_drift_limit": config.high_confidence_drift_limit,
        "medium_confidence_drift_limit": config.medium_confidence_drift_limit,
    }


def _classify_confidence(
    result: S3Result,
    validation_domain: Mapping[str, Any],
    mode_convergence: Mapping[str, Any] | None,
    config: S3SolverConfig,
) -> tuple[str, list[str]]:
    if not result.valid:
        return "low", [f"invalid:{result.invalid_reason or 'unknown'}"]

    reasons: list[str] = []
    domain_reasons = list(validation_domain.get("reasons") or [])
    if domain_reasons:
        reasons.extend(f"domain:{reason}" for reason in domain_reasons)

    if result.ultimate_usage_factor is not None and result.buckling_usage_factor is not None:
        if result.ultimate_usage_factor > result.buckling_usage_factor + EPS:
            reasons.append("usage-order:ultimate-exceeds-buckling")

    if mode_convergence is None or not mode_convergence.get("enabled"):
        reasons.append("mode-convergence:not-run")
        return ("low" if any(reason.startswith("usage-order:") for reason in reasons) else "medium", reasons)

    max_drift = _optional_float(mode_convergence.get("max_relative_drift"))
    medium = mode_convergence.get("medium_basis", {})
    high = mode_convergence.get("high_basis", {})
    if not medium.get("valid") or not high.get("valid"):
        reasons.append("mode-convergence:non-valid-refined-basis")
        return "low", reasons
    if max_drift is None:
        reasons.append("mode-convergence:unavailable")
        return "low", reasons
    reasons.append(f"mode-convergence:max-drift={max_drift:.6g}")
    if max_drift <= config.high_confidence_drift_limit:
        return "high", reasons
    if max_drift <= config.medium_confidence_drift_limit:
        return "medium", reasons
    return "low", reasons


def _attach_reliability(
    result: S3Result,
    panel: S3PanelInput | U3PanelInput,
    config: S3SolverConfig,
    panel_family: str,
    solver: Any,
    validation_reasons: Sequence[str] | None = None,
) -> S3Result:
    downgrades = [
        f"downgrade:{reason}"
        for reason in (result.diagnostics.get("confidence_downgrades") or [])
    ]
    if not config.include_solver_diagnostics and not config.check_mode_convergence:
        confidence = "medium" if result.valid else "low"
        confidence_reasons = [] if result.valid else list(validation_reasons or ())
        if result.valid and downgrades:
            confidence = "low"
            confidence_reasons = confidence_reasons + downgrades
        diagnostics = dict(result.diagnostics)
        diagnostics.setdefault("mode_convergence", {"enabled": False})
        return S3Result(
            buckling_usage_factor=result.buckling_usage_factor,
            ultimate_usage_factor=result.ultimate_usage_factor,
            elastic_buckling_usage_factor=result.elastic_buckling_usage_factor,
            valid=result.valid,
            invalid_reason=result.invalid_reason,
            diagnostics=diagnostics,
            covered_domain_notes=result.covered_domain_notes,
            confidence=confidence,
            confidence_reasons=confidence_reasons,
        )
    validation_domain = _validation_domain(panel, config, panel_family, validation_reasons)
    diagnostics = dict(result.diagnostics)
    diagnostics["validation_domain"] = validation_domain
    mode_convergence = diagnostics.get("mode_convergence")
    if result.valid and config.check_mode_convergence:
        medium_config, high_config = _refined_mode_convergence_configs(panel, config)
        medium_result = solver(panel, medium_config)
        high_result = solver(panel, high_config)
        mode_convergence = _summarize_mode_convergence(
            result,
            medium_result,
            high_result,
            config,
            medium_config,
            high_config,
        )
    elif mode_convergence is None:
        mode_convergence = {"enabled": False}
    diagnostics["mode_convergence"] = mode_convergence
    confidence, confidence_reasons = _classify_confidence(
        result,
        validation_domain,
        mode_convergence,
        config,
    )
    if result.valid and downgrades:
        confidence = "low"
        confidence_reasons = list(confidence_reasons) + downgrades
    diagnostics["confidence"] = confidence
    diagnostics["confidence_reasons"] = confidence_reasons
    return S3Result(
        buckling_usage_factor=result.buckling_usage_factor,
        ultimate_usage_factor=result.ultimate_usage_factor,
        elastic_buckling_usage_factor=result.elastic_buckling_usage_factor,
        valid=result.valid,
        invalid_reason=result.invalid_reason,
        diagnostics=diagnostics,
        covered_domain_notes=result.covered_domain_notes,
        confidence=confidence,
        confidence_reasons=confidence_reasons,
    )


def _slender_plate_downgrades(panel: S3PanelInput | U3PanelInput) -> list[str]:
    """Return the reasons for a lower confidence in the resolution of the plate deflection."""

    downgrades = []
    if _exceeds(_short_side_slenderness(panel), VERY_SLENDER_PLATE_RATIO):
        downgrades.append("very-slender-plate:first-yield-up-to-3-percent-unconservative-at-usage-factors-up-to-2")
    if isinstance(panel, S3PanelInput) and _exceeds(
        SHORTEST_MEASURED_PANEL_RATIO, panel.length / max(panel.width, EPS)
    ):
        downgrades.append(
            "stiffened-panel-wider-than-long:first-yield-may-be-far-unconservative"
        )
    strip = panel.width if isinstance(panel, S3PanelInput) else min(panel.length, panel.width)
    capacity = 4.0 * panel.yield_stress_plate * (panel.plate_thickness / max(strip, EPS)) ** 2
    if _exceeds(panel.pressure, MEASURED_PRESSURE_RATIO * capacity):
        downgrades.append("pressure-above-measured-range:first-yield-accuracy-not-verified")
    if (
        isinstance(panel, S3PanelInput)
        and panel.stiffener_boundary != "Sniped"
        and _exceeds(panel.pressure, HANGING_PLATE_PRESSURE_RATIO * capacity)
    ):
        downgrades.append("pressure-above-plastic-capacity-of-plate:collapse-may-be-far-unconservative")
    return downgrades


def _ultimate_load_panel(
    panel: S3PanelInput,
    section: S3SectionProperties,
    config: S3SolverConfig,
) -> tuple[S3PanelInput, float]:
    """Return the panel with the stresses of the ultimate load path, and their factor.

    With the convention "puls" the transverse and shear stress of a sniped
    panel are multiplied by total area / plate area, as PULS does.  This has
    no mechanical derivation: only the axial force has to pass through the
    plate alone, and equilibrium at the snipe already gives that.  The axial
    stress and the pressure are not multiplied, and neither is any stress in
    the elastic buckling factors, because PULS does not do it there.
    """

    if panel.stiffener_boundary != "Sniped" or config.sniped_stress_convention != "puls":
        return panel, 1.0
    factor = section.area / max(panel.width * panel.plate_thickness, EPS)
    if panel.transverse_stress_1 == panel.transverse_stress_2 == panel.shear_stress == 0.0:
        return panel, factor
    return (
        replace(
            panel,
            transverse_stress_1=factor * panel.transverse_stress_1,
            transverse_stress_2=factor * panel.transverse_stress_2,
            shear_stress=factor * panel.shear_stress,
        ),
        factor,
    )


def solve_s3_panel(panel: S3PanelInput, config: S3SolverConfig | None = None) -> S3Result:
    """Solve the reduced S3 load path and return usage-factor diagnostics.

    The local plate imperfection gets the critical shape and sign that give
    the lowest capacity (:func:`_plate_imperfection_shapes`).
    """

    config = config or S3SolverConfig()
    shared: dict[str, Any] = {}
    sniped = panel.stiffener_boundary == "Sniped"
    # The convergence check compares complete results, with the limit of the plate.
    path_config = replace(config, check_mode_convergence=False) if sniped and config.check_mode_convergence else config
    try:
        result = _governing_imperfection(
            lambda imperfection, stop: _solve_s3_path(panel, path_config, shared, imperfection, stop), shared
        )
    except _NoEnergyFactor:
        refused = _invalid_result("non-convergence", {"stage": "membrane-energy"})
        return _attach_reliability(refused, panel, config, "S3", solve_s3_panel, [])
    return _with_sniped_plate_limit(result, panel, config, shared) if sniped and result.valid else result


def _with_sniped_plate_limit(
    result: S3Result, panel: S3PanelInput, config: S3SolverConfig, shared: Mapping[str, Any]
) -> S3Result:
    """Return the result of a sniped panel with the capacity of its plate as a further limit.

    The load path of the panel gives the plate field the mean stress of the
    section.  In a sniped panel the plate carries more, at the frame and over
    the whole span (:func:`_sniped_plate_stress`), and a slender plate buckles
    under it.  A panel for which the limit cannot be found is refused.

    This check has the applied transverse and shear stress, also with the
    convention "puls": it has the axial stress that the plate really carries,
    and the factor total area / plate area has no mechanical derivation
    (:func:`_ultimate_load_panel`).
    """

    loaded, section, column_force, modes = shared["sniped"]
    before = 1.0 / max(float(result.ultimate_usage_factor), EPS)
    plate = _SnipedPlate(loaded, section, modes, column_force, config)
    capacity = _sniped_plate_capacity(plate, before, shared["runtime"])
    if capacity is None or not 0.0 < capacity < math.inf:
        return _attach_reliability(
            _invalid_result("non-convergence", {"stage": "sniped-plate", "load_factor": before}),
            panel,
            config,
            "S3",
            solve_s3_panel,
            [],
        )
    governs = capacity < before
    diagnostics = {
        **result.diagnostics,
        "sniped_plate": {
            "governs": governs,
            "capacity_factor": capacity if governs else None,
            "axial_stress": plate.stress(capacity),
            "elastic_factor": plate.loaded(capacity)[3] if config.include_solver_diagnostics else None,
            "bar_area": plate.bar_area,
            "transfer": plate.transfer,
        },
    }
    if governs:
        diagnostics, buckling_capacity = _sniped_plate_diagnostics(diagnostics, plate, capacity)
        result = replace(
            result,
            ultimate_usage_factor=1.0 / capacity,
            buckling_usage_factor=1.0 / max(buckling_capacity, EPS),
        )
    result = replace(result, diagnostics=diagnostics)
    if not governs and not config.check_mode_convergence:
        return result
    return _attach_reliability(result, panel, config, "S3", solve_s3_panel, [])


def _sniped_plate_diagnostics(
    diagnostics: Mapping[str, Any], plate: _SnipedPlate, capacity: float
) -> tuple[dict[str, Any], float]:
    """Return the diagnostics of a sniped panel that its plate limits, and the capacity of the buckling strength.

    What belongs to the load path of the stiffened panel, which the plate ends
    earlier, moves to ``stiffened_panel_path``.  The reasons for a lower
    confidence are those of the panel and of this limit.
    """

    config, limit = plate.config, plate.limit
    kind, preload = plate.failure
    names = (
        "collapse_state",
        "capacity_factor",
        "raw_capacity_factor",
        "yield_capacity_factor",
        "final_yield_utilization",
        "continuation",
        "continuation_stability_loss",
        "confidence_downgrades",
    )
    pressure_dominated = _pressure_dominated_yield_limit(plate.panel, {"max": preload}, {}, config)
    strength = dict(diagnostics["buckling_strength"])
    limits = dict(strength["component_capacity_factors"])
    excluded = dict(strength["excluded_component_capacity_factors"])
    limits.pop("ultimate_capacity", None)
    excluded.pop("ultimate_capacity", None)
    included = config.include_pressure_dominated_yield_in_buckling_strength or not pressure_dominated
    if included or not limits:
        limits = {"ultimate_capacity": capacity, **limits}
    if not included:
        excluded["ultimate_capacity"] = "pressure-dominated-fixed-preload-yield"
    control, value = min(limits.items(), key=lambda item: float(item[1]))
    strength.update(
        component_capacity_factors=limits,
        excluded_component_capacity_factors=excluded,
        controlling_limit=control,
        capacity_factor=value,
        usage_factor=1.0 / max(value, EPS),
        ultimate_usage_factor=1.0 / capacity,
        raw_ultimate_usage_factor=1.0 / capacity,
        raw_ultimate_capacity_factor=capacity,
        reported_ultimate_capacity_factor=capacity,
        pressure_dominated_yield_limit=pressure_dominated,
        ultimate_included=included,
        notes=strength["notes"] if not included else [],
    )
    downgrades = _slender_plate_downgrades(plate.panel)
    cap = strength["global_column_elastic_cap"]
    if cap is not None:
        strength["global_column_elastic_cap"] = cap = {**cap, "applied": False}
        if capacity >= GLOBAL_CAP_PROXIMITY * float(cap["factor"]):
            downgrades.append("ultimate-close-to-global-column-elastic-factor")
    if kind == "stability":
        downgrades.append("continuation-lost-stability")
    changed = {
        "collapse_state": "sniped-plate",
        "capacity_factor": capacity,
        "raw_capacity_factor": capacity,
        "yield_capacity_factor": capacity,
        "final_yield_utilization": {
            "max": limit if kind == "yield" else None,
            "plate": limit if kind == "yield" else None,
            "stiffener": None,
            "stiffener_induced": None,
            "plate_induced": None,
        },
        "continuation": {"end": kind},
        "continuation_stability_loss": None,
        "global_column_elastic_cap": cap,
        "buckling_strength": strength,
        "confidence_downgrades": downgrades,
    }
    return {
        **diagnostics,
        **{name: item for name, item in changed.items() if name in diagnostics},
        "stiffened_panel_path": {name: diagnostics[name] for name in names if name in diagnostics},
    }, value


def _solve_s3_path(
    panel: S3PanelInput,
    config: S3SolverConfig,
    shared: dict[str, Any],
    imperfection: np.ndarray | None,
    stop: float | None,
) -> S3Result | None:
    """Follow the S3 load path for one local plate imperfection.

    Without ``imperfection`` the first candidate is solved and all of them are
    stored in ``shared``, with what does not depend on them.  None when the
    path passes the load factor ``stop`` without failure.
    """

    validation_reasons = collect_s3_validation_reasons(panel, config)
    validation_error = validation_reasons[0] if validation_reasons else None
    if validation_error is not None:
        return _attach_reliability(
            _invalid_result(validation_error),
            panel,
            config,
            "S3",
            solve_s3_panel,
            validation_reasons,
        )

    if not _has_variable_load(panel):
        return _attach_reliability(
            _invalid_result("zero-variable-load"),
            panel,
            config,
            "S3",
            solve_s3_panel,
            ["zero-variable-load"],
        )

    section = build_section_properties(panel)
    applied_panel = panel
    panel, inplane_stress_factor = _ultimate_load_panel(panel, section, config)
    stiffener_section, effective_width = build_effective_stiffener_section(panel, config)
    if imperfection is None:
        bare = build_ritz_modes(panel, section, config, plate_imperfection=())
        shared["runtime"] = _build_ritz_runtime(panel, bare, config)
        shared["candidates"] = _plate_imperfection_shapes(
            panel, bare, "local", config.plate_imperfection_breadth_fraction * panel.width
        )
        imperfection = shared["candidates"][0]
    runtime = _runtime_with_plate_imperfection(shared["runtime"], imperfection)
    modes = runtime.modes
    amplitudes = [0.0 for _ in modes]
    amplitudes, pressure_converged, pressure_iterations = _solve_stable_equilibrium(
        panel,
        modes,
        0.0,
        amplitudes,
        config,
        runtime,
    )
    if not pressure_converged:
        return _attach_reliability(
            _invalid_result(
                "non-convergence",
                {
                    "stage": "pressure-preload",
                    "iterations": pressure_iterations,
                },
            ),
            applied_panel,
            config,
            "S3",
            solve_s3_panel,
            validation_reasons,
        )

    pressure_yield = yield_utilization(
        panel,
        section,
        stiffener_section,
        modes,
        amplitudes,
        0.0,
        config,
        runtime=runtime,
    )
    pressure_preload_response = {
        "iterations": pressure_iterations,
        "amplitudes": _mode_amplitude_summary(modes, amplitudes),
        "yield_utilization": pressure_yield,
        "controlling_yield_branch": max(
            ("plate", "stiffener_induced", "plate_induced"),
            key=lambda branch: float(pressure_yield[branch]),
        ),
        "pressure_mode_model": {
            "separate_symmetric_pressure_modes": config.use_separate_s3_pressure_modes,
            "pressure_family": (
                "global-pressure"
                if config.use_separate_s3_pressure_modes
                else "global"
            ),
            "pressure_mode_stiffness_factor": (
                config.s3_pressure_mode_stiffness_factor
                if config.use_separate_s3_pressure_modes
                else 1.0
            ),
            "manual_basis": (
                "S3 user manual separates symmetric/clamped pressure modes from "
                "asymmetric simply supported buckling modes"
            ),
        },
    }
    pressure_limits = s3_pressure_capacity_limits(panel, section)
    pressure_preload_response["pressure_capacity_limits"] = pressure_limits
    if (
        not panel.pressure <= pressure_limits["minimum"]
        or not pressure_yield["max"] < config.pressure_yield_limit
    ):
        return _attach_reliability(
            _invalid_result(
                "pressure",
                {
                    "stage": "pressure-preload",
                    "yield_utilization": pressure_yield,
                    "pressure_capacity_limits": pressure_limits,
                    "pressure_preload_response": pressure_preload_response,
                    "pressure_iterations": pressure_iterations,
                },
            ),
            applied_panel,
            config,
            "S3",
            solve_s3_panel,
            validation_reasons,
        )

    if "buckling" not in shared:
        shared["buckling"] = elastic_buckling_factors(panel, section, modes, config, stiffener_section)
        shared["applied_buckling"] = (
            shared["buckling"]
            if panel is applied_panel
            else elastic_buckling_factors(
                applied_panel,
                section,
                build_ritz_modes(applied_panel, section, config, plate_imperfection=imperfection),
                config,
                stiffener_section,
            )
        )
    buckling, applied_buckling = shared["buckling"], shared["applied_buckling"]
    buckling_factor = applied_buckling["critical_factor"]
    if _is_undetermined(buckling) or _is_undetermined(applied_buckling):
        return _attach_reliability(
            _invalid_result("undetermined-buckling-factor", {"buckling": buckling}),
            applied_panel,
            config,
            "S3",
            solve_s3_panel,
            validation_reasons,
        )
    elastic_buckling_usage = None if buckling_factor is None else 1.0 / max(buckling_factor, EPS)
    column_family = buckling["modeled_failure_families"].get("global-stiffener-cutoff", {})
    column_factor = _optional_float(column_family.get("critical_factor"))
    if column_factor is None:
        column_factor = buckling["stiffener_column_factor"]
    global_family = buckling["modeled_failure_families"].get("global-stiffened-strip", {})
    global_elastic_cutoff_factor = _optional_float(global_family.get("critical_factor"))
    panel_shear_family = buckling["modeled_failure_families"].get(GLOBAL_PANEL_SHEAR_FAILURE_FAMILY, {})
    panel_shear_factor = _optional_float(panel_shear_family.get("critical_factor"))
    # The Perry lateral-deformation amplification uses the governing global
    # eigenvalue: the minimum of the orthotropic strip mode, the wide-panel
    # (column-limit) candidate and the overall shear candidate.
    governing_global_factor = min(
        (
            value
            for value in (global_elastic_cutoff_factor, column_factor, panel_shear_factor)
            if value is not None
        ),
        default=None,
    )
    # The bow and the eccentricity of a sniped stiffener are amplified by the
    # axial force alone.
    column_force = (
        _sniped_column_force(
            panel,
            section,
            stiffener_section,
            _optional_float(buckling["elastic_global_coupling"]["local_reference_factor"]),
        )
        if config.include_lateral_deformation_in_ultimate_yield
        else math.inf
    )
    if panel.stiffener_boundary == "Sniped":
        shared["sniped"] = (panel, section, column_force, shared["runtime"].modes)
        if panel is not applied_panel:
            # The check of the plate alone has the applied stresses, see _with_sniped_plate_limit.
            shared["sniped"] = (
                applied_panel,
                section,
                _sniped_column_force(
                    applied_panel,
                    section,
                    stiffener_section,
                    _optional_float(applied_buckling["elastic_global_coupling"]["local_reference_factor"]),
                )
                if math.isfinite(column_force)
                else column_force,
                build_ritz_modes(applied_panel, section, config, plate_imperfection=()),
            )
    s3_major_yield_limit = _s3_major_yield_utilization_limit(config)
    path_reference = _path_reference(
        panel, _optional_float(buckling["elastic_global_coupling"]["local_reference_factor"]), config
    )

    ultimate_yield_global_factor = (
        governing_global_factor if config.include_lateral_deformation_in_ultimate_yield else None
    )

    def utilization(state: Sequence[float], load: float) -> dict[str, Any]:
        return yield_utilization(
            panel,
            section,
            stiffener_section,
            modes,
            state,
            load,
            config,
            ultimate_yield_global_factor,
            runtime,
            column_force,
        )

    local_factors = [
        mode.linear_stiffness / mode.geometric_stiffness
        for mode in modes
        if mode.family == "local" and mode.geometric_stiffness > 0.0
    ]
    path = _LoadPath(
        runtime,
        config,
        _global_longitudinal_stiffness(panel, section, config, modes),
        min(local_factors) if local_factors else None,
    )
    followed = _follow_load_path(
        path,
        amplitudes,
        pressure_yield["max"],
        lambda state, load: float(utilization(state, load)["max"]),
        s3_major_yield_limit,
        path_reference,
        stop,
    )
    if followed.kind == "passed":
        return None
    amplitudes = followed.amplitudes.tolist()
    continuation = _continuation_summary(followed, config)
    if followed.kind == "non-convergence":
        return _attach_reliability(
            _invalid_result(
                "non-convergence",
                {
                    "stage": "in-plane-continuation",
                    "load_factor": followed.load,
                    "buckling": buckling,
                    "continuation": continuation,
                },
            ),
            applied_panel,
            config,
            "S3",
            solve_s3_panel,
            validation_reasons,
        )
    final_yield = utilization(amplitudes, followed.load) if followed.load > 0.0 else pressure_yield
    local_global_coupling = local_global_stiffness_scale(panel, modes, amplitudes, followed.load, config)
    stability_loss = followed.stability
    collapse_state = "major-yield"
    if stability_loss is not None:
        collapse_state = (
            "global-stability-loss" if stability_loss["global_share"] >= 0.5 else "local-stability-loss"
        )
    ultimate_capacity_factor = yield_capacity_factor = (
        None if followed.kind == "range" else followed.load
    )
    if ultimate_capacity_factor is None or not EPS < ultimate_capacity_factor < math.inf:
        return _attach_reliability(
            _invalid_result(
                "no-collapse-within-load-range",
                {
                    "max_load_factor": path_reference["load_range"],
                    "buckling": buckling,
                    "yield_utilization": final_yield,
                },
            ),
            applied_panel,
            config,
            "S3",
            solve_s3_panel,
            validation_reasons,
        )

    # Raw first-yield / collapse capacity of the continuation, before any cap.
    raw_ultimate_capacity_factor = ultimate_capacity_factor
    confidence_downgrades = _slender_plate_downgrades(panel)
    global_column_cap = _global_column_elastic_cap(buckling)
    if global_column_cap is not None:
        cap_factor = float(global_column_cap["factor"])
        global_column_cap["applied"] = ultimate_capacity_factor > cap_factor + EPS
        if global_column_cap["applied"]:
            # Column-type global buckling has no post-buckling reserve: the
            # load path cannot pass the global elastic factor.  A larger
            # continuation capacity means the load steps passed the global
            # instability and converged on an unstable branch.
            ultimate_capacity_factor = cap_factor
            collapse_state = "global-column-elastic-cap"
            confidence_downgrades.append("ultimate-capped-at-global-column-elastic-factor")
        elif ultimate_capacity_factor >= GLOBAL_CAP_PROXIMITY * cap_factor:
            confidence_downgrades.append("ultimate-close-to-global-column-elastic-factor")
    if stability_loss is not None:
        confidence_downgrades.append("continuation-lost-stability")
    plate_under_pressure = None
    if panel.stiffener_boundary == "Cont" and panel.pressure > 0.0:
        plate_factor = s3_major_yield_limit * _plate_factor_under_pressure(panel)
        # Only without any in-plane stress there is no limit, and such a panel has no load factor.
        if not 0.0 < plate_factor < math.inf:
            return _attach_reliability(
                _invalid_result("non-convergence", {"stage": "plate-under-pressure"}),
                applied_panel,
                config,
                "S3",
                solve_s3_panel,
                validation_reasons,
            )
        plate_under_pressure = {"factor": plate_factor, "applied": plate_factor < ultimate_capacity_factor}
        if plate_under_pressure["applied"]:
            # The moments of the stiffener do not show whether the pressure reaches it.
            ultimate_capacity_factor = plate_factor
            collapse_state = "plate-under-pressure"

    pressure_dominated_yield = _pressure_dominated_yield_limit(
        panel,
        pressure_yield,
        final_yield,
        config,
    )
    include_ultimate_in_buckling_strength = (
        config.include_pressure_dominated_yield_in_buckling_strength
        or not pressure_dominated_yield
    )
    buckling_strength_limits = {}
    excluded_buckling_strength_limits = {}
    if include_ultimate_in_buckling_strength:
        buckling_strength_limits["ultimate_capacity"] = ultimate_capacity_factor
    else:
        excluded_buckling_strength_limits[
            "ultimate_capacity"
        ] = "pressure-dominated-fixed-preload-yield"
    if buckling_factor is not None:
        buckling_strength_limits["elastic_buckling_envelope"] = buckling_factor
    if not buckling_strength_limits:
        buckling_strength_limits["ultimate_capacity"] = ultimate_capacity_factor
    buckling_strength_control, buckling_strength_capacity_factor = min(
        buckling_strength_limits.items(),
        key=lambda item: float(item[1]),
    )
    # The reported ultimate capacity is the continuation capacity (capped at
    # the global column elastic factor above); it is never lifted to the
    # elastic buckling-strength envelope.  A pressure-dominated first yield
    # still leaves the buckling-strength envelope, but it can no longer lower
    # the ultimate usage factor.
    reported_ultimate_capacity_factor = ultimate_capacity_factor
    ultimate_notes: list[str] = []
    if pressure_dominated_yield and not include_ultimate_in_buckling_strength:
        ultimate_notes.append(
            "pressure-dominated first yield is excluded from the buckling-strength envelope; "
            "the ultimate usage factor is the first-yield/collapse capacity and is not lifted "
            "to the elastic buckling factor"
        )
    buckling_strength = {
        "capacity_factor": buckling_strength_capacity_factor,
        "usage_factor": 1.0 / max(buckling_strength_capacity_factor, EPS),
        "controlling_limit": buckling_strength_control,
        "component_capacity_factors": buckling_strength_limits,
        "excluded_component_capacity_factors": excluded_buckling_strength_limits,
        "elastic_usage_factor": elastic_buckling_usage,
        "ultimate_usage_factor": 1.0 / max(reported_ultimate_capacity_factor, EPS),
        "raw_ultimate_usage_factor": 1.0 / max(raw_ultimate_capacity_factor, EPS),
        "raw_ultimate_capacity_factor": raw_ultimate_capacity_factor,
        "reported_ultimate_capacity_factor": reported_ultimate_capacity_factor,
        "ultimate_lifted_to_buckling_strength": False,
        "global_column_elastic_cap": global_column_cap,
        "pressure_dominated_yield_limit": pressure_dominated_yield,
        "ultimate_included": include_ultimate_in_buckling_strength,
        "notes": ultimate_notes,
    }
    sniped_convention = None
    notes = _notes()
    if panel.stiffener_boundary == "Sniped":
        sniped_convention = {
            "convention": config.sniped_stress_convention,
            "ultimate_transverse_and_shear_stress_factor": inplane_stress_factor,
        }
        notes.append(
            "sniped stiffener, PULS convention: transverse and shear stress are multiplied by total area / "
            f"plate area = {inplane_stress_factor:.4g} in the ultimate capacity (no mechanical derivation), "
            "but not in the check of the plate between the stiffeners"
            if config.sniped_stress_convention == "puls"
            else "sniped stiffener, mechanical convention: transverse and shear stress as applied"
        )
    diagnostics = {
        "collapse_state": collapse_state,
        "capacity_factor": reported_ultimate_capacity_factor,
        "raw_capacity_factor": raw_ultimate_capacity_factor,
        "yield_capacity_factor": yield_capacity_factor,
        "governing_global_factor": governing_global_factor,
        "sniped_column_force": column_force,
        "sniped_stress_convention": sniped_convention,
        "plate_imperfection": _imperfection_summary(modes, imperfection, shared["candidates"]),
        "s3_major_yield_utilization_limit": s3_major_yield_limit,
        "s3_major_yield_reserve_factor": config.s3_major_yield_reserve_factor,
        "ultimate_yield_includes_lateral_deformation": (
            config.include_lateral_deformation_in_ultimate_yield
        ),
        "global_elastic_cutoff_factor": global_elastic_cutoff_factor,
        "global_column_elastic_cap": global_column_cap,
        "plate_under_pressure": plate_under_pressure,
        "continuation_stability_loss": stability_loss,
        "buckling": applied_buckling,
        "pressure_preload_yield_utilization": pressure_yield,
        "pressure_preload_response": pressure_preload_response,
        "final_yield_utilization": final_yield,
        "pressure_preload_iterations": pressure_iterations,
        "mode_count": len(modes),
        "ritz_basis": _ritz_basis_summary(panel, config),
        "section": asdict(section),
        "stiffener_section": asdict(stiffener_section),
        "effective_stiffener_plate_width": effective_width,
        "load_components": normalized_load_components(applied_panel),
        "support_model": SUPPORTED_IN_PLANE_SUPPORTS[panel.in_plane_support],
        "support_notes": _support_model_notes(panel),
        "local_global_coupling": local_global_coupling,
        "continuation_geometric_coupling": runtime.geometric_coupling,
        "continuation": continuation,
        "buckling_strength": buckling_strength,
        "confidence_downgrades": confidence_downgrades,
    } if config.include_solver_diagnostics else {
        "collapse_state": collapse_state,
        "capacity_factor": reported_ultimate_capacity_factor,
        "raw_capacity_factor": raw_ultimate_capacity_factor,
        "yield_capacity_factor": yield_capacity_factor,
        "governing_global_factor": governing_global_factor,
        "sniped_column_force": column_force,
        "sniped_stress_convention": sniped_convention,
        "plate_imperfection": _imperfection_summary(modes, imperfection, shared["candidates"]),
        "global_elastic_cutoff_factor": global_elastic_cutoff_factor,
        "global_column_elastic_cap": global_column_cap,
        "plate_under_pressure": plate_under_pressure,
        "continuation_stability_loss": stability_loss,
        "pressure_preload_iterations": pressure_iterations,
        "mode_count": len(modes),
        "support_notes": _support_model_notes(panel),
        "continuation": continuation,
        "buckling_strength": buckling_strength,
        "confidence_downgrades": confidence_downgrades,
    }
    return _attach_reliability(
        S3Result(
            buckling_usage_factor=buckling_strength["usage_factor"],
            ultimate_usage_factor=buckling_strength["ultimate_usage_factor"],
            elastic_buckling_usage_factor=elastic_buckling_usage,
            valid=True,
            invalid_reason=None,
            diagnostics=diagnostics,
            covered_domain_notes=notes,
        ),
        applied_panel,
        config,
        "S3",
        solve_s3_panel,
        validation_reasons,
    )


def _imperfection_summary(
    modes: Sequence[RitzMode], imperfection: np.ndarray, candidates: Sequence[np.ndarray]
) -> dict[str, Any]:
    largest = int(np.argmax(np.abs(imperfection)))
    return {
        "candidates": len(candidates),
        "index": next(index for index, item in enumerate(candidates) if item is imperfection),
        "largest_mode": modes[largest].label,
        "largest_amplitude": float(imperfection[largest]),
    }


def _governing_imperfection(solve: Any, shared: Mapping[str, Any]) -> S3Result:
    """Solve all plate imperfections and return the result with the lowest capacity.

    ``solve(imperfection, stop)`` follows one load path, for a further
    candidate only up to the lowest capacity so far.  When one candidate
    cannot be solved, the panel is refused.
    """

    governing = solve(None, None)
    if not governing.valid:
        return governing
    for imperfection in shared["candidates"][1:]:
        result = solve(imperfection, 1.0 / max(float(governing.ultimate_usage_factor), EPS))
        if result is None:
            continue
        if not result.valid:
            return result
        if result.ultimate_usage_factor > governing.ultimate_usage_factor:
            governing = result
    return governing


def _global_longitudinal_stiffness(
    panel: S3PanelInput,
    section: S3SectionProperties,
    config: S3SolverConfig,
    modes: Sequence[RitzMode],
) -> np.ndarray:
    """Return the part of the linear stiffness that is proportional to the global D11."""

    d11 = build_orthotropic_stiffness(panel, section, "global", config).d11
    area = panel.length * panel.width
    shares = {
        "global": 0.25,
        "global-pressure": 0.25 * max(config.s3_pressure_mode_stiffness_factor, EPS),
        "global-cylindrical": 0.5,
    }
    return np.asarray([shares.get(mode.family, 0.0) * area * d11 * mode.kx**4 for mode in modes])


def solve_u3_panel(panel: U3PanelInput, config: S3SolverConfig | None = None) -> S3Result:
    """Solve the reduced U3 load path and return usage-factor diagnostics.

    The plate imperfection gets the critical shape and sign that give the
    lowest capacity (:func:`_plate_imperfection_shapes`).
    """

    config = config or S3SolverConfig()
    shared: dict[str, Any] = {}
    try:
        return _governing_imperfection(
            lambda imperfection, stop: _solve_u3_path(panel, config, shared, imperfection, stop), shared
        )
    except _NoEnergyFactor:
        refused = _invalid_u3_result("non-convergence", {"stage": "membrane-energy"})
        return _attach_reliability(refused, panel, config, "U3", solve_u3_panel, [])


def _solve_u3_path(
    panel: U3PanelInput,
    config: S3SolverConfig,
    shared: dict[str, Any],
    imperfection: np.ndarray | None,
    stop: float | None,
) -> S3Result | None:
    """Follow the U3 load path for one plate imperfection, see :func:`_solve_s3_path`."""

    validation_reasons = collect_u3_validation_reasons(panel, config)
    validation_error = validation_reasons[0] if validation_reasons else None
    if validation_error is not None:
        return _attach_reliability(
            _invalid_u3_result(validation_error),
            panel,
            config,
            "U3",
            solve_u3_panel,
            validation_reasons,
        )

    if not _has_variable_load(panel):
        return _attach_reliability(
            _invalid_u3_result("zero-variable-load"),
            panel,
            config,
            "U3",
            solve_u3_panel,
            ["zero-variable-load"],
        )

    if imperfection is None:
        bare = build_u3_ritz_modes(panel, config, ())
        shared["runtime"] = _build_ritz_runtime(panel, bare, config)
        shared["candidates"] = _plate_imperfection_shapes(
            panel,
            bare,
            "plate",
            config.plate_imperfection_breadth_fraction * min(panel.length, panel.width),
            SHARES_BETWEEN,
        )
        imperfection = shared["candidates"][0]
    runtime = _runtime_with_plate_imperfection(shared["runtime"], imperfection)
    modes = runtime.modes
    amplitudes = [0.0 for _ in modes]
    amplitudes, pressure_converged, pressure_iterations = _solve_stable_equilibrium(
        panel,
        modes,
        0.0,
        amplitudes,
        config,
        runtime,
    )
    if not pressure_converged:
        return _attach_reliability(
            _invalid_u3_result(
                "non-convergence",
                {
                    "stage": "pressure-preload",
                    "iterations": pressure_iterations,
                },
            ),
            panel,
            config,
            "U3",
            solve_u3_panel,
            validation_reasons,
        )

    pressure_yield = u3_yield_utilization(panel, modes, amplitudes, 0.0, config, runtime)
    pressure_preload_response = {
        "iterations": pressure_iterations,
        "amplitudes": _mode_amplitude_summary(modes, amplitudes),
        "yield_utilization": pressure_yield,
        "controlling_yield_branch": "plate",
    }
    pressure_limits = u3_pressure_capacity_limit(panel)
    pressure_preload_response["pressure_capacity_limits"] = pressure_limits
    if (
        not panel.pressure <= pressure_limits["minimum"]
        or not pressure_yield["max"] < config.pressure_yield_limit
    ):
        return _attach_reliability(
            _invalid_u3_result(
                "pressure",
                {
                    "stage": "pressure-preload",
                    "yield_utilization": pressure_yield,
                    "pressure_capacity_limits": pressure_limits,
                    "pressure_preload_response": pressure_preload_response,
                    "pressure_iterations": pressure_iterations,
                },
            ),
            panel,
            config,
            "U3",
            solve_u3_panel,
            validation_reasons,
        )

    if "buckling" not in shared:
        shared["buckling"] = elastic_u3_buckling_factors(panel, modes, config)
    buckling = shared["buckling"]
    buckling_factor = buckling["critical_factor"]
    if _is_undetermined(shared["buckling"]):
        return _attach_reliability(
            _invalid_u3_result("undetermined-buckling-factor", {"buckling": buckling}),
            panel,
            config,
            "U3",
            solve_u3_panel,
            validation_reasons,
        )
    path_reference = _path_reference(panel, _optional_float(buckling_factor), config)
    elastic_buckling_usage = None if buckling_factor is None else 1.0 / max(buckling_factor, EPS)

    def next_form(state: np.ndarray, load: float) -> list[float] | None:
        found, stable, _ = _solve_stable_equilibrium(panel, modes, load, state.tolist(), config, runtime)
        return found if stable else None

    followed = _follow_load_path(
        _LoadPath(runtime, config),
        amplitudes,
        pressure_yield["max"],
        lambda state, load: float(u3_yield_utilization(panel, modes, state, load, config, runtime)["max"]),
        config.yield_utilization_limit,
        path_reference,
        stop,
        next_form,
    )
    if followed.kind == "passed":
        return None
    amplitudes = followed.amplitudes.tolist()
    continuation = _continuation_summary(followed, config)
    if followed.kind == "non-convergence":
        return _attach_reliability(
            _invalid_u3_result(
                "non-convergence",
                {
                    "stage": "in-plane-continuation",
                    "load_factor": followed.load,
                    "buckling": buckling,
                    "continuation": continuation,
                },
            ),
            panel,
            config,
            "U3",
            solve_u3_panel,
            validation_reasons,
        )
    final_yield = (
        u3_yield_utilization(panel, modes, amplitudes, followed.load, config, runtime)
        if followed.load > 0.0
        else pressure_yield
    )
    stability_loss = followed.stability
    collapse_state = "first-yield" if stability_loss is None else "local-stability-loss"
    yield_capacity_factor = None if followed.kind == "range" else followed.load
    if yield_capacity_factor is None or not EPS < yield_capacity_factor < math.inf:
        return _attach_reliability(
            _invalid_u3_result(
                "no-collapse-within-load-range",
                {
                    "max_load_factor": path_reference["load_range"],
                    "buckling": buckling,
                    "yield_utilization": final_yield,
                },
            ),
            panel,
            config,
            "U3",
            solve_u3_panel,
            validation_reasons,
        )

    buckling_strength_limits = {"ultimate_capacity": yield_capacity_factor}
    if buckling_factor is not None:
        buckling_strength_limits["elastic_buckling_envelope"] = buckling_factor
    buckling_strength_control, buckling_strength_capacity_factor = min(
        buckling_strength_limits.items(),
        key=lambda item: float(item[1]),
    )
    raw_ultimate_capacity_factor = yield_capacity_factor
    confidence_downgrades = _slender_plate_downgrades(panel)
    if stability_loss is not None:
        confidence_downgrades.append("continuation-lost-stability")
    # Never lifted to the elastic envelope (the reported ultimate capacity is
    # the first-yield capacity).
    reported_ultimate_capacity_factor = raw_ultimate_capacity_factor
    ultimate_lifted_to_buckling_strength = False
    buckling_strength = {
        "capacity_factor": buckling_strength_capacity_factor,
        "usage_factor": 1.0 / max(buckling_strength_capacity_factor, EPS),
        "controlling_limit": buckling_strength_control,
        "component_capacity_factors": buckling_strength_limits,
        "excluded_component_capacity_factors": {},
        "elastic_usage_factor": elastic_buckling_usage,
        "ultimate_usage_factor": 1.0 / max(reported_ultimate_capacity_factor, EPS),
        "raw_ultimate_usage_factor": 1.0 / max(raw_ultimate_capacity_factor, EPS),
        "raw_ultimate_capacity_factor": raw_ultimate_capacity_factor,
        "reported_ultimate_capacity_factor": reported_ultimate_capacity_factor,
        "ultimate_lifted_to_buckling_strength": ultimate_lifted_to_buckling_strength,
        "pressure_dominated_yield_limit": False,
        "ultimate_included": True,
    }
    diagnostics = {
        "panel_family": "U3",
        "collapse_state": collapse_state,
        "continuation_stability_loss": stability_loss,
        "changes_of_buckled_form": list(followed.changes),
        "plate_imperfection": _imperfection_summary(modes, imperfection, shared["candidates"]),
        "capacity_factor": reported_ultimate_capacity_factor,
        "raw_capacity_factor": raw_ultimate_capacity_factor,
        "yield_capacity_factor": yield_capacity_factor,
        "buckling": buckling,
        "pressure_preload_yield_utilization": pressure_yield,
        "pressure_preload_response": pressure_preload_response,
        "final_yield_utilization": final_yield,
        "pressure_preload_iterations": pressure_iterations,
        "mode_count": len(modes),
        "ritz_basis": _ritz_basis_summary(panel, config),
        "load_components": normalized_load_components(panel),
        "support_model": SUPPORTED_IN_PLANE_SUPPORTS[panel.in_plane_support],
        "rotational_support": {
            "x_edges": panel.rotational_support_1,
            "y_edges": panel.rotational_support_2,
        },
        "support_notes": _support_model_notes(panel),
        "continuation_geometric_coupling": runtime.geometric_coupling,
        "continuation": continuation,
        "buckling_strength": buckling_strength,
        "confidence_downgrades": confidence_downgrades,
    } if config.include_solver_diagnostics else {
        "panel_family": "U3",
        "collapse_state": collapse_state,
        "continuation_stability_loss": stability_loss,
        "changes_of_buckled_form": list(followed.changes),
        "plate_imperfection": _imperfection_summary(modes, imperfection, shared["candidates"]),
        "capacity_factor": reported_ultimate_capacity_factor,
        "raw_capacity_factor": raw_ultimate_capacity_factor,
        "yield_capacity_factor": yield_capacity_factor,
        "pressure_preload_iterations": pressure_iterations,
        "mode_count": len(modes),
        "support_notes": _support_model_notes(panel),
        "continuation": continuation,
        "buckling_strength": buckling_strength,
        "confidence_downgrades": confidence_downgrades,
    }
    return _attach_reliability(
        S3Result(
            buckling_usage_factor=buckling_strength["usage_factor"],
            ultimate_usage_factor=buckling_strength["ultimate_usage_factor"],
            elastic_buckling_usage_factor=elastic_buckling_usage,
            valid=True,
            invalid_reason=None,
            diagnostics=diagnostics,
            covered_domain_notes=_u3_notes(),
        ),
        panel,
        config,
        "U3",
        solve_u3_panel,
        validation_reasons,
    )


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _absolute_distribution_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean_absolute_error": None,
            "median_absolute_error": None,
            "p95_absolute_error": None,
            "max_absolute_error": None,
        }
    absolute_values = [abs(value) for value in values]
    return {
        "count": len(absolute_values),
        "mean_absolute_error": statistics.fmean(absolute_values),
        "median_absolute_error": statistics.median(absolute_values),
        "p95_absolute_error": _percentile(absolute_values, 0.95),
        "max_absolute_error": max(absolute_values),
    }


def _error_summary(pairs: Sequence[tuple[float, float]]) -> dict[str, float | int | None]:
    if not pairs:
        return {
            "count": 0,
            "mean_absolute_error": None,
            "median_absolute_error": None,
            "p95_absolute_error": None,
            "mean_relative_error": None,
            "max_absolute_error": None,
        }
    absolute_errors = [abs(predicted - expected) for expected, predicted in pairs]
    relative_errors = [
        abs(predicted - expected) / max(abs(expected), EPS)
        for expected, predicted in pairs
    ]
    return {
        "count": len(pairs),
        "mean_absolute_error": statistics.fmean(absolute_errors),
        "median_absolute_error": statistics.median(absolute_errors),
        "p95_absolute_error": _percentile(absolute_errors, 0.95),
        "mean_relative_error": statistics.fmean(relative_errors),
        "max_absolute_error": max(absolute_errors),
    }


def _directional_error_summaries(
    pairs: Sequence[tuple[float, float]],
) -> tuple[dict[str, float | int | None], dict[str, float | int | None]]:
    """Return conservative and nonconservative usage-factor error summaries."""

    signed_errors = [predicted - expected for expected, predicted in pairs]
    conservative = [error for error in signed_errors if error >= 0.0]
    nonconservative = [error for error in signed_errors if error < 0.0]
    conservative_summary = _absolute_distribution_summary(conservative)
    nonconservative_summary = _absolute_distribution_summary(nonconservative)
    nonconservative_summary["p95_nonconservative_error"] = nonconservative_summary[
        "p95_absolute_error"
    ]
    return conservative_summary, nonconservative_summary


def _usage_region(usage_factor: float | None) -> str:
    if usage_factor is None:
        return "invalid-target"
    if usage_factor <= 0.87:
        return "<=0.87"
    if usage_factor <= 0.91:
        return "0.87..0.91"
    if usage_factor < 1.0:
        return "0.91..1.0"
    return ">=1.0"


def _dominant_failure_family_share_key(result: S3Result) -> str:
    if not result.valid:
        return f"invalid:{result.invalid_reason or 'unknown'}"
    modeled_families = result.diagnostics.get("buckling", {}).get("modeled_failure_families", {})
    if not modeled_families:
        return "none"
    family, summary = max(
        modeled_families.items(),
        key=lambda item: float(item[1].get("usage_share_percent", 0.0)),
    )
    share = float(summary.get("usage_share_percent", 0.0))
    if share >= 75.0:
        band = ">=75%"
    elif share >= 50.0:
        band = "50..75%"
    else:
        band = "<50%"
    return f"{family}:{band}"


def _web_local_coverage_key(result: S3Result) -> str:
    if not result.valid:
        return f"invalid:{result.invalid_reason or 'unknown'}"
    buckling = result.diagnostics.get("buckling", {})
    if buckling.get("critical_failure_family") != "web-local":
        return "not-critical"
    web_factor = buckling.get("stiffener_web_local") or {}
    return str(web_factor.get("coverage") or "unknown")


def _local_interaction_coverage_key(result: S3Result) -> str:
    if not result.valid:
        return f"invalid:{result.invalid_reason or 'unknown'}"
    buckling = result.diagnostics.get("buckling", {})
    if buckling.get("critical_failure_family") != "plate-web-local-interaction":
        return "not-critical"
    interaction = buckling.get("local_plate_web_interaction") or {}
    return str(interaction.get("coverage") or "unknown")


def _puls_manual_limit_key(result: S3Result) -> str:
    if not result.valid:
        return f"invalid:{result.invalid_reason or 'unknown'}"
    manual = (
        result.diagnostics
        .get("validation_domain", {})
        .get("puls_manual_reference", {})
    )
    failed = manual.get("failed") or []
    if not failed:
        return "within-manual-reference"
    return "+".join(str(item) for item in failed)


def _buckling_strength_control_key(result: S3Result) -> str:
    if not result.valid:
        return f"invalid:{result.invalid_reason or 'unknown'}"
    buckling_strength = result.diagnostics.get("buckling_strength") or {}
    return str(buckling_strength.get("controlling_limit") or "unknown")


@dataclass
class _Slice:
    rows: int = 0
    target_valid: int = 0
    predicted_valid: int = 0
    buckling_pairs: list[tuple[float, float]] = field(default_factory=list)
    ultimate_pairs: list[tuple[float, float]] = field(default_factory=list)

    def add(
        self,
        target_valid: bool,
        predicted_valid: bool,
        buckling_pair: tuple[float, float] | None,
        ultimate_pair: tuple[float, float] | None,
    ) -> None:
        self.rows += 1
        self.target_valid += int(target_valid)
        self.predicted_valid += int(predicted_valid)
        if buckling_pair is not None:
            self.buckling_pairs.append(buckling_pair)
        if ultimate_pair is not None:
            self.ultimate_pairs.append(ultimate_pair)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "target_valid": self.target_valid,
            "predicted_valid": self.predicted_valid,
            "buckling": _error_summary(self.buckling_pairs),
            "ultimate": _error_summary(self.ultimate_pairs),
        }


@dataclass
class _ResidualCluster:
    rows: int = 0
    target_valid: int = 0
    predicted_valid: int = 0
    buckling_signed_errors: list[float] = field(default_factory=list)
    ultimate_signed_errors: list[float] = field(default_factory=list)
    max_buckling_abs_error: float = 0.0
    max_buckling_row: int | None = None

    def add(
        self,
        target_valid: bool,
        predicted_valid: bool,
        row_index: int,
        buckling_pair: tuple[float, float] | None,
        ultimate_pair: tuple[float, float] | None,
    ) -> None:
        self.rows += 1
        self.target_valid += int(target_valid)
        self.predicted_valid += int(predicted_valid)
        if buckling_pair is not None:
            signed_error = buckling_pair[1] - buckling_pair[0]
            self.buckling_signed_errors.append(signed_error)
            absolute_error = abs(signed_error)
            if absolute_error >= self.max_buckling_abs_error:
                self.max_buckling_abs_error = absolute_error
                self.max_buckling_row = row_index
        if ultimate_pair is not None:
            self.ultimate_signed_errors.append(ultimate_pair[1] - ultimate_pair[0])

    def to_dict(self) -> dict[str, Any]:
        buckling_abs = [abs(value) for value in self.buckling_signed_errors]
        ultimate_abs = [abs(value) for value in self.ultimate_signed_errors]
        return {
            "rows": self.rows,
            "target_valid": self.target_valid,
            "predicted_valid": self.predicted_valid,
            "buckling_mae": statistics.fmean(buckling_abs) if buckling_abs else None,
            "buckling_bias": statistics.fmean(self.buckling_signed_errors)
            if self.buckling_signed_errors
            else None,
            "ultimate_mae": statistics.fmean(ultimate_abs) if ultimate_abs else None,
            "ultimate_bias": statistics.fmean(self.ultimate_signed_errors)
            if self.ultimate_signed_errors
            else None,
            "max_buckling_abs_error": self.max_buckling_abs_error if buckling_abs else None,
            "max_buckling_row": self.max_buckling_row,
        }


@dataclass
class BenchmarkReport:
    rows: int
    target_numeric_rows: int
    predicted_valid_rows: int
    validity_confusion: dict[str, int]
    invalid_reason_counts: dict[str, int]
    target_invalid_reason_counts: dict[str, int]
    buckling: dict[str, float | int | None]
    elastic_buckling: dict[str, float | int | None]
    ultimate: dict[str, float | int | None]
    slices: dict[str, dict[str, dict[str, Any]]]
    worst_buckling_rows: list[dict[str, Any]]
    title: str = "Reduced S3 benchmark report"
    passed: bool | None = None
    acceptance: dict[str, Any] = field(default_factory=dict)
    baseline: dict[str, Any] = field(default_factory=dict)
    uf_order_violations: int = 0
    confidence_counts: dict[str, int] = field(default_factory=dict)
    mode_convergence_summary: dict[str, Any] = field(default_factory=dict)
    sample_manifest: dict[str, Any] = field(default_factory=dict)
    conservative_error_summary: dict[str, Any] = field(default_factory=dict)
    nonconservative_error_summary: dict[str, Any] = field(default_factory=dict)
    residual_clusters: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            self.title,
            f"Rows: {self.rows}",
            f"Target numeric rows: {self.target_numeric_rows}",
            f"Predicted valid rows: {self.predicted_valid_rows}",
            f"Validity confusion: {self.validity_confusion}",
            f"Buckling Strength UF errors: {self.buckling}",
            f"Elastic buckling UF diagnostic errors: {self.elastic_buckling}",
            f"Ultimate UF errors: {self.ultimate}",
            f"Predicted invalid reasons: {self.invalid_reason_counts}",
            f"Target invalid reasons: {self.target_invalid_reason_counts}",
            f"UF order violations: {self.uf_order_violations}",
            f"Confidence counts: {self.confidence_counts}",
            f"Mode convergence summary: {self.mode_convergence_summary}",
            f"Conservative errors: {self.conservative_error_summary}",
            f"Nonconservative errors: {self.nonconservative_error_summary}",
        ]
        if self.passed is not None:
            lines.append(f"Acceptance passed: {self.passed}")
            lines.append(f"Acceptance: {self.acceptance}")
        for family, family_slices in self.slices.items():
            lines.append(f"{family} slices:")
            for key, summary in sorted(family_slices.items()):
                buckling = summary["buckling"]
                lines.append(
                    f"  {key}: rows={summary['rows']} target_valid={summary['target_valid']} "
                    f"predicted_valid={summary['predicted_valid']} "
                    f"buckling_mae={buckling['mean_absolute_error']}"
                )
        if self.worst_buckling_rows:
            lines.append("Worst buckling UF rows:")
            for row in self.worst_buckling_rows:
                lines.append(f"  {row}")
        return "\n".join(lines)


def _benchmark_rows(
    rows: Iterable[tuple[int, Mapping[str, Any]]],
    config: S3SolverConfig,
    input_mapper: Any = row_to_s3_input,
    solver: Any = solve_s3_panel,
    title: str = "Reduced S3 benchmark report",
    sample_manifest: Mapping[str, Any] | None = None,
    mode_convergence_sample_size: int | None = None,
) -> BenchmarkReport:
    buckling_pairs: list[tuple[float, float]] = []
    elastic_buckling_pairs: list[tuple[float, float]] = []
    ultimate_pairs: list[tuple[float, float]] = []
    worst_rows: list[dict[str, Any]] = []
    validity = {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0}
    invalid_reasons: dict[str, int] = {}
    target_invalid_reasons: dict[str, int] = {}
    confidence_counts: dict[str, int] = {}
    mode_convergence_drifts: list[float] = []
    mode_convergence_enabled = 0
    mode_convergence_low = 0
    uf_order_violations = 0
    residual_cluster_accumulators: dict[str, dict[str, _ResidualCluster]] = {
        "failure_family": {},
        "stiffener_type": {},
        "support": {},
        "pressure": {},
        "load_family": {},
        "puls_manual_reference": {},
        "combined": {},
    }
    slices: dict[str, dict[str, _Slice]] = {
        "support": {},
        "stiffener_type": {},
        "pressure": {},
        "usage_region": {},
        "predicted_failure_family": {},
        "dominant_failure_family_share": {},
        "web_local_coverage": {},
        "local_interaction_coverage": {},
        "puls_manual_reference": {},
        "buckling_strength_control": {},
    }
    row_count = 0
    target_numeric_rows = 0
    predicted_valid_rows = 0

    for row_index, row in rows:
        row_count += 1
        expected_buckling = _optional_float(row.get("Buckling Actual usage Factor inc NaN"))
        expected_ultimate = _optional_float(row.get("Ultimate Actual usage Factor inc NaN"))
        target_valid = expected_buckling is not None and expected_ultimate is not None
        target_numeric_rows += int(target_valid)

        row_config = config
        if (
            mode_convergence_sample_size is not None
            and config.check_mode_convergence
            and row_count > mode_convergence_sample_size
        ):
            row_config = replace(config, check_mode_convergence=False)

        try:
            result = solver(input_mapper(row), row_config)
        except (TypeError, ValueError) as exc:
            result = _invalid_result("csv-row-error", {"error": str(exc)})

        predicted_valid = (
            result.valid
            and result.buckling_usage_factor is not None
            and result.ultimate_usage_factor is not None
        )
        predicted_valid_rows += int(predicted_valid)
        confidence_counts[result.confidence] = confidence_counts.get(result.confidence, 0) + 1
        mode_convergence = result.diagnostics.get("mode_convergence", {})
        if mode_convergence.get("enabled"):
            mode_convergence_enabled += 1
            drift = _optional_float(mode_convergence.get("max_relative_drift"))
            if drift is not None:
                mode_convergence_drifts.append(drift)
                if drift > config.medium_confidence_drift_limit:
                    mode_convergence_low += 1
        if target_valid and predicted_valid:
            validity["true_positive"] += 1
        elif target_valid and not predicted_valid:
            validity["false_negative"] += 1
        elif not target_valid and predicted_valid:
            validity["false_positive"] += 1
        else:
            validity["true_negative"] += 1

        if not predicted_valid:
            reason = result.invalid_reason or "invalid-without-reason"
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
        if not target_valid:
            target_reason = str(row.get("output cl str buc", "") or "invalid-without-reason").strip()
            target_invalid_reasons[target_reason] = target_invalid_reasons.get(target_reason, 0) + 1

        buckling_pair = None
        ultimate_pair = None
        if target_valid and predicted_valid:
            buckling_pair = (expected_buckling, float(result.buckling_usage_factor))
            ultimate_pair = (expected_ultimate, float(result.ultimate_usage_factor))
            if ultimate_pair[1] > buckling_pair[1] + EPS:
                uf_order_violations += 1
            buckling_pairs.append(buckling_pair)
            if result.elastic_buckling_usage_factor is not None:
                elastic_buckling_pairs.append(
                    (expected_buckling, float(result.elastic_buckling_usage_factor))
                )
            ultimate_pairs.append(ultimate_pair)
            absolute_error = abs(buckling_pair[1] - buckling_pair[0])
            modeled_families = result.diagnostics["buckling"]["modeled_failure_families"]
            family_shares = {
                family: summary["usage_share_percent"]
                for family, summary in modeled_families.items()
            }
            worst_rows.append(
                {
                    "row_index": row_index,
                    "source": row.get("_source_file", ""),
                    "ship_line": row.get("_ship_line", ""),
                    "expected_buckling": buckling_pair[0],
                    "predicted_buckling": buckling_pair[1],
                    "absolute_error": absolute_error,
                    "support": row.get("In-plane support", ""),
                    "stiffener_type": row.get("Stiffener type", row.get("Panel family", "")),
                    "pressure": row.get("Pressure (fixed)", ""),
                    "predicted_failure_family": result.diagnostics["buckling"]["critical_failure_family"],
                    "failure_family_shares": family_shares,
                }
            )
            worst_rows.sort(key=lambda item: item["absolute_error"], reverse=True)
            del worst_rows[10:]

        failure_family = (
            result.diagnostics["buckling"]["critical_failure_family"]
            if predicted_valid
            else f"invalid:{result.invalid_reason or 'unknown'}"
        )
        pressure_key = "nonzero" if (_optional_float(row.get("Pressure (fixed)")) or 0.0) > 0.0 else "zero"
        load_family = (
            result.diagnostics.get("validation_domain", {}).get("load_family", "unknown")
            if result.valid
            else f"invalid:{result.invalid_reason or 'unknown'}"
        )
        cluster_keys = {
            "failure_family": failure_family,
            "stiffener_type": str(row.get("Stiffener type", row.get("Panel family", "")) or "missing"),
            "support": str(row.get("In-plane support", "") or "missing"),
            "pressure": pressure_key,
            "load_family": str(load_family),
            "puls_manual_reference": _puls_manual_limit_key(result),
            "combined": "|".join(
                (
                    failure_family,
                    str(row.get("Stiffener type", row.get("Panel family", "")) or "missing"),
                    str(row.get("In-plane support", "") or "missing"),
                    pressure_key,
                    str(load_family),
                )
            ),
        }
        for cluster_family, cluster_key in cluster_keys.items():
            residual_cluster_accumulators[cluster_family].setdefault(
                cluster_key,
                _ResidualCluster(),
            ).add(target_valid, predicted_valid, row_index, buckling_pair, ultimate_pair)

        keys = {
            "support": str(row.get("In-plane support", "") or "missing"),
            "stiffener_type": str(row.get("Stiffener type", row.get("Panel family", "")) or "missing"),
            "pressure": pressure_key,
            "usage_region": _usage_region(expected_buckling),
            "predicted_failure_family": (
                failure_family
            ),
            "dominant_failure_family_share": _dominant_failure_family_share_key(result),
            "web_local_coverage": _web_local_coverage_key(result),
            "local_interaction_coverage": _local_interaction_coverage_key(result),
            "puls_manual_reference": _puls_manual_limit_key(result),
            "buckling_strength_control": _buckling_strength_control_key(result),
        }
        for family, key in keys.items():
            slice_accumulator = slices[family].setdefault(key, _Slice())
            slice_accumulator.add(target_valid, predicted_valid, buckling_pair, ultimate_pair)

    conservative_buckling, nonconservative_buckling = _directional_error_summaries(buckling_pairs)
    conservative_ultimate, nonconservative_ultimate = _directional_error_summaries(ultimate_pairs)
    residual_clusters = {}
    for cluster_family, cluster_values in residual_cluster_accumulators.items():
        ordered = sorted(
            ((key, value.to_dict()) for key, value in cluster_values.items()),
            key=lambda item: (
                item[1]["buckling_mae"] is None,
                -(item[1]["buckling_mae"] or 0.0),
                item[0],
            ),
        )
        residual_clusters[cluster_family] = dict(ordered[:50])

    return BenchmarkReport(
        rows=row_count,
        target_numeric_rows=target_numeric_rows,
        predicted_valid_rows=predicted_valid_rows,
        validity_confusion=validity,
        invalid_reason_counts=dict(sorted(invalid_reasons.items())),
        target_invalid_reason_counts=dict(sorted(target_invalid_reasons.items())),
        buckling=_error_summary(buckling_pairs),
        elastic_buckling=_error_summary(elastic_buckling_pairs),
        ultimate=_error_summary(ultimate_pairs),
        slices={
            family: {key: value.to_dict() for key, value in family_slices.items()}
            for family, family_slices in slices.items()
        },
        worst_buckling_rows=worst_rows,
        title=title,
        uf_order_violations=uf_order_violations,
        confidence_counts=dict(sorted(confidence_counts.items())),
        mode_convergence_summary={
            "enabled_rows": mode_convergence_enabled,
            "low_convergence_rows": mode_convergence_low,
            "max_relative_drift": max(mode_convergence_drifts) if mode_convergence_drifts else None,
            "median_relative_drift": statistics.median(mode_convergence_drifts) if mode_convergence_drifts else None,
            "p95_relative_drift": _percentile(mode_convergence_drifts, 0.95),
        },
        sample_manifest=dict(sample_manifest or {}),
        conservative_error_summary={
            "buckling": conservative_buckling,
            "ultimate": conservative_ultimate,
        },
        nonconservative_error_summary={
            "buckling": nonconservative_buckling,
            "ultimate": nonconservative_ultimate,
        },
        residual_clusters=residual_clusters,
    )


def _summary_metric(report: BenchmarkReport, metric_path: str) -> float | None:
    current: Any = report.to_dict()
    for part in metric_path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return _optional_float(current)


def _baseline_metric(baseline: Mapping[str, Any] | None, benchmark_name: str, metric_path: str) -> float | None:
    if not baseline:
        return None
    current: Any = baseline.get(benchmark_name, baseline)
    for part in metric_path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return _optional_float(current)


def apply_acceptance_gates(
    report: BenchmarkReport,
    benchmark_name: str,
    thresholds: Mapping[str, Any],
    baseline: Mapping[str, Any] | None = None,
) -> BenchmarkReport:
    """Attach pass/fail acceptance diagnostics to a benchmark report."""

    checks: dict[str, dict[str, Any]] = {}

    def add_check(name: str, actual: Any, limit: Any, passed: bool) -> None:
        checks[name] = {
            "actual": actual,
            "limit": limit,
            "passed": bool(passed),
        }

    if "max_buckling_mae" in thresholds:
        actual = _summary_metric(report, "buckling.mean_absolute_error")
        limit = float(thresholds["max_buckling_mae"])
        add_check("max_buckling_mae", actual, limit, actual is not None and actual <= limit)
    if "max_ultimate_mae" in thresholds:
        actual = _summary_metric(report, "ultimate.mean_absolute_error")
        limit = float(thresholds["max_ultimate_mae"])
        add_check("max_ultimate_mae", actual, limit, actual is not None and actual <= limit)
    if "max_validity_mismatches" in thresholds:
        actual = report.validity_confusion.get("false_positive", 0) + report.validity_confusion.get(
            "false_negative",
            0,
        )
        limit = int(thresholds["max_validity_mismatches"])
        add_check("max_validity_mismatches", actual, limit, actual <= limit)
    if "max_uf_order_violations" in thresholds:
        actual = report.uf_order_violations
        limit = int(thresholds["max_uf_order_violations"])
        add_check("max_uf_order_violations", actual, limit, actual <= limit)

    if "baseline_buckling_mae_delta" in thresholds:
        actual = _summary_metric(report, "buckling.mean_absolute_error")
        baseline_value = _baseline_metric(baseline, benchmark_name, "buckling.mean_absolute_error")
        delta_limit = float(thresholds["baseline_buckling_mae_delta"])
        limit = None if baseline_value is None else baseline_value + delta_limit
        add_check(
            "baseline_buckling_mae_delta",
            actual,
            {
                "baseline": baseline_value,
                "allowed_delta": delta_limit,
                "limit": limit,
            },
            actual is not None and limit is not None and actual <= limit,
        )
    if "baseline_ultimate_mae_delta" in thresholds:
        actual = _summary_metric(report, "ultimate.mean_absolute_error")
        baseline_value = _baseline_metric(baseline, benchmark_name, "ultimate.mean_absolute_error")
        delta_limit = float(thresholds["baseline_ultimate_mae_delta"])
        limit = None if baseline_value is None else baseline_value + delta_limit
        add_check(
            "baseline_ultimate_mae_delta",
            actual,
            {
                "baseline": baseline_value,
                "allowed_delta": delta_limit,
                "limit": limit,
            },
            actual is not None and limit is not None and actual <= limit,
        )
    if "baseline_validity_mismatch_delta" in thresholds:
        actual = report.validity_confusion.get("false_positive", 0) + report.validity_confusion.get(
            "false_negative",
            0,
        )
        baseline_false_positive = _baseline_metric(
            baseline,
            benchmark_name,
            "validity_confusion.false_positive",
        )
        baseline_false_negative = _baseline_metric(
            baseline,
            benchmark_name,
            "validity_confusion.false_negative",
        )
        if baseline_false_positive is None or baseline_false_negative is None:
            baseline_mismatches = None
            limit = None
        else:
            baseline_mismatches = int(baseline_false_positive + baseline_false_negative)
            limit = baseline_mismatches + int(thresholds["baseline_validity_mismatch_delta"])
        add_check(
            "baseline_validity_mismatch_delta",
            actual,
            {
                "baseline": baseline_mismatches,
                "allowed_delta": int(thresholds["baseline_validity_mismatch_delta"]),
                "limit": limit,
            },
            limit is not None and actual <= limit,
        )
    if "baseline_buckling_relative_mae_factor" in thresholds:
        actual = _summary_metric(report, "buckling.mean_relative_error")
        baseline_value = _baseline_metric(baseline, benchmark_name, "buckling.mean_relative_error")
        factor = float(thresholds["baseline_buckling_relative_mae_factor"])
        limit = None if baseline_value is None else baseline_value * factor
        add_check(
            "baseline_buckling_relative_mae_factor",
            actual,
            {
                "baseline": baseline_value,
                "factor": factor,
                "limit": limit,
            },
            actual is not None and limit is not None and actual <= limit,
        )

    report.acceptance = {"benchmark": benchmark_name, "checks": checks}
    report.baseline = dict(baseline.get(benchmark_name, {})) if isinstance(baseline, Mapping) else {}
    report.passed = all(check["passed"] for check in checks.values()) if checks else True
    return report


@dataclass(frozen=True)
class CsvSampleSelection:
    row_indices: list[int] | None
    manifest: dict[str, Any]


def _csv_sampling_filter_active(
    target_valid_only: bool,
    target_uf_min: float | None,
    target_uf_max: float | None,
) -> bool:
    return target_valid_only or target_uf_min is not None or target_uf_max is not None


def _csv_sampling_filter_manifest(
    target_valid_only: bool,
    target_uf_min: float | None,
    target_uf_max: float | None,
    select_filtered_out: bool,
) -> dict[str, Any]:
    return {
        "target_valid_only": target_valid_only,
        "target_buckling_uf_min": target_uf_min,
        "target_buckling_uf_max": target_uf_max,
        "filter_mode": "filtered-out-monitor" if select_filtered_out else "included",
    }


def _csv_sampling_filter_reason(
    row: Mapping[str, Any],
    *,
    target_valid_only: bool,
    target_uf_min: float | None,
    target_uf_max: float | None,
) -> str:
    expected_buckling = _optional_float(row.get("Buckling Actual usage Factor inc NaN"))
    expected_ultimate = _optional_float(row.get("Ultimate Actual usage Factor inc NaN"))
    target_valid = expected_buckling is not None and expected_ultimate is not None
    if target_valid_only and not target_valid:
        return "invalid-target"
    if target_uf_min is not None or target_uf_max is not None:
        if not target_valid:
            return "invalid-target"
        assert expected_buckling is not None
        if target_uf_min is not None and expected_buckling < target_uf_min:
            return "below-uf-window"
        if target_uf_max is not None and expected_buckling > target_uf_max:
            return "above-uf-window"
    return "included"


def _csv_row_selected_by_filter(
    row: Mapping[str, Any],
    *,
    target_valid_only: bool,
    target_uf_min: float | None,
    target_uf_max: float | None,
    select_filtered_out: bool,
) -> tuple[bool, str]:
    reason = _csv_sampling_filter_reason(
        row,
        target_valid_only=target_valid_only,
        target_uf_min=target_uf_min,
        target_uf_max=target_uf_max,
    )
    if select_filtered_out:
        return reason != "included", reason
    return reason == "included", reason


def _csv_pressure_band(pressure: float | None) -> str:
    if pressure is None or pressure <= EPS:
        return "zero"
    if pressure <= 0.05:
        return "0..0.05"
    if pressure <= 0.15:
        return "0.05..0.15"
    if pressure <= 0.30:
        return "0.15..0.30"
    return ">0.30"


def _csv_stratification_fields(row: Mapping[str, Any]) -> dict[str, str]:
    pressure = _optional_float(row.get("Pressure (fixed)"))
    expected_buckling = _optional_float(row.get("Buckling Actual usage Factor inc NaN"))
    expected_ultimate = _optional_float(row.get("Ultimate Actual usage Factor inc NaN"))
    target_valid = expected_buckling is not None and expected_ultimate is not None
    pressure_value = pressure or 0.0
    return {
        "target_validity": "numeric" if target_valid else "invalid",
        "stiffener_type": str(row.get("Stiffener type", "") or "missing"),
        "support": str(row.get("In-plane support", "") or "missing"),
        "stiffener_boundary": str(row.get("Stiffener boundary", "") or "missing"),
        "pressure_state": "nonzero" if pressure_value > EPS else "zero",
        "pressure_band": _csv_pressure_band(pressure),
        "usage_region": _usage_region(expected_buckling),
    }


def _csv_stratum_key(row: Mapping[str, Any]) -> tuple[str, ...]:
    fields = _csv_stratification_fields(row)
    return tuple(fields[key] for key in CSV_STRATIFICATION_KEYS)


def _sample_manifest(
    *,
    method: str,
    seed: int,
    requested_sample_size: int | None,
    row_count: int,
    selected_indices: Sequence[int] | None,
    eligible_row_count: int | None = None,
    filter_counts: Mapping[str, int] | None = None,
    filter_manifest: Mapping[str, Any] | None = None,
    stratum_total_counts: Mapping[tuple[str, ...], int] | None = None,
) -> dict[str, Any]:
    stratum_total_counts = stratum_total_counts or {}
    selected_set = set(selected_indices or [])
    selected_stratum_counts: dict[tuple[str, ...], int] = {}
    if selected_set and stratum_total_counts:
        # Filled by select_csv_sample_indices for stratified samples.
        selected_stratum_counts = {}
    return {
        "method": method,
        "seed": seed,
        "requested_sample_size": requested_sample_size,
        "row_count": row_count,
        "eligible_row_count": row_count if eligible_row_count is None else eligible_row_count,
        "selected_count": row_count if selected_indices is None else len(selected_indices),
        "selected_row_indices": list(selected_indices or []) if selected_indices is not None else None,
        "filter": dict(filter_manifest or {}),
        "filter_counts": dict(sorted((filter_counts or {}).items())),
        "stratification_keys": list(CSV_STRATIFICATION_KEYS),
        "stratum_counts": {
            "|".join(key): count for key, count in sorted(stratum_total_counts.items())
        },
        "selected_stratum_counts": {
            "|".join(key): count for key, count in sorted(selected_stratum_counts.items())
        },
    }


def select_csv_sample_indices(
    csv_path: str | Path,
    sample_method: str = CSV_SAMPLE_METHOD_STRATIFIED,
    sample_size: int | None = DEFAULT_CSV_SAMPLE_SIZE,
    seed: int = DEFAULT_CSV_SAMPLE_SEED,
    target_valid_only: bool = False,
    target_uf_min: float | None = None,
    target_uf_max: float | None = None,
    select_filtered_out: bool = False,
) -> CsvSampleSelection:
    """Return deterministic CSV row indices and a manifest for benchmark sampling."""

    if sample_method not in {
        CSV_SAMPLE_METHOD_FIRST_N,
        CSV_SAMPLE_METHOD_STRATIFIED,
        CSV_SAMPLE_METHOD_FULL,
    }:
        raise ValueError(f"Unsupported CSV sample method: {sample_method}")

    path = Path(csv_path)
    filter_active = _csv_sampling_filter_active(target_valid_only, target_uf_min, target_uf_max)
    filter_manifest = _csv_sampling_filter_manifest(
        target_valid_only,
        target_uf_min,
        target_uf_max,
        select_filtered_out,
    )
    if sample_method == CSV_SAMPLE_METHOD_FULL:
        if not filter_active and not select_filtered_out:
            row_count = sum(1 for _ in iter_csv_rows(path))
            return CsvSampleSelection(
                None,
                _sample_manifest(
                    method=sample_method,
                    seed=seed,
                    requested_sample_size=None,
                    row_count=row_count,
                    selected_indices=None,
                    filter_manifest=filter_manifest,
                ),
            )
        indices: list[int] = []
        filter_counts: dict[str, int] = {}
        row_count = 0
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row_index, row in enumerate(csv.DictReader(handle)):
                row_count += 1
                selected, reason = _csv_row_selected_by_filter(
                    row,
                    target_valid_only=target_valid_only,
                    target_uf_min=target_uf_min,
                    target_uf_max=target_uf_max,
                    select_filtered_out=select_filtered_out,
                )
                filter_counts[reason] = filter_counts.get(reason, 0) + 1
                if selected:
                    indices.append(row_index)
        return CsvSampleSelection(
            indices,
            _sample_manifest(
                method=sample_method,
                seed=seed,
                requested_sample_size=None,
                row_count=row_count,
                selected_indices=indices,
                eligible_row_count=len(indices),
                filter_counts=filter_counts,
                filter_manifest=filter_manifest,
            ),
        )

    if sample_size is None or sample_size <= 0:
        raise ValueError("CSV sample size must be a positive integer")

    if sample_method == CSV_SAMPLE_METHOD_FIRST_N:
        indices: list[int] = []
        filter_counts: dict[str, int] = {}
        row_count = 0
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row_index, row in enumerate(csv.DictReader(handle)):
                row_count += 1
                selected, reason = _csv_row_selected_by_filter(
                    row,
                    target_valid_only=target_valid_only,
                    target_uf_min=target_uf_min,
                    target_uf_max=target_uf_max,
                    select_filtered_out=select_filtered_out,
                )
                filter_counts[reason] = filter_counts.get(reason, 0) + 1
                if selected and len(indices) < sample_size:
                    indices.append(row_index)
        return CsvSampleSelection(
            indices,
            _sample_manifest(
                method=sample_method,
                seed=seed,
                requested_sample_size=sample_size,
                row_count=row_count,
                selected_indices=indices,
                eligible_row_count=sum(
                    count
                    for reason, count in filter_counts.items()
                    if (reason != "included") == select_filtered_out
                    or (reason == "included" and not select_filtered_out)
                ),
                filter_counts=filter_counts,
                filter_manifest=filter_manifest,
            ),
        )

    rng = random.Random(seed)
    groups: dict[tuple[str, ...], list[int]] = {}
    dimension_values: dict[str, set[str]] = {key: set() for key in CSV_STRATIFICATION_KEYS}
    filter_counts: dict[str, int] = {}
    row_count = 0
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            row_count += 1
            selected, reason = _csv_row_selected_by_filter(
                row,
                target_valid_only=target_valid_only,
                target_uf_min=target_uf_min,
                target_uf_max=target_uf_max,
                select_filtered_out=select_filtered_out,
            )
            filter_counts[reason] = filter_counts.get(reason, 0) + 1
            if not selected:
                continue
            fields = _csv_stratification_fields(row)
            for key, value in fields.items():
                dimension_values[key].add(value)
            groups.setdefault(tuple(fields[key] for key in CSV_STRATIFICATION_KEYS), []).append(row_index)

    eligible_row_count = sum(len(indices) for indices in groups.values())
    if eligible_row_count == 0:
        return CsvSampleSelection(
            [],
            _sample_manifest(
                method=sample_method,
                seed=seed,
                requested_sample_size=sample_size,
                row_count=row_count,
                selected_indices=[],
                eligible_row_count=0,
                filter_counts=filter_counts,
                filter_manifest=filter_manifest,
            ),
        )

    for indices in groups.values():
        rng.shuffle(indices)

    selected: list[int] = []
    selected_set: set[int] = set()

    def add_index(index: int) -> None:
        if len(selected) >= min(sample_size, eligible_row_count) or index in selected_set:
            return
        selected.append(index)
        selected_set.add(index)

    # Guarantee broad coverage for each stratification dimension before the
    # proportional allocation fills the rest of the sample.
    for key_position, key_name in enumerate(CSV_STRATIFICATION_KEYS):
        for value in sorted(dimension_values[key_name]):
            candidate_groups = [
                (len(indices), stratum_key, indices)
                for stratum_key, indices in groups.items()
                if stratum_key[key_position] == value
            ]
            rng.shuffle(candidate_groups)
            candidate_groups.sort(key=lambda item: item[0], reverse=True)
            for _, _, indices in candidate_groups:
                candidate = next((index for index in indices if index not in selected_set), None)
                if candidate is not None:
                    add_index(candidate)
                    break

    remaining_capacity = min(sample_size, eligible_row_count) - len(selected)
    stratum_total_counts = {key: len(indices) for key, indices in groups.items()}
    if remaining_capacity > 0:
        quotas: list[tuple[float, tuple[str, ...], int]] = []
        allocated: dict[tuple[str, ...], int] = {}
        for stratum_key, indices in groups.items():
            available = len([index for index in indices if index not in selected_set])
            if available <= 0:
                continue
            exact = remaining_capacity * len(indices) / eligible_row_count
            base = min(available, int(math.floor(exact)))
            allocated[stratum_key] = base
            quotas.append((exact - base, stratum_key, available))

        for stratum_key, count in allocated.items():
            for index in groups[stratum_key]:
                if count <= 0:
                    break
                if index in selected_set:
                    continue
                add_index(index)
                count -= 1

        while len(selected) < min(sample_size, eligible_row_count):
            progressed = False
            rng.shuffle(quotas)
            quotas.sort(key=lambda item: item[0], reverse=True)
            for _, stratum_key, _ in quotas:
                candidate = next(
                    (index for index in groups[stratum_key] if index not in selected_set),
                    None,
                )
                if candidate is None:
                    continue
                add_index(candidate)
                progressed = True
                if len(selected) >= min(sample_size, eligible_row_count):
                    break
            if not progressed:
                break

    rng.shuffle(selected)
    selected_stratum_counts: dict[tuple[str, ...], int] = {}
    index_to_stratum: dict[int, tuple[str, ...]] = {}
    for stratum_key, indices in groups.items():
        for index in indices:
            index_to_stratum[index] = stratum_key
    for index in selected:
        stratum_key = index_to_stratum[index]
        selected_stratum_counts[stratum_key] = selected_stratum_counts.get(stratum_key, 0) + 1
    manifest = {
        "method": sample_method,
        "seed": seed,
        "requested_sample_size": sample_size,
        "row_count": row_count,
        "eligible_row_count": eligible_row_count,
        "selected_count": len(selected),
        "selected_row_indices": selected,
        "filter": filter_manifest,
        "filter_counts": dict(sorted(filter_counts.items())),
        "stratification_keys": list(CSV_STRATIFICATION_KEYS),
        "dimension_counts": {
            key: {value: 0 for value in sorted(values)}
            for key, values in dimension_values.items()
        },
        "stratum_counts": {
            "|".join(key): count for key, count in sorted(stratum_total_counts.items())
        },
        "selected_stratum_counts": {
            "|".join(key): count for key, count in sorted(selected_stratum_counts.items())
        },
    }
    for stratum_key, count in stratum_total_counts.items():
        for key_name, value in zip(CSV_STRATIFICATION_KEYS, stratum_key):
            manifest["dimension_counts"][key_name][value] += count
    return CsvSampleSelection(selected, manifest)


def iter_csv_rows(
    csv_path: str | Path,
    limit: int | None = None,
    fixture: bool = False,
    sample_indices: Sequence[int] | None = None,
) -> Iterator[tuple[int, Mapping[str, str]]]:
    """Yield indexed CSV rows deterministically without loading the full file."""

    if fixture:
        selection = select_csv_sample_indices(
            csv_path,
            sample_method=CSV_SAMPLE_METHOD_STRATIFIED,
            sample_size=DEFAULT_CSV_FIXTURE_SAMPLE_SIZE,
            seed=DEFAULT_CSV_SAMPLE_SEED,
        )
        sample_indices = selection.row_indices
    if sample_indices is not None:
        selected_positions = {row_index: position for position, row_index in enumerate(sample_indices)}
        selected_rows: dict[int, tuple[int, Mapping[str, str]]] = {}
        with Path(csv_path).open("r", newline="", encoding="utf-8-sig") as handle:
            for row_index, row in enumerate(csv.DictReader(handle)):
                position = selected_positions.get(row_index)
                if position is not None:
                    selected_rows[position] = (row_index, row)
                    if len(selected_rows) >= len(selected_positions):
                        break
        for position in range(len(sample_indices)):
            if position in selected_rows:
                yield selected_rows[position]
        return

    emitted = 0
    with Path(csv_path).open("r", newline="", encoding="utf-8-sig") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            yield row_index, row
            emitted += 1
            if limit is not None and emitted >= limit:
                break


def iter_ship_section_rows(
    path: str | Path,
    limit: int | None = None,
) -> Iterator[tuple[int, Mapping[str, Any]]]:
    """Yield stiffened S3-like records from an ANYstructure ship-section export."""

    source_path = Path(path)
    with source_path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    puls_results = payload.get("PULS results", {})
    emitted = 0
    for row_index, record in enumerate(puls_results.values()):
        if not isinstance(record, Mapping):
            continue
        if "Plate geometry" not in record or "Primary stiffeners" not in record:
            continue
        row = ship_section_record_to_csv_row(record)
        row["_source_file"] = source_path.name
        yield row_index, row
        emitted += 1
        if limit is not None and emitted >= limit:
            break


def iter_ship_section_u3_rows(
    path: str | Path,
    limit: int | None = None,
) -> Iterator[tuple[int, Mapping[str, Any]]]:
    """Yield unstiffened U3-like records from an ANYstructure ship-section export."""

    source_path = Path(path)
    with source_path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    puls_results = payload.get("PULS results", {})
    emitted = 0
    for row_index, record in enumerate(puls_results.values()):
        if not isinstance(record, Mapping):
            continue
        if "Geometry" not in record or "Primary stiffeners" in record:
            continue
        row = ship_section_record_to_u3_row(record)
        row["_source_file"] = source_path.name
        yield row_index, row
        emitted += 1
        if limit is not None and emitted >= limit:
            break


def iter_ship_section_file_rows(
    paths: Sequence[str | Path],
    limit: int | None = None,
) -> Iterator[tuple[int, Mapping[str, Any]]]:
    emitted = 0
    for path in paths:
        for _, row in iter_ship_section_rows(path):
            yield emitted, row
            emitted += 1
            if limit is not None and emitted >= limit:
                return


def iter_ship_section_u3_file_rows(
    paths: Sequence[str | Path],
    limit: int | None = None,
) -> Iterator[tuple[int, Mapping[str, Any]]]:
    emitted = 0
    for path in paths:
        for _, row in iter_ship_section_u3_rows(path):
            yield emitted, row
            emitted += 1
            if limit is not None and emitted >= limit:
                return


def benchmark_csv(
    csv_path: str | Path,
    config: S3SolverConfig | None = None,
    limit: int | None = None,
    fixture: bool = False,
    sample_method: str | None = None,
    sample_size: int | None = None,
    sample_seed: int = DEFAULT_CSV_SAMPLE_SEED,
    mode_convergence_sample_size: int | None = None,
    title: str = "Reduced S3 benchmark report",
    target_valid_only: bool = False,
    target_uf_min: float | None = None,
    target_uf_max: float | None = None,
) -> BenchmarkReport:
    config = config or _puls_comparison_config()
    if fixture:
        sample_method = CSV_SAMPLE_METHOD_STRATIFIED
        sample_size = DEFAULT_CSV_FIXTURE_SAMPLE_SIZE if sample_size is None else sample_size
    if sample_method is None:
        if limit is not None:
            sample_method = CSV_SAMPLE_METHOD_FIRST_N
            sample_size = limit
        else:
            sample_method = CSV_SAMPLE_METHOD_FULL
    if sample_method == CSV_SAMPLE_METHOD_FULL:
        selection = select_csv_sample_indices(
            csv_path,
            sample_method=CSV_SAMPLE_METHOD_FULL,
            seed=sample_seed,
            target_valid_only=target_valid_only,
            target_uf_min=target_uf_min,
            target_uf_max=target_uf_max,
        )
        row_iterator = (
            iter_csv_rows(csv_path)
            if selection.row_indices is None
            else iter_csv_rows(csv_path, sample_indices=selection.row_indices)
        )
    else:
        selection = select_csv_sample_indices(
            csv_path,
            sample_method=sample_method,
            sample_size=sample_size,
            seed=sample_seed,
            target_valid_only=target_valid_only,
            target_uf_min=target_uf_min,
            target_uf_max=target_uf_max,
        )
        row_iterator = iter_csv_rows(csv_path, sample_indices=selection.row_indices)
    return _benchmark_rows(
        row_iterator,
        config,
        title=title,
        sample_manifest=selection.manifest,
        mode_convergence_sample_size=mode_convergence_sample_size,
    )


def _puls_comparison_config(**settings: Any) -> S3SolverConfig:
    """Return the config of comparisons with PULS results: the default, with the PULS stresses of sniped stiffeners."""

    return S3SolverConfig(sniped_stress_convention="puls", **settings)


def benchmark_ship_section(
    path: str | Path,
    config: S3SolverConfig | None = None,
    limit: int | None = None,
) -> BenchmarkReport:
    return _benchmark_rows(iter_ship_section_rows(path, limit=limit), config or _puls_comparison_config())


def benchmark_ship_sections(
    paths: Sequence[str | Path],
    config: S3SolverConfig | None = None,
    limit: int | None = None,
) -> BenchmarkReport:
    return _benchmark_rows(iter_ship_section_file_rows(paths, limit=limit), config or _puls_comparison_config())


def benchmark_u3_ship_section(
    path: str | Path,
    config: S3SolverConfig | None = None,
    limit: int | None = None,
) -> BenchmarkReport:
    return _benchmark_rows(
        iter_ship_section_u3_rows(path, limit=limit),
        config or S3SolverConfig(),
        input_mapper=row_to_u3_input,
        solver=solve_u3_panel,
        title="Reduced U3 benchmark report",
    )


def benchmark_u3_ship_sections(
    paths: Sequence[str | Path],
    config: S3SolverConfig | None = None,
    limit: int | None = None,
) -> BenchmarkReport:
    return _benchmark_rows(
        iter_ship_section_u3_file_rows(paths, limit=limit),
        config or S3SolverConfig(),
        input_mapper=row_to_u3_input,
        solver=solve_u3_panel,
        title="Reduced U3 benchmark report",
    )


def _capacity_stress_from_factor(applied_stress: float, factor: Any) -> float | None:
    parsed_factor = _optional_float(factor)
    if parsed_factor is None:
        return None
    if abs(applied_stress) <= EPS:
        return None
    return abs(applied_stress) * parsed_factor


def _comparison_value(value: float | None) -> float | str:
    return "" if value is None else value


def _comparison_abs_error(solver_value: float | None, puls_value: Any) -> float | str:
    parsed_puls = _optional_float(puls_value)
    if solver_value is None or parsed_puls is None:
        return ""
    return abs(solver_value - parsed_puls)


def _s3_ship_section_intermediate_comparison(
    row: Mapping[str, Any],
    panel: S3PanelInput | None,
    result: S3Result,
) -> dict[str, Any]:
    """Return solver/PULS intermediate elastic-stress comparison columns.

    ANYstructure ship-section exports often include the PULS local/global
    elastic buckling stresses and failure-mode percentages.  The reduced
    solver stores factors, so stresses are reconstructed from the proportional
    applied load components.  Global stresses use the uncoupled global-strip
    elastic factor when available because that is closest to the exported
    PULS "Global elastic buckling" block.
    """

    puls_targets = {
        "global_axial": row.get("PULS global axial stress", ""),
        "global_trans": row.get("PULS global trans stress", ""),
        "global_shear": row.get("PULS global shear stress", ""),
        "local_axial": row.get("PULS local axial stress", ""),
        "local_trans": row.get("PULS local trans stress", ""),
        "local_shear": row.get("PULS local shear stress", ""),
    }
    puls_failures = {
        "plate_buckling": row.get("PULS failure plate buckling percent", ""),
        "global_stiffener_buckling": row.get("PULS failure global stiffener buckling percent", ""),
        "torsional_stiffener_buckling": row.get("PULS failure torsional stiffener buckling percent", ""),
        "web_stiffener_buckling": row.get("PULS failure web stiffener buckling percent", ""),
    }
    output: dict[str, Any] = {
        "puls_global_axial_stress": puls_targets["global_axial"],
        "solver_global_axial_stress": "",
        "global_axial_stress_abs_error": "",
        "puls_global_trans_stress": puls_targets["global_trans"],
        "solver_global_trans_stress": "",
        "global_trans_stress_abs_error": "",
        "puls_global_shear_stress": puls_targets["global_shear"],
        "solver_global_shear_stress": "",
        "global_shear_stress_abs_error": "",
        "puls_local_axial_stress": puls_targets["local_axial"],
        "solver_local_axial_stress": "",
        "local_axial_stress_abs_error": "",
        "puls_local_trans_stress": puls_targets["local_trans"],
        "solver_local_trans_stress": "",
        "local_trans_stress_abs_error": "",
        "puls_local_shear_stress": puls_targets["local_shear"],
        "solver_local_shear_stress": "",
        "local_shear_stress_abs_error": "",
        "solver_global_factor": "",
        "solver_global_uncoupled_factor": "",
        "solver_local_plate_factor": "",
        "solver_local_shear_factor": "",
        "puls_failure_plate_buckling_percent": puls_failures["plate_buckling"],
        "solver_failure_plate_buckling_percent": "",
        "failure_plate_buckling_percent_abs_error": "",
        "puls_failure_global_stiffener_buckling_percent": puls_failures["global_stiffener_buckling"],
        "solver_failure_global_stiffener_buckling_percent": "",
        "failure_global_stiffener_buckling_percent_abs_error": "",
        "puls_failure_torsional_stiffener_buckling_percent": puls_failures["torsional_stiffener_buckling"],
        "solver_failure_torsional_stiffener_buckling_percent": "",
        "failure_torsional_stiffener_buckling_percent_abs_error": "",
        "puls_failure_web_stiffener_buckling_percent": puls_failures["web_stiffener_buckling"],
        "solver_failure_web_stiffener_buckling_percent": "",
        "failure_web_stiffener_buckling_percent_abs_error": "",
    }
    if panel is None or not result.valid:
        return output

    buckling = result.diagnostics.get("buckling", {})
    modeled = buckling.get("modeled_failure_families", {})
    global_family = modeled.get("global-stiffened-strip", {})
    column_family = modeled.get("global-stiffener-cutoff", {})
    plate_family = modeled.get("plate", {})
    plate_shear_family = modeled.get("plate-shear", {})
    torsional_family = modeled.get("torsional-stiffener", {})
    web_family = modeled.get("web-local", {})

    def _family_uncoupled(family: Mapping[str, Any]) -> float | None:
        uncoupled = _optional_float(family.get("uncoupled_factor"))
        if uncoupled is not None:
            return uncoupled
        return _optional_float(family.get("critical_factor"))

    # PULS reports one GEB; the reduced model carries two global candidates
    # (orthotropic strip mode and the wide-panel cylindrical column limit), so
    # the comparison channel takes the governing minimum.
    global_candidates = [
        value
        for value in (
            _optional_float(global_family.get("critical_factor")),
            _optional_float(column_family.get("critical_factor")),
        )
        if value is not None
    ]
    global_factor = min(global_candidates) if global_candidates else None
    uncoupled_candidates = [
        value
        for value in (
            _family_uncoupled(global_family),
            _family_uncoupled(column_family),
        )
        if value is not None
    ]
    global_uncoupled_factor = min(uncoupled_candidates) if uncoupled_candidates else None
    if global_uncoupled_factor is None:
        global_uncoupled_factor = global_factor
    local_plate_factor = _optional_float(plate_family.get("critical_factor"))
    local_shear_factor = _optional_float(plate_shear_family.get("critical_factor"))

    output["solver_global_factor"] = _comparison_value(global_factor)
    output["solver_global_uncoupled_factor"] = _comparison_value(global_uncoupled_factor)
    output["solver_local_plate_factor"] = _comparison_value(local_plate_factor)
    output["solver_local_shear_factor"] = _comparison_value(local_shear_factor)

    # PULS reports GEB with the local-buckling reduced (secant) stiffness
    # coefficients applied, so the comparison channel uses the coupled factor.
    stress_pairs = {
        "global_axial": _capacity_stress_from_factor(panel.axial_stress, global_factor),
        "global_trans": _capacity_stress_from_factor(panel.mean_transverse_stress, global_factor),
        "global_shear": _capacity_stress_from_factor(panel.shear_stress, global_factor),
        "local_axial": _capacity_stress_from_factor(panel.axial_stress, local_plate_factor),
        "local_trans": _capacity_stress_from_factor(panel.mean_transverse_stress, local_plate_factor),
        "local_shear": _capacity_stress_from_factor(panel.shear_stress, local_shear_factor),
    }
    for name, solver_value in stress_pairs.items():
        output[f"solver_{name}_stress"] = _comparison_value(solver_value)
        output[f"{name}_stress_abs_error"] = _comparison_abs_error(
            solver_value,
            puls_targets[name],
        )

    family_to_failure_output = {
        "plate_buckling": plate_family,
        "global_stiffener_buckling": global_family,
        "torsional_stiffener_buckling": torsional_family,
        "web_stiffener_buckling": web_family,
    }
    for name, family in family_to_failure_output.items():
        solver_percent = _optional_float(family.get("usage_share_percent"))
        output[f"solver_failure_{name}_percent"] = _comparison_value(solver_percent)
        output[f"failure_{name}_percent_abs_error"] = _comparison_abs_error(
            solver_percent,
            puls_failures[name],
        )
    return output


def _summary_percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = int(math.ceil((percentile / 100.0) * len(ordered))) - 1
    index = min(max(index, 0), len(ordered) - 1)
    return ordered[index]


def _numeric_summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": _summary_percentile(values, 95.0),
        "min": min(values),
        "max": max(values),
    }


def _s3_ship_intermediate_channel_summary(
    rows: Sequence[Mapping[str, str]],
    channel: str,
    group_key: str | None = None,
) -> dict[str, Any]:
    signed_errors: list[float] = []
    absolute_errors: list[float] = []
    ratios: list[float] = []
    grouped_rows: dict[str, list[Mapping[str, str]]] = {}
    puls_key = f"puls_{channel}"
    solver_key = f"solver_{channel}"
    error_key = f"{channel}_abs_error"
    for row in rows:
        puls = _optional_float(row.get(puls_key))
        solver = _optional_float(row.get(solver_key))
        absolute_error = _optional_float(row.get(error_key))
        if puls is None or solver is None:
            continue
        signed_errors.append(solver - puls)
        if absolute_error is None:
            absolute_error = abs(solver - puls)
        absolute_errors.append(absolute_error)
        if abs(puls) > EPS:
            ratios.append(solver / puls)
        if group_key is not None:
            grouped_rows.setdefault(row.get(group_key, "") or "missing", []).append(row)

    summary = {
        "count": len(signed_errors),
        "signed_error": _numeric_summary(signed_errors),
        "absolute_error": _numeric_summary(absolute_errors),
        "solver_to_puls_ratio": _numeric_summary(ratios),
    }
    if group_key is not None:
        summary["by_" + group_key] = {
            group: _s3_ship_intermediate_channel_summary(group_rows, channel)
            for group, group_rows in sorted(grouped_rows.items())
        }
    return summary


def summarize_s3_ship_intermediate_report(report_path: str | Path) -> dict[str, Any]:
    """Summarize PULS intermediate stress and failure-mode residuals.

    This keeps the real-world ship-section intermediate blocks visible in the
    machine-readable verification report without changing solver acceptance
    gates.  The row-level CSV remains the source for detailed investigation.
    """

    path = Path(report_path)
    if not path.exists():
        return {"available": False, "reason": "missing-report"}
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    stress_channels = [
        "global_axial_stress",
        "global_trans_stress",
        "global_shear_stress",
        "local_axial_stress",
        "local_trans_stress",
        "local_shear_stress",
    ]
    failure_channels = [
        "failure_plate_buckling_percent",
        "failure_global_stiffener_buckling_percent",
        "failure_torsional_stiffener_buckling_percent",
        "failure_web_stiffener_buckling_percent",
    ]
    return {
        "available": True,
        "row_count": len(rows),
        "elastic_stress": {
            channel: _s3_ship_intermediate_channel_summary(rows, channel, group_key="support")
            for channel in stress_channels
        },
        "failure_mode_percent": {
            channel: _s3_ship_intermediate_channel_summary(rows, channel, group_key="support")
            for channel in failure_channels
        },
    }


def write_ship_section_comparison_csv(
    paths: Sequence[str | Path],
    output_path: str | Path,
    config: S3SolverConfig | None = None,
    limit: int | None = None,
) -> Path:
    """Write row-level S3/PULS comparison for ANYstructure section exports."""

    config = config or _puls_comparison_config()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    intermediate_fieldnames = [
        "puls_global_axial_stress",
        "solver_global_axial_stress",
        "global_axial_stress_abs_error",
        "puls_global_trans_stress",
        "solver_global_trans_stress",
        "global_trans_stress_abs_error",
        "puls_global_shear_stress",
        "solver_global_shear_stress",
        "global_shear_stress_abs_error",
        "puls_local_axial_stress",
        "solver_local_axial_stress",
        "local_axial_stress_abs_error",
        "puls_local_trans_stress",
        "solver_local_trans_stress",
        "local_trans_stress_abs_error",
        "puls_local_shear_stress",
        "solver_local_shear_stress",
        "local_shear_stress_abs_error",
        "solver_global_factor",
        "solver_global_uncoupled_factor",
        "solver_local_plate_factor",
        "solver_local_shear_factor",
        "puls_failure_plate_buckling_percent",
        "solver_failure_plate_buckling_percent",
        "failure_plate_buckling_percent_abs_error",
        "puls_failure_global_stiffener_buckling_percent",
        "solver_failure_global_stiffener_buckling_percent",
        "failure_global_stiffener_buckling_percent_abs_error",
        "puls_failure_torsional_stiffener_buckling_percent",
        "solver_failure_torsional_stiffener_buckling_percent",
        "failure_torsional_stiffener_buckling_percent_abs_error",
        "puls_failure_web_stiffener_buckling_percent",
        "solver_failure_web_stiffener_buckling_percent",
        "failure_web_stiffener_buckling_percent_abs_error",
    ]
    fieldnames = [
        "row_index",
        "source",
        "ship_line",
        "stiffener_type",
        "support",
        "pressure",
        "axial_stress",
        "transverse_stress_1",
        "transverse_stress_2",
        "shear_stress",
        "length",
        "spacing",
        "plate_thickness",
        "puls_buckling_uf",
        "solver_buckling_uf",
        "solver_elastic_buckling_uf",
        "buckling_abs_error",
        "puls_ultimate_uf",
        "solver_ultimate_uf",
        "ultimate_abs_error",
        "raw_first_yield_ultimate_uf",
        "ultimate_lifted_to_buckling_strength",
        "valid",
        "invalid_reason",
        "buckling_strength_control",
        "pressure_dominated_yield_limit",
        "ultimate_included_in_buckling_strength",
        "pressure_preload_yield_max",
        "final_yield_max",
        "collapse_state",
        "elastic_failure_family",
        "confidence",
        "confidence_reasons",
        "mode_convergence_max_relative_drift",
        "load_family",
    ] + intermediate_fieldnames
    rows: list[dict[str, Any]] = []
    for row_index, row in iter_ship_section_file_rows(paths, limit=limit):
        try:
            panel = row_to_s3_input(row)
            result = solve_s3_panel(panel, config)
        except (TypeError, ValueError) as exc:
            result = _invalid_result("ship-section-row-error", {"error": str(exc)})
        expected_buckling = _optional_float(row.get("Buckling Actual usage Factor inc NaN"))
        expected_ultimate = _optional_float(row.get("Ultimate Actual usage Factor inc NaN"))
        buckling_strength = result.diagnostics.get("buckling_strength", {}) if result.valid else {}
        buckling = result.diagnostics.get("buckling", {}) if result.valid else {}
        pressure_yield = (
            result.diagnostics.get("pressure_preload_yield_utilization", {})
            if result.valid
            else result.diagnostics.get("pressure_preload_response", {}).get("yield_utilization", {})
        )
        final_yield = result.diagnostics.get("final_yield_utilization", {}) if result.valid else {}
        solver_buckling = result.buckling_usage_factor
        solver_ultimate = result.ultimate_usage_factor
        intermediate_comparison = _s3_ship_section_intermediate_comparison(row, panel, result)
        rows.append(
            {
                "row_index": row_index,
                "source": row.get("_source_file", ""),
                "ship_line": row.get("_ship_line", ""),
                "stiffener_type": row.get("Stiffener type", ""),
                "support": row.get("In-plane support", ""),
                "pressure": row.get("Pressure (fixed)", ""),
                "axial_stress": row.get("Axial stress", ""),
                "transverse_stress_1": row.get("Trans. stress 1", ""),
                "transverse_stress_2": row.get("Trans. stress 2", ""),
                "shear_stress": row.get("Shear stress", ""),
                "length": row.get("Length of panel", ""),
                "spacing": row.get("Stiffener spacing", ""),
                "plate_thickness": row.get("Plate thick.", ""),
                "puls_buckling_uf": "" if expected_buckling is None else expected_buckling,
                "solver_buckling_uf": "" if solver_buckling is None else solver_buckling,
                "solver_elastic_buckling_uf": (
                    "" if result.elastic_buckling_usage_factor is None else result.elastic_buckling_usage_factor
                ),
                "buckling_abs_error": (
                    ""
                    if expected_buckling is None or solver_buckling is None
                    else abs(solver_buckling - expected_buckling)
                ),
                "puls_ultimate_uf": "" if expected_ultimate is None else expected_ultimate,
                "solver_ultimate_uf": "" if solver_ultimate is None else solver_ultimate,
                "ultimate_abs_error": (
                    ""
                    if expected_ultimate is None or solver_ultimate is None
                    else abs(solver_ultimate - expected_ultimate)
                ),
                "raw_first_yield_ultimate_uf": buckling_strength.get("raw_ultimate_usage_factor", ""),
                "ultimate_lifted_to_buckling_strength": buckling_strength.get(
                    "ultimate_lifted_to_buckling_strength",
                    "",
                ),
                "valid": result.valid,
                "invalid_reason": result.invalid_reason or "",
                "buckling_strength_control": buckling_strength.get("controlling_limit", ""),
                "pressure_dominated_yield_limit": buckling_strength.get("pressure_dominated_yield_limit", ""),
                "ultimate_included_in_buckling_strength": buckling_strength.get("ultimate_included", ""),
                "pressure_preload_yield_max": pressure_yield.get("max", ""),
                "final_yield_max": final_yield.get("max", ""),
                "collapse_state": result.diagnostics.get("collapse_state", "") if result.valid else "",
                "elastic_failure_family": buckling.get("critical_failure_family", ""),
                "confidence": result.confidence,
                "confidence_reasons": ";".join(result.confidence_reasons),
                "mode_convergence_max_relative_drift": result.diagnostics.get(
                    "mode_convergence",
                    {},
                ).get("max_relative_drift", ""),
                "load_family": result.diagnostics.get("validation_domain", {}).get("load_family", ""),
                **intermediate_comparison,
            }
        )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def write_u3_ship_section_comparison_csv(
    paths: Sequence[str | Path],
    output_path: str | Path,
    config: S3SolverConfig | None = None,
    limit: int | None = None,
) -> Path:
    """Write row-level U3/PULS comparison for ANYstructure section exports."""

    config = config or S3SolverConfig()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_index",
        "source",
        "ship_line",
        "support",
        "rotational_support",
        "rotational_support_2",
        "pressure",
        "length",
        "width",
        "plate_thickness",
        "axial_stress",
        "axial_stress_2",
        "transverse_stress_1",
        "transverse_stress_2",
        "shear_stress",
        "puls_buckling_uf",
        "solver_buckling_uf",
        "solver_elastic_buckling_uf",
        "buckling_abs_error",
        "puls_ultimate_uf",
        "solver_ultimate_uf",
        "ultimate_abs_error",
        "raw_first_yield_ultimate_uf",
        "ultimate_lifted_to_buckling_strength",
        "valid",
        "invalid_reason",
        "buckling_strength_control",
        "pressure_preload_yield_max",
        "final_yield_max",
        "collapse_state",
        "elastic_failure_family",
        "confidence",
        "confidence_reasons",
        "mode_convergence_max_relative_drift",
        "load_family",
    ]
    rows: list[dict[str, Any]] = []
    for row_index, row in iter_ship_section_u3_file_rows(paths, limit=limit):
        try:
            panel = row_to_u3_input(row)
            result = solve_u3_panel(panel, config)
        except (TypeError, ValueError) as exc:
            result = _invalid_u3_result("ship-section-row-error", {"error": str(exc)})
        expected_buckling = _optional_float(row.get("Buckling Actual usage Factor inc NaN"))
        expected_ultimate = _optional_float(row.get("Ultimate Actual usage Factor inc NaN"))
        buckling_strength = result.diagnostics.get("buckling_strength", {}) if result.valid else {}
        buckling = result.diagnostics.get("buckling", {}) if result.valid else {}
        pressure_yield = (
            result.diagnostics.get("pressure_preload_yield_utilization", {})
            if result.valid
            else result.diagnostics.get("pressure_preload_response", {}).get("yield_utilization", {})
        )
        final_yield = result.diagnostics.get("final_yield_utilization", {}) if result.valid else {}
        solver_buckling = result.buckling_usage_factor
        solver_ultimate = result.ultimate_usage_factor
        rows.append(
            {
                "row_index": row_index,
                "source": row.get("_source_file", ""),
                "ship_line": row.get("_ship_line", ""),
                "support": row.get("In-plane support", ""),
                "rotational_support": row.get("Rotational support", ""),
                "rotational_support_2": row.get("Rotational support 2", ""),
                "pressure": row.get("Pressure (fixed)", ""),
                "length": row.get("Plate length", ""),
                "width": row.get("Plate width", ""),
                "plate_thickness": row.get("Plate thick.", ""),
                "axial_stress": row.get("Axial stress", ""),
                "axial_stress_2": row.get("Axial stress 2", ""),
                "transverse_stress_1": row.get("Trans. stress 1", ""),
                "transverse_stress_2": row.get("Trans. stress 2", ""),
                "shear_stress": row.get("Shear stress", ""),
                "puls_buckling_uf": "" if expected_buckling is None else expected_buckling,
                "solver_buckling_uf": "" if solver_buckling is None else solver_buckling,
                "solver_elastic_buckling_uf": (
                    "" if result.elastic_buckling_usage_factor is None else result.elastic_buckling_usage_factor
                ),
                "buckling_abs_error": (
                    ""
                    if expected_buckling is None or solver_buckling is None
                    else abs(solver_buckling - expected_buckling)
                ),
                "puls_ultimate_uf": "" if expected_ultimate is None else expected_ultimate,
                "solver_ultimate_uf": "" if solver_ultimate is None else solver_ultimate,
                "ultimate_abs_error": (
                    ""
                    if expected_ultimate is None or solver_ultimate is None
                    else abs(solver_ultimate - expected_ultimate)
                ),
                "raw_first_yield_ultimate_uf": buckling_strength.get("raw_ultimate_usage_factor", ""),
                "ultimate_lifted_to_buckling_strength": buckling_strength.get(
                    "ultimate_lifted_to_buckling_strength",
                    "",
                ),
                "valid": result.valid,
                "invalid_reason": result.invalid_reason or "",
                "buckling_strength_control": buckling_strength.get("controlling_limit", ""),
                "pressure_preload_yield_max": pressure_yield.get("max", ""),
                "final_yield_max": final_yield.get("max", ""),
                "collapse_state": result.diagnostics.get("collapse_state", "") if result.valid else "",
                "elastic_failure_family": buckling.get("critical_failure_family", ""),
                "confidence": result.confidence,
                "confidence_reasons": ";".join(result.confidence_reasons),
                "mode_convergence_max_relative_drift": result.diagnostics.get(
                    "mode_convergence",
                    {},
                ).get("max_relative_drift", ""),
                "load_family": result.diagnostics.get("validation_domain", {}).get("load_family", ""),
            }
        )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def write_row_comparison_csv(
    rows: Iterable[tuple[int, Mapping[str, Any]]],
    output_path: str | Path,
    config: S3SolverConfig,
    input_mapper: Any = row_to_s3_input,
    solver: Any = solve_s3_panel,
    mode_convergence_sample_size: int | None = None,
) -> Path:
    """Write a compact generic row-level PULS/solver comparison CSV."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_index",
        "source",
        "ship_line",
        "panel_family",
        "support",
        "stiffener_type",
        "pressure",
        "puls_buckling_uf",
        "solver_buckling_uf",
        "solver_elastic_buckling_uf",
        "buckling_signed_error",
        "buckling_abs_error",
        "puls_ultimate_uf",
        "solver_ultimate_uf",
        "ultimate_signed_error",
        "ultimate_abs_error",
        "valid",
        "invalid_reason",
        "buckling_strength_control",
        "elastic_failure_family",
        "confidence",
        "confidence_reasons",
        "mode_convergence_max_relative_drift",
        "load_family",
        "puls_manual_reference",
        "residual_cluster",
    ]
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for emitted_index, (row_index, row) in enumerate(rows, start=1):
            row_config = config
            if (
                mode_convergence_sample_size is not None
                and config.check_mode_convergence
                and emitted_index > mode_convergence_sample_size
            ):
                row_config = replace(config, check_mode_convergence=False)
            try:
                result = solver(input_mapper(row), row_config)
            except (TypeError, ValueError) as exc:
                result = _invalid_result("row-error", {"error": str(exc)})
            expected_buckling = _optional_float(row.get("Buckling Actual usage Factor inc NaN"))
            expected_ultimate = _optional_float(row.get("Ultimate Actual usage Factor inc NaN"))
            buckling = result.diagnostics.get("buckling", {}) if result.valid else {}
            buckling_strength = result.diagnostics.get("buckling_strength", {}) if result.valid else {}
            solver_buckling = result.buckling_usage_factor
            solver_ultimate = result.ultimate_usage_factor
            buckling_signed_error = (
                None
                if expected_buckling is None or solver_buckling is None
                else solver_buckling - expected_buckling
            )
            ultimate_signed_error = (
                None
                if expected_ultimate is None or solver_ultimate is None
                else solver_ultimate - expected_ultimate
            )
            failure_family = buckling.get("critical_failure_family", "")
            pressure_key = "nonzero" if (_optional_float(row.get("Pressure (fixed)")) or 0.0) > 0.0 else "zero"
            load_family = result.diagnostics.get("validation_domain", {}).get("load_family", "")
            manual_key = _puls_manual_limit_key(result)
            writer.writerow(
                {
                "row_index": row_index,
                "source": row.get("_source_file", ""),
                "ship_line": row.get("_ship_line", ""),
                "panel_family": row.get("Panel family", "S3"),
                "support": row.get("In-plane support", ""),
                "stiffener_type": row.get("Stiffener type", row.get("Panel family", "")),
                "pressure": row.get("Pressure (fixed)", ""),
                "puls_buckling_uf": "" if expected_buckling is None else expected_buckling,
                "solver_buckling_uf": "" if solver_buckling is None else solver_buckling,
                "solver_elastic_buckling_uf": (
                    "" if result.elastic_buckling_usage_factor is None else result.elastic_buckling_usage_factor
                ),
                "buckling_signed_error": "" if buckling_signed_error is None else buckling_signed_error,
                "buckling_abs_error": (
                    ""
                    if buckling_signed_error is None
                    else abs(buckling_signed_error)
                ),
                "puls_ultimate_uf": "" if expected_ultimate is None else expected_ultimate,
                "solver_ultimate_uf": "" if solver_ultimate is None else solver_ultimate,
                "ultimate_signed_error": "" if ultimate_signed_error is None else ultimate_signed_error,
                "ultimate_abs_error": (
                    ""
                    if ultimate_signed_error is None
                    else abs(ultimate_signed_error)
                ),
                "valid": result.valid,
                "invalid_reason": result.invalid_reason or "",
                "buckling_strength_control": buckling_strength.get("controlling_limit", ""),
                "elastic_failure_family": failure_family,
                "confidence": result.confidence,
                "confidence_reasons": ";".join(result.confidence_reasons),
                "mode_convergence_max_relative_drift": result.diagnostics.get(
                    "mode_convergence",
                    {},
                ).get("max_relative_drift", ""),
                "load_family": load_family,
                "puls_manual_reference": manual_key,
                "residual_cluster": "|".join(
                    (
                        str(failure_family),
                        str(row.get("Stiffener type", row.get("Panel family", "")) or "missing"),
                        str(row.get("In-plane support", "") or "missing"),
                        pressure_key,
                        str(load_family),
                    )
                ),
                }
            )
    return output


def _load_baseline(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    baseline_path = Path(path)
    if not baseline_path.exists():
        return {}
    with baseline_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _baseline_from_reports(reports: Mapping[str, BenchmarkReport]) -> dict[str, Any]:
    return {
        name: {
            "buckling": report.buckling,
            "ultimate": report.ultimate,
            "elastic_buckling": report.elastic_buckling,
            "validity_confusion": report.validity_confusion,
            "uf_order_violations": report.uf_order_violations,
            "confidence_counts": report.confidence_counts,
            "mode_convergence_summary": report.mode_convergence_summary,
            "sample_manifest": report.sample_manifest,
            "conservative_error_summary": report.conservative_error_summary,
            "nonconservative_error_summary": report.nonconservative_error_summary,
            "residual_clusters": report.residual_clusters,
        }
        for name, report in reports.items()
    }


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output


def _csr_label(value: Any) -> int | None:
    parsed = _optional_float(value)
    if parsed is not None:
        return 1 if parsed == 1.0 else 0
    text = str(value or "").strip().lower()
    if text == "ok":
        return 1
    if text == "not ok":
        return 0
    return None


def _csr_update_confusion(confusion: dict[str, int], predicted: int | None, target: int | None) -> None:
    if target is None:
        confusion["unknown_target"] += 1
    elif predicted is None:
        confusion["unknown_predicted"] += 1
    elif predicted == 1 and target == 1:
        confusion["true_positive"] += 1
    elif predicted == 1 and target == 0:
        confusion["false_positive"] += 1
    elif predicted == 0 and target == 1:
        confusion["false_negative"] += 1
    else:
        confusion["true_negative"] += 1


def _csr_confusion_summary(confusion: Mapping[str, int]) -> dict[str, Any]:
    tp = int(confusion.get("true_positive", 0))
    tn = int(confusion.get("true_negative", 0))
    fp = int(confusion.get("false_positive", 0))
    fn = int(confusion.get("false_negative", 0))
    n = tp + tn + fp + fn
    return {
        **{key: int(value) for key, value in confusion.items()},
        "rows_with_known_labels": n,
        "accuracy": (tp + tn) / n if n else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
    }


def _u3_training_row_to_input(row: Mapping[str, Any]) -> U3PanelInput:
    return U3PanelInput(
        length=_float_from_row(row, "Length of panel"),
        width=_float_from_row(row, "Stiffener spacing"),
        plate_thickness=_float_from_row(row, "Plate thick."),
        yield_stress_plate=_float_from_row(row, "Yield stress plate"),
        axial_stress_1=_float_from_row(row, "Axial stress"),
        axial_stress_2=_float_from_row(row, "Axial stress"),
        transverse_stress_1=_float_from_row(row, "Trans. stress 1"),
        transverse_stress_2=_float_from_row(row, "Trans. stress 2"),
        shear_stress=_float_from_row(row, "Shear stress"),
        pressure=_float_from_row(row, "Pressure (fixed)"),
        in_plane_support=str(row.get("In-plane support", "")).strip(),
    )


def _csr_mismatch_example(
    row: Mapping[str, Any],
    component: str,
    predicted: int | None,
    target: int | None,
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    values = diagnostics.get("values", {})
    return {
        "row_index": row.get("", ""),
        "component": component,
        "stiffener_type": row.get("Stiffener type", "U3"),
        "target": target,
        "predicted": predicted,
        "length": row.get("Length of panel", ""),
        "width_or_spacing": row.get("Stiffener spacing", ""),
        "plate_thickness": row.get("Plate thick.", ""),
        "yield_stress_plate": row.get("Yield stress plate", ""),
        "stiffener_height": row.get("Stiff. Height", ""),
        "web_thickness": row.get("Web thick.", ""),
        "flange_width": row.get("Flange width", ""),
        "flange_thickness": row.get("Flange thick.", ""),
        "values": values,
    }


def compare_csr_training_sets(
    sp_csv: str | Path = DEFAULT_CSR_SP_TRAINING_CSV,
    up_csv: str | Path = DEFAULT_CSR_UP_TRAINING_CSV,
    output_dir: str | Path | None = "reports",
    max_examples_per_component: int = 25,
) -> dict[str, Any]:
    """Compare equation-based CSR diagnostics with recorded PULS CSR training labels."""

    components = {
        "plate": (0, "CSR plate cl"),
        "web": (1, "CSR web cl"),
        "web_flange": (2, "CSR web flange cl"),
        "flange": (3, "CSR flange cl"),
    }
    summary: dict[str, Any] = {
        "sp_csv": str(sp_csv),
        "up_csv": str(up_csv),
        "basis": {
            "source": CSR_RULE_REFERENCE["source"],
            "note": "training labels are recorded PULS CSR-Tank requirement outputs; equations are not ML fitted",
        },
        "components": {},
        "mismatch_examples": [],
    }
    raw_confusions = {
        name: {
            "true_positive": 0,
            "true_negative": 0,
            "false_positive": 0,
            "false_negative": 0,
            "unknown_target": 0,
            "unknown_predicted": 0,
        }
        for name in ("sp_plate", "sp_web", "sp_web_flange", "sp_flange", "up_plate")
    }
    examples_seen: dict[str, int] = {name: 0 for name in raw_confusions}

    with Path(sp_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            panel = row_to_s3_input(row)
            diagnostics = calculate_csr_requirement(panel)
            vector = diagnostics["csr_vector"]
            for component, (index, target_column) in components.items():
                key = f"sp_{component}"
                value = vector[index]
                predicted = None if value == float("inf") else int(value)
                target = _csr_label(row.get(target_column))
                _csr_update_confusion(raw_confusions[key], predicted, target)
                if (
                    predicted is not None
                    and target is not None
                    and predicted != target
                    and examples_seen[key] < max_examples_per_component
                ):
                    summary["mismatch_examples"].append(
                        _csr_mismatch_example(row, key, predicted, target, diagnostics)
                    )
                    examples_seen[key] += 1

    with Path(up_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            panel = _u3_training_row_to_input(row)
            diagnostics = calculate_csr_requirement(panel)
            predicted = int(diagnostics["csr_vector"][0])
            target = _csr_label(row.get("CSR-Tank req cl"))
            _csr_update_confusion(raw_confusions["up_plate"], predicted, target)
            if (
                predicted is not None
                and target is not None
                and predicted != target
                and examples_seen["up_plate"] < max_examples_per_component
            ):
                summary["mismatch_examples"].append(
                    _csr_mismatch_example(row, "up_plate", predicted, target, diagnostics)
                )
                examples_seen["up_plate"] += 1

    summary["components"] = {
        name: _csr_confusion_summary(confusion)
        for name, confusion in raw_confusions.items()
    }
    known_total = sum(component["rows_with_known_labels"] for component in summary["components"].values())
    error_total = sum(
        component["false_positive"] + component["false_negative"]
        for component in summary["components"].values()
    )
    summary["overall"] = {
        "known_component_labels": known_total,
        "component_errors": error_total,
        "component_accuracy": 1.0 - error_total / known_total if known_total else None,
    }

    if output_dir is not None:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        _write_json(output / "csr_training_comparison_summary.json", summary)
        examples_path = output / "csr_training_mismatch_examples.csv"
        fieldnames = [
            "row_index",
            "component",
            "stiffener_type",
            "target",
            "predicted",
            "length",
            "width_or_spacing",
            "plate_thickness",
            "yield_stress_plate",
            "stiffener_height",
            "web_thickness",
            "flange_width",
            "flange_thickness",
            "values",
        ]
        with examples_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for example in summary["mismatch_examples"]:
                writer.writerow({**example, "values": json.dumps(example["values"], sort_keys=True)})

    return summary


def run_verification_suite(
    output_dir: str | Path = "reports",
    baseline_path: str | Path | None = DEFAULT_RELIABILITY_BASELINE,
    update_baseline: bool = False,
    check_mode_convergence: bool = True,
    csv_path: str | Path = "PULSforChatGPT.csv",
    ship_section_paths: Sequence[str | Path] = DEFAULT_SHIP_SECTION_INPUTS,
    csv_sample_method: str = CSV_SAMPLE_METHOD_STRATIFIED,
    csv_sample_size: int = DEFAULT_CSV_SAMPLE_SIZE,
    csv_sample_seed: int = DEFAULT_CSV_SAMPLE_SEED,
    csv_full: bool = False,
    csv_mode_convergence_sample_size: int = DEFAULT_CSV_MODE_CONVERGENCE_SAMPLE_SIZE,
    csv_target_valid_only: bool = False,
    csv_target_uf_min: float | None = None,
    csv_target_uf_max: float | None = None,
    csv_outlier_sample_size: int = 200,
) -> dict[str, Any]:
    """Run the combined S3/U3 verification suite and write reports."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    baseline = _load_baseline(baseline_path)
    config = _puls_comparison_config(check_mode_convergence=check_mode_convergence)
    reports: dict[str, BenchmarkReport] = {}

    reports["s3_ship_sections"] = benchmark_ship_sections(ship_section_paths, config=config)
    s3_ship_report_path = output / "verify_all_s3_ship_sections.csv"
    write_ship_section_comparison_csv(
        ship_section_paths,
        s3_ship_report_path,
        config=config,
    )

    reports["u3_ship_sections"] = benchmark_u3_ship_sections(ship_section_paths, config=config)
    write_u3_ship_section_comparison_csv(
        ship_section_paths,
        output / "verify_all_u3_ship_sections.csv",
        config=config,
    )

    selected_csv_method = CSV_SAMPLE_METHOD_FULL if csv_full else csv_sample_method
    csv_selection = select_csv_sample_indices(
        csv_path,
        sample_method=selected_csv_method,
        sample_size=None if csv_full else csv_sample_size,
        seed=csv_sample_seed,
        target_valid_only=csv_target_valid_only,
        target_uf_min=csv_target_uf_min,
        target_uf_max=csv_target_uf_max,
    )
    csv_rows = (
        iter_csv_rows(csv_path)
        if csv_selection.row_indices is None
        else iter_csv_rows(csv_path, sample_indices=csv_selection.row_indices)
    )
    reports["s3_csv_stratified"] = _benchmark_rows(
        csv_rows,
        config,
        title="Reduced S3 stratified CSV benchmark report",
        sample_manifest=csv_selection.manifest,
        mode_convergence_sample_size=csv_mode_convergence_sample_size,
    )
    write_row_comparison_csv(
        iter_csv_rows(csv_path)
        if csv_selection.row_indices is None
        else iter_csv_rows(csv_path, sample_indices=csv_selection.row_indices),
        output / "verify_all_s3_csv_stratified.csv",
        config=config,
        mode_convergence_sample_size=csv_mode_convergence_sample_size,
    )

    csv_filter_active = _csv_sampling_filter_active(
        csv_target_valid_only,
        csv_target_uf_min,
        csv_target_uf_max,
    )
    if csv_filter_active and csv_outlier_sample_size > 0 and not csv_full:
        outlier_selection = select_csv_sample_indices(
            csv_path,
            sample_method=CSV_SAMPLE_METHOD_STRATIFIED,
            sample_size=csv_outlier_sample_size,
            seed=csv_sample_seed,
            target_valid_only=csv_target_valid_only,
            target_uf_min=csv_target_uf_min,
            target_uf_max=csv_target_uf_max,
            select_filtered_out=True,
        )
        reports["s3_csv_outliers"] = _benchmark_rows(
            iter_csv_rows(csv_path, sample_indices=outlier_selection.row_indices),
            config,
            title="Reduced S3 stratified CSV outlier monitor report",
            sample_manifest=outlier_selection.manifest,
            mode_convergence_sample_size=min(
                csv_mode_convergence_sample_size,
                csv_outlier_sample_size,
            ),
        )
        write_row_comparison_csv(
            iter_csv_rows(csv_path, sample_indices=outlier_selection.row_indices),
            output / "verify_all_s3_csv_outliers.csv",
            config=config,
            mode_convergence_sample_size=min(
                csv_mode_convergence_sample_size,
                csv_outlier_sample_size,
            ),
        )

    fixture_selection = select_csv_sample_indices(
        csv_path,
        sample_method=CSV_SAMPLE_METHOD_STRATIFIED,
        sample_size=DEFAULT_CSV_FIXTURE_SAMPLE_SIZE,
        seed=csv_sample_seed,
    )
    reports["s3_csv_fixture"] = _benchmark_rows(
        iter_csv_rows(csv_path, sample_indices=fixture_selection.row_indices),
        config,
        title="Reduced S3 stratified fixture CSV benchmark report",
        sample_manifest=fixture_selection.manifest,
        mode_convergence_sample_size=min(
            csv_mode_convergence_sample_size,
            DEFAULT_CSV_FIXTURE_SAMPLE_SIZE,
        ),
    )
    write_row_comparison_csv(
        iter_csv_rows(csv_path, sample_indices=fixture_selection.row_indices),
        output / "verify_all_s3_csv_fixture.csv",
        config=config,
        mode_convergence_sample_size=min(
            csv_mode_convergence_sample_size,
            DEFAULT_CSV_FIXTURE_SAMPLE_SIZE,
        ),
    )

    baseline_available = bool(baseline)
    acceptance_thresholds: dict[str, dict[str, Any]] = {
        "u3_ship_sections": {
            "max_buckling_mae": 0.03,
            "max_ultimate_mae": 0.04,
            "max_validity_mismatches": 0,
            "max_uf_order_violations": 0,
        },
        "s3_ship_sections": {
            "max_uf_order_violations": 0,
        },
        "s3_csv_stratified": {
            "max_uf_order_violations": 0,
        },
        "s3_csv_fixture": {
            "max_uf_order_violations": 0,
        },
    }
    if "s3_csv_outliers" in reports:
        acceptance_thresholds["s3_csv_outliers"] = {
            "max_uf_order_violations": 0,
        }
    if baseline_available:
        if "u3_ship_sections" in baseline:
            acceptance_thresholds["u3_ship_sections"].update(
                {
                    "baseline_buckling_mae_delta": 1.0e-9,
                    "baseline_ultimate_mae_delta": 1.0e-9,
                }
            )
        if "s3_ship_sections" in baseline:
            acceptance_thresholds["s3_ship_sections"].update(
                {
                    "baseline_buckling_mae_delta": 0.005,
                    "baseline_ultimate_mae_delta": 0.005,
                    "baseline_validity_mismatch_delta": 0,
                }
            )
        if "s3_csv_stratified" in baseline:
            acceptance_thresholds["s3_csv_stratified"].update(
                {
                    "baseline_buckling_relative_mae_factor": 1.05,
                }
            )

    for name, report in reports.items():
        apply_acceptance_gates(
            report,
            name,
            acceptance_thresholds.get(name, {}),
            baseline,
        )

    summary = {
        "passed": all(report.passed for report in reports.values()),
        "baseline_path": str(baseline_path) if baseline_path is not None else None,
        "baseline_available": baseline_available,
        "mode_convergence_enabled": check_mode_convergence,
        "csv_sample_method": selected_csv_method,
        "csv_sample_size": None if csv_full else csv_sample_size,
        "csv_sample_seed": csv_sample_seed,
        "csv_mode_convergence_sample_size": csv_mode_convergence_sample_size,
        "csv_target_valid_only": csv_target_valid_only,
        "csv_target_buckling_uf_min": csv_target_uf_min,
        "csv_target_buckling_uf_max": csv_target_uf_max,
        "csv_outlier_sample_size": csv_outlier_sample_size,
        "s3_ship_intermediate_comparison": summarize_s3_ship_intermediate_report(s3_ship_report_path),
        "reports": {name: report.to_dict() for name, report in reports.items()},
    }
    _write_json(output / "verify_all_summary.json", summary)
    if update_baseline and baseline_path is not None:
        _write_json(baseline_path, _baseline_from_reports(reports))
    return summary


def run_full_csv_verification(
    csv_path: str | Path = "PULSforChatGPT.csv",
    output_dir: str | Path = "reports",
    baseline_path: str | Path | None = Path("reports/puls_full_csv_baseline.json"),
    update_baseline: bool = True,
) -> dict[str, Any]:
    """Run the full S3 CSV benchmark with mode convergence disabled."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _puls_comparison_config(check_mode_convergence=False)
    selection = select_csv_sample_indices(csv_path, sample_method=CSV_SAMPLE_METHOD_FULL)
    report = _benchmark_rows(
        iter_csv_rows(csv_path),
        config,
        title="Reduced S3 full CSV benchmark report",
        sample_manifest=selection.manifest,
        mode_convergence_sample_size=0,
    )
    apply_acceptance_gates(report, "s3_csv_full", {"max_uf_order_violations": 0}, {})
    write_row_comparison_csv(
        iter_csv_rows(csv_path),
        output / "verify_csv_full_rows.csv",
        config=config,
        mode_convergence_sample_size=0,
    )
    summary = {
        "passed": report.passed,
        "csv_path": str(csv_path),
        "mode_convergence_enabled": False,
        "reports": {"s3_csv_full": report.to_dict()},
    }
    _write_json(output / "verify_csv_full_summary.json", summary)
    if update_baseline and baseline_path is not None:
        _write_json(baseline_path, {"s3_csv_full": report.to_dict()})
    return summary


def run_speed_benchmark(
    csv_path: str | Path = "PULSforChatGPT.csv",
    iterations: int = 100,
) -> dict[str, Any]:
    """Return small local timing diagnostics for the runtime solver."""

    clock = __import__("time").perf_counter
    s3_panel = None
    for _, row in iter_csv_rows(csv_path, limit=500):
        try:
            candidate = row_to_s3_input(row)
            if solve_s3_panel(candidate, S3SolverConfig(check_mode_convergence=False)).valid:
                s3_panel = candidate
                break
        except Exception:
            continue
    if s3_panel is None:
        raise RuntimeError("no valid S3 panel found for speed benchmark")

    u3_panel = U3PanelInput(
        length=3000.0,
        width=750.0,
        plate_thickness=12.0,
        yield_stress_plate=355.0,
        axial_stress_1=100.0,
        axial_stress_2=100.0,
        transverse_stress_1=80.0,
        transverse_stress_2=80.0,
        shear_stress=20.0,
        pressure=0.1,
        in_plane_support="Integrated",
        rotational_support_1="SS",
        rotational_support_2="SS",
    )
    configs = {
        "full": S3SolverConfig(check_mode_convergence=False),
        "minimal": S3SolverConfig(
            check_mode_convergence=False,
            include_solver_diagnostics=False,
        ),
    }

    class _SpeedAnyStructurePart:
        def __init__(self, axial_stress: float = 60.0, method: str = "buckling") -> None:
            self.span = s3_panel.length / 1000.0
            self.spacing = s3_panel.stiffener_spacing
            self.t = s3_panel.plate_thickness
            self.hw = s3_panel.stiffener_height
            self.tw = s3_panel.web_thickness
            self.b = s3_panel.flange_width
            self.tf = s3_panel.flange_thickness
            self.mat_yield = s3_panel.yield_stress_plate * 1.0e6
            self.sigma_x1 = axial_stress
            self.sigma_x2 = axial_stress
            self.sigma_y1 = s3_panel.transverse_stress_1
            self.sigma_y2 = s3_panel.transverse_stress_2
            self.tau_xy = s3_panel.shear_stress
            self.mat_factor = 1.15
            self.corrosion_addition_mm = 0.0
            self._method = method

        def get_puls_sp_or_up(self) -> str:
            return "SP"

        def get_puls_boundary(self) -> str:
            return {
                "Integrated": "Int",
                "Girder - long": "GL",
                "Girder - trans": "GT",
            }.get(s3_panel.in_plane_support, "Int")

        def get_stiffener_type(self) -> str:
            return {
                "T-bar": "T",
                "Angle": "L",
                "Flatbar": "FB",
            }.get(s3_panel.stiffener_type, s3_panel.stiffener_type)

        def get_puls_stf_end(self) -> str:
            return "C" if s3_panel.stiffener_boundary == "Cont" else "S"

        def get_puls_method(self) -> str:
            return self._method

    class _SpeedAnyStructure:
        def __init__(self, axial_stress: float = 60.0, method: str = "buckling") -> None:
            self.Plate = _SpeedAnyStructurePart(axial_stress=axial_stress, method=method)
            self.Stiffener = _SpeedAnyStructurePart(axial_stress=axial_stress, method=method)
            self.E = s3_panel.elastic_modulus * 1.0e6
            self.v = s3_panel.poisson_ratio

    anystructure_full = _SpeedAnyStructure(axial_stress=max(s3_panel.axial_stress, 60.0), method="ultimate")
    anystructure_reject = _SpeedAnyStructure(axial_stress=900.0, method="buckling")
    anystructure_batch = [
        (anystructure_reject, None, 0.0),
        (anystructure_reject, None, 0.0),
        (anystructure_full, None, 0.0),
        (anystructure_full, None, 0.0),
    ] * 5

    def measure(label: str, fn: Any) -> dict[str, float | int | str]:
        for _ in range(5):
            fn()
        samples = []
        for _ in range(iterations):
            start = clock()
            fn()
            samples.append(clock() - start)
        return {
            "label": label,
            "iterations": iterations,
            "mean_seconds": statistics.mean(samples),
            "median_seconds": statistics.median(samples),
            "p95_seconds": _percentile(samples, 0.95),
            "min_seconds": min(samples),
            "max_seconds": max(samples),
        }

    return {
        "s3_full": measure("s3_full", lambda: solve_s3_panel(s3_panel, configs["full"])),
        "s3_minimal": measure("s3_minimal", lambda: solve_s3_panel(s3_panel, configs["minimal"])),
        "u3_full": measure("u3_full", lambda: solve_u3_panel(u3_panel, configs["full"])),
        "u3_minimal": measure("u3_minimal", lambda: solve_u3_panel(u3_panel, configs["minimal"])),
        "anystructure_s3_full_vector": measure(
            "anystructure_s3_full_vector",
            lambda: predict_anystructure_uf_with_acceptance(
                anystructure_full,
                selected_method="ultimate",
            ),
        ),
        "anystructure_s3_buckling_early_reject": measure(
            "anystructure_s3_buckling_early_reject",
            lambda: predict_anystructure_uf_with_acceptance(
                anystructure_reject,
                selected_method="buckling",
            ),
        ),
        "anystructure_s3_batch_mixed_20": measure(
            "anystructure_s3_batch_mixed_20",
            lambda: predict_anystructure_uf_batch(anystructure_batch, cache={}),
        ),
    }


def _benchmark_command(args: argparse.Namespace) -> int:
    config = _puls_comparison_config(
        max_load_factor=args.max_load_factor,
        use_effective_stiffener_width=args.effective_stiffener_width,
    )
    report = benchmark_csv(
        args.csv,
        config=config,
        limit=args.limit,
        fixture=args.fixture,
        sample_method=args.csv_sample_method,
        sample_size=args.csv_sample_size,
        sample_seed=args.csv_sample_seed,
        target_valid_only=args.csv_target_valid_only,
        target_uf_min=args.csv_target_uf_min,
        target_uf_max=args.csv_target_uf_max,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(report.format_text())
    return 0


def _ship_section_command(args: argparse.Namespace) -> int:
    config = _puls_comparison_config(
        max_load_factor=args.max_load_factor,
        use_effective_stiffener_width=args.effective_stiffener_width,
    )
    report = benchmark_ship_sections(args.input, config=config, limit=args.limit)
    if args.output_csv:
        write_ship_section_comparison_csv(
            args.input,
            args.output_csv,
            config=config,
            limit=args.limit,
        )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(report.format_text())
    return 0


def _u3_ship_section_command(args: argparse.Namespace) -> int:
    config = _puls_comparison_config(
        max_load_factor=args.max_load_factor,
    )
    report = benchmark_u3_ship_sections(args.input, config=config, limit=args.limit)
    if args.output_csv:
        write_u3_ship_section_comparison_csv(
            args.input,
            args.output_csv,
            config=config,
            limit=args.limit,
        )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(report.format_text())
    return 0


def _verify_all_command(args: argparse.Namespace) -> int:
    summary = run_verification_suite(
        output_dir=args.output_dir,
        baseline_path=args.baseline,
        update_baseline=args.update_baseline,
        check_mode_convergence=not args.no_mode_convergence,
        csv_path=args.csv,
        ship_section_paths=args.input,
        csv_sample_method=args.csv_sample_method,
        csv_sample_size=args.csv_sample_size,
        csv_sample_seed=args.csv_sample_seed,
        csv_full=args.csv_full,
        csv_mode_convergence_sample_size=args.csv_mode_convergence_sample_size,
        csv_target_valid_only=args.csv_target_valid_only,
        csv_target_uf_min=args.csv_target_uf_min,
        csv_target_uf_max=args.csv_target_uf_max,
        csv_outlier_sample_size=args.csv_outlier_sample_size,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(f"Verification passed: {summary['passed']}")
        print(f"Summary JSON: {Path(args.output_dir) / 'verify_all_summary.json'}")
        for name, report in summary["reports"].items():
            print(
                f"{name}: passed={report['passed']} "
                f"buckling_mae={report['buckling']['mean_absolute_error']} "
                f"ultimate_mae={report['ultimate']['mean_absolute_error']} "
                f"confidence={report['confidence_counts']}"
            )
    return 0 if summary["passed"] else 1


def _verify_csv_full_command(args: argparse.Namespace) -> int:
    summary = run_full_csv_verification(
        csv_path=args.csv,
        output_dir=args.output_dir,
        baseline_path=args.baseline,
        update_baseline=not args.no_update_baseline,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        report = summary["reports"]["s3_csv_full"]
        print(f"Full CSV verification passed: {summary['passed']}")
        print(f"Summary JSON: {Path(args.output_dir) / 'verify_csv_full_summary.json'}")
        print(
            "s3_csv_full: "
            f"buckling_mae={report['buckling']['mean_absolute_error']} "
            f"ultimate_mae={report['ultimate']['mean_absolute_error']} "
            f"rows={report['rows']}"
        )
    return 0 if summary["passed"] else 1


def _speed_benchmark_command(args: argparse.Namespace) -> int:
    result = run_speed_benchmark(args.csv, iterations=args.iterations)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _verify_csr_training_command(args: argparse.Namespace) -> int:
    summary = compare_csr_training_sets(
        sp_csv=args.sp_csv,
        up_csv=args.up_csv,
        output_dir=args.output_dir,
        max_examples_per_component=args.max_examples,
    )
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print("CSR training comparison")
        print(f"Summary JSON: {Path(args.output_dir) / 'csr_training_comparison_summary.json'}")
        print(f"Mismatch examples CSV: {Path(args.output_dir) / 'csr_training_mismatch_examples.csv'}")
        print(
            "Overall: "
            f"accuracy={summary['overall']['component_accuracy']:.6f} "
            f"errors={summary['overall']['component_errors']} "
            f"labels={summary['overall']['known_component_labels']}"
        )
        for name, component in summary["components"].items():
            print(
                f"{name}: accuracy={component['accuracy']:.6f} "
                f"fp={component['false_positive']} fn={component['false_negative']} "
                f"known={component['rows_with_known_labels']}"
            )
    return 0


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reduced semi-analytical PULS S3/U3 calculations")
    subparsers = parser.add_subparsers(dest="command", required=True)
    benchmark = subparsers.add_parser("benchmark", help="Compare S3 results with a PULS CSV export")
    benchmark.add_argument("--csv", default="PULSforChatGPT.csv", help="PULS CSV path")
    benchmark.add_argument("--limit", type=int, default=None, help="Read only the first N selected CSV rows")
    benchmark.add_argument("--fixture", action="store_true", help="Use the deterministic stratified fixture sample")
    benchmark.add_argument(
        "--csv-sample-method",
        choices=(CSV_SAMPLE_METHOD_FIRST_N, CSV_SAMPLE_METHOD_STRATIFIED, CSV_SAMPLE_METHOD_FULL),
        default=None,
        help="CSV row selection method",
    )
    benchmark.add_argument(
        "--csv-sample-size",
        type=int,
        default=DEFAULT_CSV_SAMPLE_SIZE,
        help="Number of rows for stratified CSV sampling",
    )
    benchmark.add_argument(
        "--csv-sample-seed",
        type=int,
        default=DEFAULT_CSV_SAMPLE_SEED,
        help="Seed for deterministic shuffled CSV sampling",
    )
    benchmark.add_argument(
        "--csv-target-valid-only",
        action="store_true",
        help="Sample only CSV rows with numeric PULS buckling and ultimate UF targets",
    )
    benchmark.add_argument(
        "--csv-target-uf-min",
        type=float,
        default=None,
        help="Minimum target PULS buckling UF for sampled CSV rows",
    )
    benchmark.add_argument(
        "--csv-target-uf-max",
        type=float,
        default=None,
        help="Maximum target PULS buckling UF for sampled CSV rows",
    )
    benchmark.add_argument("--json", action="store_true", help="Print JSON instead of the text report")
    benchmark.add_argument(
        "--effective-stiffener-width",
        action="store_true",
        help="Apply length-based effective attached-plate width in stiffener yield and column checks",
    )
    benchmark.add_argument(
        "--max-load-factor",
        type=float,
        default=S3SolverConfig.max_load_factor,
        help="Maximum continuation factor for the benchmark solve",
    )
    benchmark.set_defaults(run=_benchmark_command)

    ship_section = subparsers.add_parser(
        "ship-section",
        help="Compare S3 results with an ANYstructure ship-section dictionary export",
    )
    ship_section.add_argument(
        "--input",
        nargs="+",
        default=[r"C:\Github\ANYstructure\anystruct\ship_section_example.txt"],
        help="ANYstructure ship-section export path(s)",
    )
    ship_section.add_argument("--limit", type=int, default=None, help="Read only the first N S3 rows")
    ship_section.add_argument("--json", action="store_true", help="Print JSON instead of the text report")
    ship_section.add_argument("--output-csv", default=None, help="Write row-level comparison CSV")
    ship_section.add_argument(
        "--effective-stiffener-width",
        action="store_true",
        help="Apply length-based effective attached-plate width in stiffener yield and column checks",
    )
    ship_section.add_argument(
        "--max-load-factor",
        type=float,
        default=S3SolverConfig.max_load_factor,
        help="Maximum continuation factor for the benchmark solve",
    )
    ship_section.set_defaults(run=_ship_section_command)

    u3_ship_section = subparsers.add_parser(
        "u3-ship-section",
        help="Compare U3 results with an ANYstructure ship-section dictionary export",
    )
    u3_ship_section.add_argument(
        "--input",
        nargs="+",
        default=[r"C:\Github\ANYstructure\anystruct\ship_section_example.txt"],
        help="ANYstructure ship-section export path(s)",
    )
    u3_ship_section.add_argument("--limit", type=int, default=None, help="Read only the first N U3 rows")
    u3_ship_section.add_argument("--json", action="store_true", help="Print JSON instead of the text report")
    u3_ship_section.add_argument("--output-csv", default=None, help="Write row-level comparison CSV")
    u3_ship_section.add_argument(
        "--max-load-factor",
        type=float,
        default=S3SolverConfig.max_load_factor,
        help="Maximum continuation factor for the benchmark solve",
    )
    u3_ship_section.set_defaults(run=_u3_ship_section_command)

    verify_all = subparsers.add_parser(
        "verify-all",
        help="Run S3/U3 verification, write row CSVs, and apply reliability acceptance gates",
    )
    verify_all.add_argument("--csv", default="PULSforChatGPT.csv", help="PULS CSV path")
    verify_all.add_argument(
        "--input",
        nargs="+",
        default=list(DEFAULT_SHIP_SECTION_INPUTS),
        help="ANYstructure ship-section export path(s)",
    )
    verify_all.add_argument("--output-dir", default="reports", help="Directory for verification reports")
    verify_all.add_argument(
        "--baseline",
        default=str(DEFAULT_RELIABILITY_BASELINE),
        help="Baseline JSON used for regression gates",
    )
    verify_all.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write the current verification metrics to the baseline JSON path",
    )
    verify_all.add_argument(
        "--no-mode-convergence",
        action="store_true",
        help="Disable refined-basis mode convergence checks during verification",
    )
    verify_all.add_argument(
        "--csv-sample-method",
        choices=(CSV_SAMPLE_METHOD_STRATIFIED, CSV_SAMPLE_METHOD_FULL),
        default=CSV_SAMPLE_METHOD_STRATIFIED,
        help="CSV row selection method for the S3 CSV verification gate",
    )
    verify_all.add_argument(
        "--csv-sample-size",
        type=int,
        default=DEFAULT_CSV_SAMPLE_SIZE,
        help="Number of CSV rows for deterministic stratified sampling",
    )
    verify_all.add_argument(
        "--csv-sample-seed",
        type=int,
        default=DEFAULT_CSV_SAMPLE_SEED,
        help="Seed for deterministic shuffled CSV sampling",
    )
    verify_all.add_argument(
        "--csv-full",
        action="store_true",
        help="Use all CSV rows in verify-all instead of the stratified sample",
    )
    verify_all.add_argument(
        "--csv-mode-convergence-sample-size",
        type=int,
        default=DEFAULT_CSV_MODE_CONVERGENCE_SAMPLE_SIZE,
        help="Number of sampled CSV rows that run refined-basis mode convergence checks",
    )
    verify_all.add_argument(
        "--csv-target-valid-only",
        action="store_true",
        help="Sample only CSV rows with numeric PULS buckling and ultimate UF targets",
    )
    verify_all.add_argument(
        "--csv-target-uf-min",
        type=float,
        default=None,
        help="Minimum target PULS buckling UF for sampled CSV rows",
    )
    verify_all.add_argument(
        "--csv-target-uf-max",
        type=float,
        default=None,
        help="Maximum target PULS buckling UF for sampled CSV rows",
    )
    verify_all.add_argument(
        "--csv-outlier-sample-size",
        type=int,
        default=200,
        help="Additional stratified monitor sample from rows excluded by the CSV target UF filter",
    )
    verify_all.add_argument("--json", action="store_true", help="Print JSON instead of text summary")
    verify_all.set_defaults(run=_verify_all_command)

    verify_csv_full = subparsers.add_parser(
        "verify-csv-full",
        help="Run the full S3 CSV benchmark with mode convergence disabled",
    )
    verify_csv_full.add_argument("--csv", default="PULSforChatGPT.csv", help="PULS CSV path")
    verify_csv_full.add_argument("--output-dir", default="reports", help="Directory for verification reports")
    verify_csv_full.add_argument(
        "--baseline",
        default="reports/puls_full_csv_baseline.json",
        help="Full CSV baseline JSON path",
    )
    verify_csv_full.add_argument(
        "--no-update-baseline",
        action="store_true",
        help="Do not write the full CSV baseline JSON",
    )
    verify_csv_full.add_argument("--json", action="store_true", help="Print JSON instead of text summary")
    verify_csv_full.set_defaults(run=_verify_csv_full_command)

    speed = subparsers.add_parser(
        "speed-benchmark",
        help="Run a small local S3/U3 runtime speed benchmark",
    )
    speed.add_argument("--csv", default="PULSforChatGPT.csv", help="PULS CSV path for an S3 sample")
    speed.add_argument("--iterations", type=int, default=100, help="Timing iterations per case")
    speed.set_defaults(run=_speed_benchmark_command)

    csr_training = subparsers.add_parser(
        "verify-csr-training",
        help="Compare equation-based CSR checks with recorded PULS CSR training labels",
    )
    csr_training.add_argument(
        "--sp-csv",
        default=str(DEFAULT_CSR_SP_TRAINING_CSV),
        help="CSR-labeled stiffened-panel training CSV",
    )
    csr_training.add_argument(
        "--up-csv",
        default=str(DEFAULT_CSR_UP_TRAINING_CSV),
        help="CSR-labeled unstiffened-panel training CSV",
    )
    csr_training.add_argument("--output-dir", default="reports", help="Directory for CSR comparison reports")
    csr_training.add_argument(
        "--max-examples",
        type=int,
        default=25,
        help="Maximum mismatch examples to store per CSR component",
    )
    csr_training.add_argument("--json", action="store_true", help="Print JSON instead of the text summary")
    csr_training.set_defaults(run=_verify_csr_training_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_argument_parser()
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
