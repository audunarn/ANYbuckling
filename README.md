# ANYbuckling

Buckling of stiffened flat panels, cylinders and curved plates according
to DNV standards.

ANYbuckling is the standalone calculation engine extracted from
[ANYstructure](https://github.com/audunarn/ANYstructure). It has no GUI
and only depends on numpy and scipy.

## Calculation methods

| Method | Standard | Entry point |
|---|---|---|
| Prescriptive flat-plate buckling | DNV-RP-C201 | `anybuckling.FlatStru` |
| A plate panel of a larger structure: which checks apply, what is refused | DNV-RP-C201, or semi-analytical S3/U3 | `anybuckling.panels` |
| Prescriptive cylinder / curved plate buckling | DNV-RP-C202 | `anybuckling.CylStru` |
| Semi-analytical stiffened/unstiffened panel (S3/U3) | PULS-type ultimate capacity | `anybuckling.semianalytical` |
| DNV PULS Excel runner (optional, licensed sheet required) | PULS | `anybuckling.puls.PULSpanel` |

The ML-based buckling predictions available in ANYstructure are *not*
part of this package.

## Installation

```bash
pip install ANYbuckling
```

Optional extras:

```bash
pip install ANYbuckling[excel]   # xlwings, needed only for the PULS Excel runner
```

## Quick start

### Flat stiffened panel (DNV-RP-C201, prescriptive)

```python
from anybuckling import FlatStru

panel = FlatStru('Flat plate, stiffened')
panel.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
panel.set_plate_geometry(spacing=680, thickness=12, span=3300)
panel.set_stresses(pressure=0.01, sigma_x1=50, sigma_x2=50,
                   sigma_y1=100, sigma_y2=100, tau_xy=5)
panel.set_stiffener(hw=260, tw=12, bf=49, tf=28, stf_type='bulb', spacing=680)
panel.set_buckling_parameters(calculation_method='DNV-RP-C201 - prescriptive',
                              buckling_acceptance='ultimate')

results = panel.get_buckling_results()
print(results['Plate']['Plate buckling'])          # plate UF
print(results['Stiffener'])                        # stiffener UFs
```

Domains: `'Flat plate, unstiffened'`, `'Flat plate, stiffened'` and
`'Flat plate, stiffened with girder'`. Switch `calculation_method` to
`'SemiAnalytical S3/U3'` to run the same panel through the
semi-analytical solver.

The SemiAnalytical result also holds `'plate lateral pressure UF'` and
`'plate lateral pressure OK'`: plate bending between stiffeners under lateral
pressure (DNV-RP-C201 clause 5). Like PULS, the buckling and ultimate UFs do
not include it, so check it in addition to them. With lateral pressure and
`material_factor != 1` the UFs are the larger of `raw UF * gamma_M` and the UF
solved with `fy / gamma_M`, because the pressure is held fixed in the solve.

Continuous stiffeners with lateral pressure: a flange that yields passes bending
moment on along the span, from the frame to midspan or back, as far as the
rest of the section and the plate can take it. The ultimate UF is therefore
lower than at first yield; the pressure alone must still be carried elastically.
The ultimate UF also asks whether the plate between the stiffeners carries the
pressure together with the in-plane stresses (yield lines, von Mises). Where
this governs, `collapse_state` is `'plate-under-pressure'`. Strips of the plate
that hang between the stiffeners count as carrying the pressure, whatever their
deflection. Above about the plastic load of the plate strip,
`4 fy (t / s)^2`, the UF can therefore be too low: by up to 26 % against shell
models. It was also up to 36 % too high. Continuous panels above that
pressure get low confidence, with the reason
`pressure-above-plastic-capacity-of-plate`.

Sniped stiffeners (`set_puls_parameters(stiffener_end='Sniped')`): the axial
force enters through the plate alone, and its eccentricity bends the stiffener.
By default (`'mechanical'`) transverse stress and shear are the applied ones.
`set_puls_parameters(sniped_stress_convention='puls')` multiplies them by total
area / plate area in the ultimate UF, as PULS does; this has no mechanical
derivation, but use it to compare with PULS. `'sniped stress convention'` in the
result tells which one was used. The elastic buckling UF always uses the applied
stresses. With `'mechanical'` the check of the plate also counts the bending of its
buckles, with the split between twist and bending that is best for the plate.
Against 48 nonlinear shell models the UF was 0.95 to 1.42 times that at the
maximum load (`'puls'`: 0.93 to 1.75).
The eccentricity acts over the whole span, so the plate carries 1.3 to 2 times the
mean axial stress. The ultimate UF includes buckling of the plate under that
stress, always with the applied transverse and shear stress; the elastic buckling
UF does not. It also bends the stiffener flange into
tension, which is counted in the check of tripping.

The torsional buckling strength of stiffeners (RP-C201 sec. 7.5.2) uses
`beta = 1.0`. The standard also allows eq. (7.35), which gives a higher strength,
"for stocky plates", without defining them. Choose it with
`set_buckling_parameters(torsional_buckling_beta='eq. 7.35 (stocky plates)')`; it
is not used when the spacing is larger than the span. Versions up to 0.1.3 always
used (7.35). `results['Local buckling']['Torsional buckling beta']` states which
one was used, or `'not calculated'` if the shear capacity of the stiffener is
exceeded; optimising runs do not give it.

With sniped stiffeners (`stiffener_support='Sniped'`) the RP-C201 result also
holds `results['Local buckling']['Sniped end plate yield']`: where a sniped
stiffener ends, the plate alone carries the axial force, so the von Mises stress
of `N_Sd / (s t)`, the transverse stress at either end and the shear stress is
checked against `fy / gamma_M`. RP-C201 has no equation for this. The value is
not part of any plate, stiffener or girder usage factor, so check it in addition
to them. It is not given by optimising runs (`plate_buckling(optimizing=True)`).

### Input handling

- `set_stiffener(spacing=...)` can be omitted; the plate spacing is used. A
  different value is replaced by the plate spacing, with a `UserWarning`.
- An option omitted in a later call keeps its earlier value (first use: the
  default): all of `set_buckling_parameters`, `set_puls_parameters`,
  `set_fixation_parameters`, `set_material` and the `CylStru` settings. A new
  geometry, section or load call still defines that complete set.
- Input is set through the setters; changing the internal objects directly is
  not supported and may not be picked up.
- An explicit `spacing` in `set_ring_stiffener` / `set_ring_girder` that differs
  from `distance_between_rings` gives a `UserWarning`; the latter is used.
- Section setters may be called before geometry, material and loads. Evaluation
  raises `ValueError` naming the setters that are still missing.
- Flat bars (`stf_type='FB'`) have no flange; `bf` and `tf` are ignored.
- Force loads on a `CylStru` are converted with the current geometry, also if
  it changes after the loads were set.
- Setters raise `ValueError` for non-finite numbers and physically invalid
  values. Flat-panel pressure is positive; choose the loaded side with
  `pressure_side`.

### A panel of a larger structure (DNV-RP-C201 or semi-analytical)

`anybuckling.panels` decides how a panel is checked from what holds its edges: a
plate, a girder, a stiffener or nothing. Units are N, m and Pa, and compression
is positive.

```python
from anybuckling.panels import EdgeStiffener, Panel, PanelLoad, StiffenerSection, check_panel

tee = StiffenerSection('T', hw=0.200, tw=0.008, bf=0.100, tf=0.010)
stiffener = EdgeStiffener(tee, other_width=0.7, continues=(True, False))
panel = Panel(length=3.0, width=0.7, thickness=0.012, ends=('girder', 'plate'),
              sides=(stiffener, stiffener), E=210e9, nu=0.3, fy=355e6)
result, = check_panel(panel, [PanelLoad(sigma_x=(80e6, 10e6, 0), sigma_y=5e6, pressure=0.018e6)])
print(result.passed, result.uf, result.governing, result.clause, result.notes)
```

- A stress is a mean, or (mean, change over the length, change over the width).
- A stiffener that does not go on past both ends is calculated as continuous and
  as sniped; the higher usage factor counts.
- A free short edge is calculated as held, with a note: that is not safe where
  the structure really ends. These are refused, with a code, a reason and the
  clause if there is one: a free long edge, a stiffener that nothing
  carries, a span shorter than the spacing (3.6) and webs and flanges beyond
  9.1.1. The web limit (9.2) is also used for flat bars.
- `checks` holds every usage factor by name, `CLAUSES` the clause of each name.
  Girders are not checked; `not_checked` says so.
- The stress along a stiffener must not contain its own bending between its supports
  under the pressure; RP-C201 adds that moment itself.
- `check_panels` takes many panels with their load cases.

`check_panel(panel, loads, method=SEMI_ANALYTICAL)` uses the semi-analytical method
instead; `RP_C201` is the default. `result.method` and `result.edition` name the
method. What it does not cover is refused: the other method is never used instead.

- The two usage factors are not the same number. That of the semi-analytical method
  is the stresses divided by those the panel can carry, with the pressure as it
  is. It is infinite if the panel cannot carry the pressure alone.
- It has its own limits for slender stiffeners instead of 9.1.
- A panel with a free edge is refused, also a free short edge.
- It takes one stress along the stiffener. Where a normal stress or the pressure varies
  over the panel, the highest and the lowest value are solved, in every combination,
  with the highest shear.
- The plate between the stiffeners under pressure is checked with clause 5 beside it.
- Low confidence of the solver gives a warning. Where the solver says that it can
  be far on the unsafe side, a panel that would pass is refused.
- Its result jumps with the stresses (12 % has been seen). A panel that passes with
  a usage factor above 0.85 is calculated at more places inside, and has a warning.
- One load can take from less than a second to minutes.

A panel on a cylinder is checked as a flat one with the chosen method. Its length is along the axis,
its width is the arc:

```python
from anybuckling.panels import Cylinder

curved = Panel(length=4.0, width=0.785, thickness=0.022, ends=('girder', 'girder'), sides=('plate', 'plate'),
               E=210e9, nu=0.3, fy=355e6, cylinder=Cylinder(radius=6.0, axis='front'))
result, = check_panel(curved, [PanelLoad(sigma_x=97e6, sigma_y=24e6, pressure=0.161e6)])
print(result.uf, result.information)        # information: the usage factor of DNV-RP-C202
```

- `axis` is the side of the plate that the axis of the cylinder is on. With `'front'` a positive
  pressure acts from the outside.
- The pressure that counts is the pressure towards the axis minus the compression round the cylinder
  times thickness / radius: the part that the ring force carries. The rest can push outwards.
- Webs that stand towards the axis come closer to each other; flanges that do not fit there are refused.
- A plate that bulges more than its thickness between its long sides is refused, and so is
  a stiffener round the cylinder.
- With stiffeners the semi-analytical method is recommended, because DNV-RP-C201 was 29 to 87 % too
  strict in comparisons with shell models. Without stiffeners DNV-RP-C201 is recommended. The result says so.
- Without stiffeners, and with compression both along the axis and round the cylinder, DNV-RP-C201 allowed
  up to 16 % more load than the shell models carried, and up to 22 % more for a plate as long as it is wide
  (without material factor). In those models the plate continues past its edges with the same load; where it
  does not, the difference can be larger. The result has a warning if at one place in the panel both
  compressions are at least 5 % of the highest compression anywhere in the panel; the usage factor is not changed.
- The usage factor of DNV-RP-C202 is for information only. It has no bending of the stiffeners from
  the pressure. It is None where RP-C202 gives nothing.
- The shell as a whole, ring girders and columns are not checked; `not_checked` of a calculated panel says so.

### Cylinder (DNV-RP-C202)

```python
from anybuckling import CylStru

cyl = CylStru(calculation_domain='Longitudinal Stiffened shell')
cyl.set_material(mat_yield=355, emodule=210000, material_factor=1.15, poisson=0.3)
cyl.set_stresses(sasd=-137.6, tQsd=78.3, shsd=-3.9)
cyl.set_shell_geometry(radius=6500, thickness=19,
                       tot_length_of_shell=20000, distance_between_rings=3300)
cyl.set_longitudinal_stiffener(hw=232, tw=12, bf=49, tf=28, spacing=680)
cyl.set_imperfection()
cyl.set_fabrication_method()
cyl.set_end_cap_pressure_included_in_stress()
cyl.set_uls_or_als('ULS')
cyl.set_shell_buckling_parmeters()

print(cyl.get_buckling_results())
```

Domains cover unstiffened, longitudinally stiffened, ring stiffened and
orthogonally stiffened shells and panels, plus unstiffened conical
shells, with either stress or force input.

### Semi-analytical S3/U3 solver directly

```python
from anybuckling.semianalytical import row_to_s3_input, solve_s3_panel

row = {
    'Length of panel': 3300.0, 'Stiffener spacing': 680.0, 'Plate thick.': 12.0,
    'Stiffener type': 'L-bulb', 'Stiffener boundary': 'Cont',
    'Stiff. Height': 260.0, 'Web thick.': 12.0, 'Flange width': 49.0,
    'Flange thick.': 28.0, 'Yield stress plate': 355.0, 'Yield stress stiffener': 355.0,
    'Axial stress': 50.0, 'Trans. stress 1': 100.0, 'Trans. stress 2': 100.0,
    'Shear stress': 5.0, 'Pressure (fixed)': 0.01, 'In-plane support': 'Integrated',
}
result = solve_s3_panel(row_to_s3_input(row))
print(result.valid, result.buckling_usage_factor, result.ultimate_usage_factor)
```

The solver also ships a benchmark and verification CLI:

```bash
python -m anybuckling.semianalytical --help
```

## Relation to ANYstructure

The classes keep their original ANYstructure names (`Structure`,
`CalcScantlings`, `AllStructure`, `Shell`, `CylinderAndCurvedPlate`,
`PULSpanel`) because ANYstructure uses this package as a dependency. Fatigue,
load combinations, optimization, FE integration, machine-learning prediction,
and the GUI remain in ANYstructure.

## Development

```bash
pip install -e .[dev]
pytest
```

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
