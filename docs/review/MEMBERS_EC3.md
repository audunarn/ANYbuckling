# Member buckling to EN 1993-1-1:2005 — scope and verification

`anybuckling.members.check_ec3` checks one uniform steel member (beam, column or beam-column). It is separate from
the plate and shell checks in the rest of the package. A stiffener or girder that is attached to plating is not such a
member; use DNV-RP-C201 for that.

The text used is a print of BS EN 1993-1-1:2005 with the corrigenda of February 2006 and March 2009. Every equation and
table value in the code was compared with the page image, not with extracted text. Amendment A1:2014, EN 1993-1-1:2022
and the national annexes were not available. Two rules are taken from the same print of EN 1993-1-5:2006. The defaults are the recommended values; national values are entered with
`NationalValues`.

## Clauses

The last column is the printed page number of the standard.

| Subject | Clause, table, equation | Page |
|---|---|---|
| Limits: thickness, yield strength, E and G | 1.1.2, Table 3.1, 3.2.6 | 10, 26, 28 |
| Section class | 5.5.2, Table 5.2 | 40, 42-44 |
| Axial force | 6.2.4 (6.9)-(6.10) | 49 |
| Bending | 6.2.5 (6.12)-(6.14) | 50 |
| Shear limit | 6.2.6 (6.17), (6.18), (6.22); 6.2.8; 6.2.10 | 50-51, 53, 56 |
| Combined, class 1 and 2 | 6.2.9.1 (6.36)-(6.41) | 54-55 |
| Combined, class 3 | 6.2.9.2 (6.42) | 55 |
| Flexural buckling | 6.3.1.1-6.3.1.3 (6.46), (6.47), (6.49), (6.50); Tables 6.1, 6.2 | 56-59 |
| Torsional and torsional-flexural buckling | 6.3.1.4 (6.52), (6.53) | 60 |
| Lateral-torsional buckling, general | 6.3.2.1 (6.54), (6.55); 6.3.2.2 (6.56); Tables 6.3, 6.4 | 60-61 |
| Lateral-torsional buckling, rolled or equivalent welded | 6.3.2.3 (6.57), (6.58); Tables 6.5, 6.6 | 62-63 |
| Bending and axial compression | 6.3.3 (6.61), (6.62) | 64-65 |
| Interaction factors, method 2 | Annex B, Tables B.1-B.3 | 79-80 |
| Shear lag | 6.2.2.3; EN 1993-1-5 3.1, Table 3.1, (3.5) | 47; 9, 10, 13 |
| Flange-induced buckling of the web | EN 1993-1-5 8 (8.1) | 29 |

## Covered, and refused

Covered: rolled and welded doubly symmetric I-sections, round tubes and welded boxes, with axial force, end moments
about both axes and a uniform load along z; T-sections with axial force only.

Refused with a reason and without a usage factor: class 4 sections; T-sections in bending; yield strength below
215 or above 460 MPa; plates below 3 mm; buckling lengths outside 0.5 to 1.0 times the length (sway, supports between the ends);
shear above half the plastic resistance; webs that need a shear buckling check; webs too
thin to hold the compression flange in place; rolled sections outside Table 6.2;
bending about z when z is the strong axis; a load height outside the section; moments about both axes when one of them
has a small part of opposite sign over a short length.

Input that is malformed raises `MemberInputError`. So do a yield strength outside 100 to 2000 MPa, sections outside the
range in which the section constants are verified (the constructors say which), members shorter than 0.01 m or longer
than 1000 m, buckling lengths outside 0.01 to 1000 m, and forces above 1e12.
Loads below 1e-30 count as zero.

The input cannot describe concentrated loads, loads that twist the member, tapered members, holes or joints. They are
not covered, and neither is the web at supports and other points where a force is introduced.

## Choices where the standard leaves room

* The class must hold along the whole member. With axial compression, a web is worst where My is smallest. An I-section
  whose web is class 4 in pure compression is therefore refused if My is zero anywhere along the member. For the same
  reason the result can jump to a more severe class when a very small compression is added.
* The web class follows from the exact plastic stress block for the ratio of axial force to moment. Flanges count as
  uniformly compressed. So do the webs of a box that is also bent about z.
* The largest My and Mz are combined in the section check, also when they occur at different places.
* The critical moment is calculated by an energy method for the actual moment diagram and load height, not with
  tabulated factors.
* For an I-section, the first term of (6.62) uses the more severe of buckling about z and torsional buckling.
* Table 6.2 gives two limits for boxes with thick welds, on b/tf and h/tw. Here one of them is enough for the lower curve
  c, which is on the safe side.
* The combined check (6.61) and (6.62) is written for axial compression. It is also made without compression, with
  N = 0, when there are moments about both axes. Nothing else would combine lateral-torsional buckling with Mz.
* Annex B has one table for members that can twist and one for those that cannot. I-sections use the first one unless
  they are restrained. An unrestrained box always uses the larger factor of both, which is on the safe side for a box
  with a high torsional stiffness.
* Lateral-torsional buckling of a box is checked unless it is square with four equal plates, or clearly has its weaker
  axis in the plane of bending.
* Annex B has no row for round tubes. The factors for rectangular hollow sections are used, and the result says so. A tube
  has no axes of its own, so moments about y and z are checked in the direction where they are worst. With a distributed load and
  moments about both axes, Cm is 1.0.
* Shear lag in I-sections and boxes uses the lower of the factors for hogging and sagging in Table 3.1, for both
  flanges. Each part of the member in which the moment keeps its sign is checked with its own largest moment and its
  own length. A part whose moment is below 1e-6 of the largest one is ignored
  (owner decision, 2026-12-27: such a small change of sign is rounding in an analysis), and a diagram that comes within
  1e-12 of zero counts as reaching it. The length is not extended beyond an end,
  because the neighbouring span is unknown. The factor is 1.0 when half the flange width is at most 1/50 of that length.
  The whole section is then reduced by the factor, also for the axial force, and by its square for bending of an
  I-section about z. This increases the usage factor at least as much as an exact reduction of the flanges, and most of
  all for short members with a large axial force. A moment below 5 % of the largest one in the member, in a part of its
  own, may instead be carried by the web alone, with the flanges in axial stress only. Otherwise a very small moment of
  opposite sign at an end would give a very short part and a meaningless result. This is not used when there is also a
  moment about the other axis. The member is then refused if the factor for that part is below 0.5.
* The rule for thin webs, (8.1) of EN 1993-1-5, applies when a flange is compressed. In tension with bending, this is
  judged from the bending stress increased for shear lag and the axial stress of the gross section. Members whose
  flanges are only just in tension may therefore be refused.
* The torsion constant of rolled sections uses own finite-difference results for the junction of web and flange. It is
  below the exact value: by 0.4 to 1 % for ordinary proportions, and by a few per cent for very stocky sections. It is
  also up to 3 % below published tables, whose usual expression is too high for large root radii. For the other
  sections it is on the low side as well: by a few per cent for slender plates, but by much more for stocky I- and T-sections and
  for boxes with thick plates, because the junctions and the stiffness of single plates in a box are left out.
* Tension gives no credit in the lateral-torsional check.

## Verification

* `tests/test_members_sections_critical.py`: section constants against published values and finite differences;
  critical loads against a finite-element eigenvalue.
* `tests/test_members_ec3.py`: every curve, class limit, interaction factor and refusal, with separate arithmetic.
* `docs/review/checks/verify_members_ec3.py`: a second-order plastic column model with residual stresses and a bow of
  L/1000. 324 cases, of which 60 are refused as class 4. For members that fail by buckling, the
  largest of the usage factors for the plane of bending lies between 0.98 and 1.59 at the failure load of the model, so the standard is mostly on the safe side.
* `docs/review/checks/verify_members_shear_lag.py`: the increase from shear lag against exact capacities of sections with
  reduced flanges, for 1000 random I-sections and boxes with constant moments. The rule gives 1.00 to 1.21 times
  the exact usage factor, never less. This is
  about the rule for shear lag alone. The deviation of (6.36) to (6.40) described below comes in addition, with and
  without shear lag.
* Equations (6.36) to (6.40) give no reduction of the plastic moment for a small axial force. At a fixed axial force
  they allow up to 8 % more than the exact plastic moment in the sections of the script (box 300 x 200 x 12,
  N/Npl = 0.25), and nearly 9 % in a square box. This is a property of the standard, and the code follows it.

Not verified: the lateral-torsional buckling **resistance** against a non-linear shell model. Only its critical
moments are verified independently.
