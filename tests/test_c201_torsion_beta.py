"""beta in DNV-RP-C201 7.5.2: 1.0 by default, eq. (7.35) "for stocky plates" only when it is chosen (s <= l)."""
import pytest

from anybuckling import FlatStru

STOCKY = 'eq. 7.35 (stocky plates)'


def panel(spacing=625., t=6., span=2777.778, stf=('T', 120., 7., 25., 7.), fy=235., sx=12.14154852, sy=2.83436336,
          tau=0.20245084, p=0.01407735, **options):
    p_ = FlatStru('Flat plate, stiffened')
    p_.set_material(mat_yield=fy, emodule=210000, material_factor=1.15, poisson=0.3)
    p_.set_plate_geometry(spacing=spacing, thickness=t, span=span)
    typ, hw, tw, bf, tf = stf
    p_.set_stiffener(hw=hw, tw=tw, bf=bf, tf=tf, stf_type=typ, spacing=spacing)
    p_.set_stresses(pressure=p, sigma_x1=sx, sigma_x2=sx, sigma_y1=sy, sigma_y2=sy, tau_xy=tau)
    p_.set_buckling_parameters(min_lat_press_adj_span=0, **options)
    return p_


def highest(p_):
    result = p_.get_buckling_results()
    return max(v for part in ('Plate', 'Stiffener', 'Girder') for v in result[part].values())


def test_default_is_the_main_rule_of_the_standard():
    assert highest(panel()) > 1.15 * highest(panel(torsional_buckling_beta=STOCKY))
    assert highest(panel()) == highest(panel(torsional_buckling_beta='1.0'))


def test_choice_reproduces_the_result_before_the_change():
    # hand calculation of 27 December 2026 with (7.35): 0.734419
    assert highest(panel(torsional_buckling_beta=STOCKY)) == pytest.approx(0.734419, abs=2e-6)


@pytest.mark.parametrize('choice', ['1.0', STOCKY])
def test_every_result_states_the_choice(choice):
    assert panel(torsional_buckling_beta=choice).get_buckling_results()['Local buckling'][
        'Torsional buckling beta'] == choice


def test_stocky_formula_is_not_used_when_spacing_exceeds_span():
    wide = dict(spacing=1200., span=1000., sx=60.)
    assert highest(panel(torsional_buckling_beta=STOCKY, **wide)) == highest(panel(**wide))
    result = panel(torsional_buckling_beta=STOCKY, **wide).get_buckling_results()
    assert result['Local buckling']['Torsional buckling beta'] == '1.0'


def test_unknown_choice_is_refused_and_changes_nothing():
    p_ = panel(torsional_buckling_beta=STOCKY)
    before = highest(p_)
    for bad in ('stocky', 1.0, None, True):
        with pytest.raises(AssertionError):
            p_.set_buckling_parameters(torsional_buckling_beta=bad)
    assert highest(p_) == before


def test_omitted_choice_keeps_the_earlier_one():
    p_ = panel(torsional_buckling_beta=STOCKY)
    before = highest(p_)
    p_.set_buckling_parameters(pressure_side='both sides')
    assert highest(p_) == before


def test_choice_survives_the_property_dictionary_and_old_files_get_the_main_rule(monkeypatch):
    from anybuckling.prescriptive.plates import AllStructure, CalcScantlings
    # only the settings of the panel matter here; those of plate and stiffener are stored separately
    monkeypatch.setattr(CalcScantlings, 'get_structure_prop', lambda self: {})
    monkeypatch.setattr(CalcScantlings, 'set_main_properties', lambda self, properties: None)
    source = panel(torsional_buckling_beta=STOCKY)._FlatStructure
    properties = source.get_main_properties()
    assert AllStructure(main_dict=properties['main dict'])._torsional_buckling_beta == STOCKY
    old = {key: value for key, value in properties['main dict'].items() if key != 'torsional buckling beta'}
    assert AllStructure(main_dict=old)._torsional_buckling_beta == '1.0'
    source.set_main_properties(properties)
    assert source._torsional_buckling_beta == STOCKY
    source.set_main_properties(dict(properties, **{'main dict': old}))
    assert source._torsional_buckling_beta == '1.0'


def test_result_does_not_claim_a_beta_when_shear_stops_the_calculation():
    # the web has no capacity left for bending, so the torsional buckling strength is never calculated
    result = panel(torsional_buckling_beta=STOCKY, p=0.15).get_buckling_results()
    assert result['Stiffener']['Shear capacity'] > 1
    assert result['Local buckling']['Torsional buckling beta'] == 'not calculated'


def test_spacing_equal_to_span_counts_as_equal_after_unit_conversion():
    # the span is stored in m: 1.001 * 1000 is slightly less than 1001
    assert 1001. / 1000 * 1000 <= 1001.
    for size in (999., 1000., 1001., 1001.1, 2777.778):
        result = panel(torsional_buckling_beta=STOCKY, spacing=size, span=size).get_buckling_results()
        assert result['Local buckling']['Torsional buckling beta'] == STOCKY
