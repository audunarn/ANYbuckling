'''
Public API for ANYbuckling.

Fluent builder-style classes for buckling of flat stiffened panels
(FlatStru) and cylinders / curved plates (CylStru), calculated
according to DNV standards.

Transferred from ANYstructure (anystruct/api.py). The ML-Numeric
buckling method is intentionally not part of this package - it lives in
ANYstructure/ANYintelligent.
'''
import math
import warnings
from dataclasses import replace

from . import helpers as api_helpers
from .helpers import KEEP, keep_or_set
from .conversions import helper_cylinder_stress_to_force_to_stress
from .prescriptive.plates import AllStructure, CalcScantlings, Structure
from .prescriptive.cylinders import CylinderAndCurvedPlate, Shell
from .semianalytical import solver as _semi_analytical


class FlatStru():
    '''
    API class for all flat plates.\n
    Domains:\n
    1. 'Flat plate, unstiffened'\n
    2. 'Flat plate, stiffened'\n

    Input is set through the setters. Changing the internal objects directly is not supported and may not
    be picked up.
    '''
    def __init__(self, calculation_domain: str = None):
        '''

        :param calculation_domain:  "Flat plate, unstiffened", "Flat plate, stiffened",
                                    "Flat plate, stiffened with girder"
        :type calculation_domain: str
        '''
        super().__init__()
        api_helpers.assert_choice(calculation_domain, api_helpers.FLAT_STRUCTURE_DOMAINS, 'calculation_domain')

        self._Plate = CalcScantlings()
        self._Stiffeners = CalcScantlings()
        self._Girder = CalcScantlings()
        self._calculation_domain = calculation_domain
        self._FlatStructure = AllStructure(Plate=self._Plate,
                           Stiffener=None if calculation_domain == 'Flat plate, unstiffened' else self._Stiffeners,
                           Girder=None if calculation_domain in ['Flat plate, unstiffened', 'Flat plate, stiffened']
                           else self._Girder, calculation_domain=calculation_domain)
        self._buckling_method = "DNV-RP-C201 - prescriptive"
        self._buckling_acceptance = "ultimate"
        self._stiffener_spacing_given = None  # mm, only if passed to set_stiffener

    @property
    def calculation_domain(self):
        return self._calculation_domain
    @calculation_domain.setter
    def calculation_domain(self, val):
        self._calculation_domain = val
    @property
    def Plate(self):
        return self._Plate
    @Plate.setter
    def Plate(self, val):
        self._Plate = val
    @property
    def Stiffeners(self):
        return self._Stiffeners
    @Stiffeners.setter
    def Stiffeners(self, val):
        self._Stiffeners = val
    @property
    def Girder(self):
        return self._Girder
    @Girder.setter
    def Girder(self, val):
        self._Girder = val

    def set_material(self, mat_yield = KEEP, emodule = KEEP, material_factor = KEEP, poisson = KEEP):
        '''
        Set the material properties for all structure. An omitted property keeps its value from an earlier call;
        on first use the defaults are fy = 355 MPa, E = 210000 MPa, material factor 1.15 and poisson 0.3.

        :param mat_yield: material yield, fy,  given in MPa
        :type mat_yield: float
        :param emodule: elastic module, E, given in MPa
        :type emodule: float
        :param material_factor: material factor, typically 1.15 or 1.1
        :type material_factor: float
        :param poisson: poisson number of matieral
        :type poisson: float
        :return:
        :rtype:
        '''
        api_helpers.check_material(mat_yield, emodule, material_factor, poisson)
        plate = self._FlatStructure.Plate
        properties = []  # (attribute, value to assign to the structure and every part)
        for attribute, value, first_use, to_si in (
                ('mat_yield', mat_yield, 355, api_helpers.mpa_to_pa), ('E', emodule, 210000, api_helpers.mpa_to_pa),
                ('v', poisson, 0.3, None), ('mat_factor', material_factor, 1.15, None)):
            if value is KEEP:
                earlier = getattr(plate, '_' + attribute, None)
                if earlier is not None:
                    properties.append((attribute, earlier))
                    continue
                value = first_use
            properties.append((attribute, value if to_si is None else to_si(value)))

        for target in [self._FlatStructure, self.Plate, self.Stiffeners, self.Girder]:
            if target is not None:
                for attribute, value in properties:
                    setattr(target, attribute, value)

    def set_fixation_parameters(self, kpp: float = KEEP, kps: float = KEEP,
                                km1: float = KEEP, km2: float = KEEP, km3: float = KEEP):
        '''
        Used for calculation of special provisions for plating and stiffeners in steel structures.
        An omitted parameter keeps its value from an earlier call; on first use the defaults are kpp = kps = 1,
        km1 = 12, km2 = 24 and km3 = 12.

        :param kpp: fixation parameter for plate, 1.0 for clamped edges, 0.5 for simply supported edges
        :type kpp: float
        :param kps: fixation parameter for stiffeners, 1.0 if at least one end is clamped, 0.9 if both ends are simply supported
        :type kps:
        :param km1: Bending moment and shear force factors, see DNV standards or ANYstructure GUI
        :type km1: float
        :param km2: Bending moment and shear force factors, see DNV standards or ANYstructure GUI
        :type km2: float
        :param km3: Bending moment and shear force factors, see DNV standards or ANYstructure GUI
        :type km3: float
        :return:
        :rtype:
        '''
        api_helpers.check_input(positive=dict(kpp=kpp, kps=kps, km1=km1, km2=km2, km3=km3))
        for sub_cls in [self.Plate, self.Stiffeners, self.Girder]:
            if sub_cls is not None:
                keep_or_set(sub_cls, '_plate_kpp', kpp, 1)
                keep_or_set(sub_cls, '_stf_kps', kps, 1)
                keep_or_set(sub_cls, '_km1', km1, 12)
                keep_or_set(sub_cls, '_km2', km2, 24)
                keep_or_set(sub_cls, '_km3', km3, 12)

    def _active_flat_objects(self):
        return [
            sub_cls for sub_cls in [
                self._FlatStructure.Plate,
                self._FlatStructure.Stiffener,
                self._FlatStructure.Girder,
            ] if sub_cls is not None
        ]

    def _default_puls_panel_type(self):
        return "UP" if self._FlatStructure.Stiffener is None else "SP"

    def _set_puls_field(self, field_name, value):
        for sub_cls in self._active_flat_objects():
            setattr(sub_cls, field_name, value)

    def _ensure_puls_defaults(self):
        plate = self._FlatStructure.Plate
        if plate.get_puls_sp_or_up() not in api_helpers.PULS_PANEL_TYPES:
            self._set_puls_field("_puls_sp_or_up", self._default_puls_panel_type())
        if plate.get_puls_boundary() not in ("Int", "GL", "GT"):
            self._set_puls_field("_puls_boundary", "Int")
        if plate.get_puls_stf_end() not in api_helpers.SUPPORT_TYPES:
            self._set_puls_field("_puls_stf_end", "Continuous")
        if plate.get_puls_up_boundary() in (None, ""):
            self._set_puls_field("_puls_up_boundary", "SSSS")
        if plate.get_puls_method() not in api_helpers.BUCKLING_ACCEPTANCE_TYPES:
            self._set_puls_field("_puls_method", self._buckling_acceptance)

    def _design_pressure_kpa(self):
        return self._FlatStructure.lat_press * 1000

    def _selected_buckling_uf(self, results):
        if self._buckling_acceptance == "ultimate":
            return results.get("ultimate UF", float("inf"))
        return results.get("buckling UF", float("inf"))

    def _design_yield_usage_factors(self, mat_fac):
        '''
        SemiAnalytical usage factors solved with fy / gamma_M, the lateral pressure held fixed.
        Returns (buckling UF, ultimate UF, refusal reason, confidence, confidence reasons).
        '''
        solver = _semi_analytical
        try:
            config = solver.anystructure_solver_config(self._FlatStructure)
            solved_ends = []
            for label, panel in solver.anystructure_panel_inputs(self._FlatStructure, self._design_pressure_kpa()):
                yields = {name: getattr(panel, name) / mat_fac
                          for name in ('yield_stress_plate', 'yield_stress_stiffener') if hasattr(panel, name)}
                panel = replace(panel, **yields)
                solve = solver.solve_s3_panel if isinstance(panel, solver.S3PanelInput) else solver.solve_u3_panel
                solved_ends.append((label, panel, solve(panel, config)))
            solved = solver._anystructure_envelope_result(solved_ends)
        except Exception as err:
            return float("inf"), float("inf"), str(err), "low", [f"refused:{err}"]
        if not solved.valid or solved.buckling_usage_factor is None or solved.ultimate_usage_factor is None:
            refusal = solved.invalid_reason or "unsupported or invalid"
            return float("inf"), float("inf"), refusal, "low", list(solved.confidence_reasons) + [f"refused:{refusal}"]
        return float(solved.buckling_usage_factor), float(solved.ultimate_usage_factor), "", solved.confidence, \
            list(solved.confidence_reasons)

    def _plate_lateral_pressure_uf(self):
        '''Plate between stiffeners under lateral pressure, DNV-RP-C201 clause 5 (as in the RP-C201 path).'''
        if not self._FlatStructure.lat_press * self._FlatStructure._lat_load_factor > 0:
            return 0.0
        try:
            uf = self._FlatStructure.unstiffened_plate_buckling()['UF Pnt. 5  Lateral loaded plates']
        except Exception:
            return float("inf")
        # With pressure a zero UF only comes from zero resistance (psi = 0, yield used by in-plane stresses).
        return float(uf) if uf > 0 else float("inf")

    def _semi_analytical_buckling_results(self):
        self._ensure_puls_defaults()
        mat_fac = float(self._FlatStructure.Plate.mat_factor)
        semi_analytical = _semi_analytical
        try:
            result = semi_analytical.solve_anystructure_panel(
                self._FlatStructure,
                self._design_pressure_kpa(),
            )
            valid_prediction = int(result.get("valid_prediction", 0)) == 1
        except Exception as err:
            result = {
                "buckling_usage_factor": float("inf"),
                "ultimate_usage_factor": float("inf"),
                "panel_family": None,
                "confidence": "low",
                "confidence_reasons": ["solver-error"],
                "valid_label": "SemiAnalytical S3/U3 error",
                "invalid_reason": str(err),
                "csr_vector": [0, 0, 0, 0],
                "csr_color": "red",
                "csr_requirement": {},
            }
            valid_prediction = False

        buckling_raw = float(result.get("buckling_usage_factor", float("inf"))) if valid_prediction else float("inf")
        ultimate_raw = float(result.get("ultimate_usage_factor", float("inf"))) if valid_prediction else float("inf")
        buckling_uf = buckling_raw * mat_fac
        ultimate_uf = ultimate_raw * mat_fac
        error = result.get("invalid_reason") or ""
        valid_label = result.get("valid_label", "SemiAnalytical S3/U3 unsupported or invalid")
        confidence = result.get("confidence", None)
        confidence_reasons = list(result.get("confidence_reasons") or [])
        design_pressure = self._FlatStructure.lat_press * self._FlatStructure._lat_load_factor
        if valid_prediction and design_pressure > 0 and mat_fac != 1:
            # The pressure is held fixed in the solve, so UF * gamma_M is not the design value.
            design_buckling, design_ultimate, refusal, design_confidence, design_reasons = \
                self._design_yield_usage_factors(mat_fac)
            confidence = min(confidence, design_confidence, key=("low", "medium", "high").index)
            confidence_reasons += [f"fy/gamma_M:{reason}" for reason in design_reasons if reason not in confidence_reasons]
            buckling_uf = max(buckling_uf, design_buckling)
            ultimate_uf = max(ultimate_uf, design_ultimate)
            if refusal:
                valid_prediction = False
                error = f"solve with fy/gamma_M refused: {refusal}"
                valid_label = "SemiAnalytical S3/U3 unsupported or invalid"
        diagnostics = result.get("result", {}).get("diagnostics", {})
        buckling_diagnostics = diagnostics.get("buckling", {}) if isinstance(diagnostics, dict) else {}
        strength_diagnostics = diagnostics.get("buckling_strength", {}) if isinstance(diagnostics, dict) else {}
        sniped_convention = (diagnostics.get("sniped_stress_convention") if isinstance(diagnostics, dict) else None) or {}
        api_result = {
            "method": "SemiAnalytical S3/U3",
            "buckling UF": buckling_uf,
            "ultimate UF": ultimate_uf,
            "buckling UF raw": buckling_raw,
            "ultimate UF raw": ultimate_raw,
            "material factor": mat_fac,
            "acceptance": 1.0,
            "panel family": result.get("panel_family", None),
            "confidence": confidence,
            "confidence reasons": confidence_reasons,
            "error": error,
            "available": valid_prediction,
            "valid prediction": 1 if valid_prediction else 0,
            "valid label": valid_label,
            "CSR": result.get("csr_vector", [0, 0, 0, 0]),
            "CSR color": result.get("csr_color", "red"),
            "CSR requirement": result.get("csr_requirement", {}),
            "controlling limit": strength_diagnostics.get("controlling_limit", ""),
            "critical mode": buckling_diagnostics.get("critical_mode", ""),
            "critical failure family": buckling_diagnostics.get("critical_failure_family", ""),
            "elastic buckling UF raw": strength_diagnostics.get("elastic_usage_factor", None),
            "ultimate control UF raw": strength_diagnostics.get("ultimate_usage_factor", None),
            "sniped stress convention": sniped_convention.get("convention", None),
        }
        api_result["selected UF"] = self._selected_buckling_uf(api_result)
        plate_pressure_uf = self._plate_lateral_pressure_uf()
        api_result["plate lateral pressure UF"] = plate_pressure_uf
        api_result["plate lateral pressure OK"] = plate_pressure_uf <= 1.0
        return api_result


    # (private, public) names of the plate inputs that the stiffener and girder share with the plate
    _SHARED_PLATE_INPUTS = (
        ('_plate_th', 't'), ('_span', 'span'), ('_girder_lg', 'girder_lg'), ('_mat_yield', 'mat_yield'), ('_E', 'E'),
        ('_v', 'v'), ('_mat_factor', 'mat_factor'), ('_tauxy', 'tau_xy'), ('_sigma_x1', 'sigma_x1'),
        ('_sigma_x2', 'sigma_x2'), ('_sigma_y1', 'sigma_y1'), ('_sigma_y2', 'sigma_y2'))

    def _copy_plate_inputs(self, target, only_missing=False):
        plate = self._FlatStructure.Plate
        for private, public in self._SHARED_PLATE_INPUTS:
            if getattr(plate, private, None) is None:
                continue  # not given yet; set_plate_geometry, set_material and set_stresses pass it on later
            if not (only_missing and getattr(target, private, None) is not None):
                setattr(target, public, getattr(plate, public))

    def _prepare_evaluation(self, need_stiffener=True, need_girder=False, need_fixation=False):
        '''Single step before evaluation: check the inputs and complete those that depend on the call order.'''
        structure = self._FlatStructure
        plate, stiffener, girder = structure.Plate, structure.Stiffener, structure.Girder
        missing = []
        if None in (plate._plate_th, plate._spacing, plate._span):
            missing.append('set_plate_geometry')
        if None in (plate._mat_yield, getattr(plate, '_E', None), plate._mat_factor):
            missing.append('set_material')
        if plate._sigma_x1 is None:
            missing.append('set_stresses')
        if need_stiffener and stiffener is not None and stiffener._web_height is None:
            missing.append('set_stiffener')
        if need_girder and girder is not None and girder._web_height is None:
            missing.append('set_girder')
        if need_fixation and plate._plate_kpp is None:
            missing.append('set_fixation_parameters')
        if missing:
            raise ValueError('missing input, call before evaluating: ' + ', '.join(missing))
        for target in (stiffener, girder):
            if target is not None and target._web_height is not None:
                self._copy_plate_inputs(target, only_missing=True)
        self._apply_plate_spacing()

    def _apply_plate_spacing(self):
        '''The plate spacing is the authority for the stiffener spacing in every check.'''
        plate, stiffener = self._FlatStructure.Plate, self._FlatStructure.Stiffener
        if stiffener is None or plate._spacing is None or stiffener._web_height is None:
            return
        given = self._stiffener_spacing_given
        if given is not None and not math.isclose(given, plate.spacing, rel_tol=1e-9):
            warnings.warn(f'set_stiffener spacing {given:g} mm differs from the plate spacing {plate.spacing:g} mm; '
                          f'the plate spacing {plate.spacing:g} mm is used.', UserWarning, stacklevel=3)
        stiffener.spacing = plate.spacing

    def get_available_buckling_methods(self):
        return api_helpers.BUCKLING_CALCULATION_METHODS

    def get_buckling_results(self, calculation_method: str = None):
        '''
        Return buckling results for the active calculation method. UF - Utilization Factor.\n
        DNV-RP-C201 returns the legacy result dictionary:\n
        Plate : {'Plate buckling': UF}\n
        Stiffener: {'Overpressure plate side': UF, 'Overpressure stiffener side': UF,\n
                    'Resistance between stiffeners': UF, 'Shear capacity': UF}\n
        Girder: {'Overpressure plate side': UF, 'Overpressure girder side': UF, 'Shear capacity': UF}\n
        Local buckling {'Stiffener': [max web height, max flange outstand], 'Girder': [...]}\n
        (allowable dimensions in mm per DNV-RP-C201 sec. 9.1; 0 means not checked, e.g. flat-bar web)\n
        With sniped stiffeners 'Local buckling' also holds 'Sniped end plate yield': the plate alone where the\n
        stiffener ends (von Mises with N_Sd / (s t), against fy / gamma_M). It is a separate check, not part of\n
        any usage factor above, so it has to be checked in addition to them.\n
        For a stiffened plate 'Local buckling' also holds 'Torsional buckling beta': the beta used for the\n
        torsional buckling strength of the stiffener (see set_buckling_parameters), or 'not calculated' if its\n
        shear capacity is exceeded.\n
        SemiAnalytical returns a method result dictionary with buckling/ultimate UF,\n
        raw UF, validity, and selected UF fields.\n
        Raw UFs are the solver values with the nominal yield stress. 'buckling UF' and 'ultimate UF' are the raw\n
        values times gamma_M; with lateral pressure (held fixed in the solve) each is the larger of that and the\n
        UF solved with fy / gamma_M, and the result is unavailable if that solve is refused.\n
        'confidence' is the lowest of these solves, 'confidence reasons' a list with the reasons of both; those that\n
        only the solve with fy / gamma_M has start with 'fy/gamma_M:'.\n
        'plate lateral pressure UF' / 'plate lateral pressure OK' is a separate check of plate bending under\n
        lateral pressure (DNV-RP-C201 clause 5). It is not part of the buckling, ultimate or selected UF\n
        (as in PULS), so it has to be checked in addition to them.\n
        :return: Buckling results for the selected method\n
        :rtype: dict
        '''
        calculation_method = self._buckling_method if calculation_method is None else calculation_method
        api_helpers.assert_choice(calculation_method, api_helpers.BUCKLING_CALCULATION_METHODS, 'calculation_method')
        prescriptive = calculation_method == "DNV-RP-C201 - prescriptive"
        unstiffened_model = self._FlatStructure.Plate.get_puls_sp_or_up() == 'UP'
        self._prepare_evaluation(need_stiffener=prescriptive or not unstiffened_model, need_girder=prescriptive)

        if calculation_method == "DNV-RP-C201 - prescriptive":
            return  self._FlatStructure.plate_buckling()
        return self._semi_analytical_buckling_results()

    def set_plate_geometry(self, spacing: float = 700, thickness: float = 20, span: float = 4000):

        '''
        Set the properties of plate. If the plate is stiffened, spacing is between the stiffeners. If the plate
        is not unstiffened, the spacing is the width of the considered plate.

        :param spacing: stiffener spacing
        :type spacing: float
        :param thickness: plate thickness
        :type thickness: float
        :param span: span of plate field
        :type span: float

        :return:
        :rtype:
        '''
        api_helpers.check_input(positive=dict(spacing=spacing, thickness=thickness, span=span))

        self._FlatStructure.Plate.t = thickness
        self._FlatStructure.Plate.spacing = spacing
        self._FlatStructure.Plate.span = api_helpers.mm_to_m(span)
        if self._FlatStructure.Plate._girder_lg is None:
            self._FlatStructure.Plate.girder_lg = 10 # placeholder until set_girder(span=...) is called
        for sub_cls in [self._FlatStructure.Stiffener, self._FlatStructure.Girder]:
            if sub_cls is not None:
                sub_cls.t = thickness
                sub_cls.span = self._FlatStructure.Plate.span
        stiffener = self._FlatStructure.Stiffener
        if stiffener is not None and stiffener._web_height is not None and self._stiffener_spacing_given is None:
            stiffener.spacing = spacing


    def set_stresses(self, pressure: float = 0, sigma_x1: float = 0,sigma_x2: float = 0, sigma_y1: float = 0,
                     sigma_y2: float = 0, tau_xy: float = 0):
        '''
        Set loads applied on the plate sides.\n
        x1 and y1 is on one side of the plate\n
        x2 and y2 is the other side\n
        tau_xy act uniformly on the plate field\n
        Stresses are in MPA.\n
        Use POSITIVE numbers for compression pressure, stresses and forces\n

        :param pressure: Lateral load / pressure: Psd [MPa]
        :type pressure: float
        :param sigma_x1: Longitudinal compr.: sx,sd [MPa]
        :type sigma_x1: float
        :param sigma_x2: Longitudinal compr.: sx2,sd [MPa]
        :type sigma_x2: float
        :param sigma_y1: Transverse compress.: sy,sd [MPa]
        :type sigma_y1: float
        :param sigma_y2: Transverse compress.: sy2,sd [MPa]
        :type sigma_y2: float
        :param tau_xy: Shear Stress: txy [MPa]
        :type tau_xy: float
        :return:
        :rtype:
        '''
        api_helpers.check_loads(pressure=pressure, sigma_x1=sigma_x1, sigma_x2=sigma_x2, sigma_y1=sigma_y1,
                                sigma_y2=sigma_y2, tau_xy=tau_xy)
        if pressure < 0:
            raise ValueError(f'pressure must be >= 0, got {pressure!r}; state the loaded side with '
                             'set_buckling_parameters(pressure_side=...)')
        self._FlatStructure.Plate.tau_xy = tau_xy
        self._FlatStructure.Plate.sigma_x1 = sigma_x1
        self._FlatStructure.Plate.sigma_x2 = sigma_x2
        self._FlatStructure.Plate.sigma_y1 = sigma_y1
        self._FlatStructure.Plate.sigma_y2 = sigma_y2
        for sub_cls in [self._FlatStructure.Stiffener, self._FlatStructure.Girder]:
            if sub_cls is not None:
                sub_cls.tau_xy = tau_xy
                sub_cls.sigma_x1 = sigma_x1
                sub_cls.sigma_x2 = sigma_x2
                sub_cls.sigma_y1 = sigma_y1
                sub_cls.sigma_y2 = sigma_y2
        self._FlatStructure.lat_press = pressure

    def set_stiffener(self, hw: float = 260, tw: float = 12, bf: float = 49,
                      tf: float = 27.3, stf_type: str = 'bulb', spacing: float = None):
        '''
        Sets the stiffener properties.

        :param hw: stiffer web height, mm
        :type hw: float
        :param tw: stiffener web thickness, mm
        :type tw: float
        :param bf: stiffener flange width, mm
        :type bf: float
        :param tf: stiffener flange thickness, mm
        :type tf: float
        :param stf_type: stiffener type, either T, FB, L or L-bulb
        :type stf_type: str
        :param spacing: spacing between stiffeners, mm. If omitted, the plate spacing from set_plate_geometry is
                        used (also if set later). The plate spacing is the authority: a different value given here
                        is replaced by it at evaluation, with a UserWarning.
        :type spacing: float
        :return:
        :rtype:
        '''
        api_helpers.check_stiffener(hw, tw, *api_helpers.flange_dimensions(stf_type, bf, tf), spacing)
        self._stiffener_spacing_given = spacing
        self._FlatStructure.Stiffener.hw = hw
        self._FlatStructure.Stiffener.tw = tw
        bf, tf = api_helpers.flange_dimensions(stf_type, bf, tf)
        self._FlatStructure.Stiffener.b = bf
        self._FlatStructure.Stiffener.tf = tf
        self._FlatStructure.Stiffener.stiffener_type = api_helpers.normalize_bulb_stiffener_type(stf_type)
        if spacing is None and self._FlatStructure.Plate._spacing is None:
            self._FlatStructure.Stiffener._spacing = None  # the plate spacing is not known yet
        else:
            self._FlatStructure.Stiffener.spacing = self._FlatStructure.Plate.spacing if spacing is None else spacing
        self._copy_plate_inputs(self._FlatStructure.Stiffener)


    def set_girder(self, hw: float = 500, tw: float = 15, bf: float = 200,
                                   tf: float = 25, stf_type: str = 'T', spacing: float = 700,
                                   span: float = KEEP):
        '''
        Sets the girder properties.

        :param hw: stiffer web height, mm
        :type hw: float
        :param tw: girder web thickness, mm
        :type tw: float
        :param bf: girder flange width, mm
        :type bf: float
        :param tf: girder flange thickness, mm
        :type tf: float
        :param stf_type: girder type, either T, FB, L or L-bulb
        :type stf_type: str
        :param spacing: spacing between girders, mm. Not used by the DNV-RP-C201 girder check, where the
                        girder spacing is the stiffener span set in set_plate_geometry.
        :type spacing: float
        :param span: girder span L_G (distance between girder supports), mm. If omitted, a span given in an
                     earlier call is kept. On first use, or with an explicit None, the legacy placeholder of 10 m
                     is used and a UserWarning is issued.
        :type span: float
        :return:
        :rtype:
        '''
        api_helpers.check_stiffener(hw, tw, *api_helpers.flange_dimensions(stf_type, bf, tf), spacing)
        api_helpers.check_input(positive=dict(span=span))
        if span is None:
            self._girder_span_m = None
        if span is not KEEP and span is not None:
            girder_span_m = self._girder_span_m = api_helpers.mm_to_m(span)
        elif getattr(self, '_girder_span_m', None) is not None:
            girder_span_m = self._girder_span_m  # keep the span from an earlier set_girder(span=...)
        else:
            warnings.warn('set_girder: girder span L_G not given; using the legacy 10 m placeholder girder span. '
                          'Pass span=<L_G in mm> to check the actual girder.', UserWarning, stacklevel=2)
            girder_span_m = 10
        for sub_cls in [self._FlatStructure.Plate, self._FlatStructure.Stiffener]:
            if sub_cls is not None:
                sub_cls.girder_lg = girder_span_m
        self._FlatStructure.Girder.hw = hw
        self._FlatStructure.Girder.tw = tw
        bf, tf = api_helpers.flange_dimensions(stf_type, bf, tf)
        self._FlatStructure.Girder.b = bf
        self._FlatStructure.Girder.tf = tf
        self._FlatStructure.Girder.stiffener_type = api_helpers.normalize_bulb_stiffener_type(stf_type)
        self._FlatStructure.Girder.spacing = spacing
        self._FlatStructure.Girder.girder_lg = girder_span_m
        self._copy_plate_inputs(self._FlatStructure.Girder)

    def set_puls_parameters(self, sp_or_up: str = KEEP, puls_boundary: str = KEEP,
                            stiffener_end: str = KEEP, up_boundary: str = KEEP,
                            sniped_stress_convention: str = KEEP):
        """
        Set the PULS-style panel metadata used by the SemiAnalytical buckling method.

        An omitted parameter keeps its value from an earlier call. First use: sp_or_up from the calculation domain
        (also restored by an explicit None), puls_boundary 'Int', stiffener_end 'Continuous', up_boundary 'SSSS'.
        stiffener_end applies to the SemiAnalytical method only.

        sniped_stress_convention, for sniped stiffeners: 'mechanical' (default, also restored by an explicit None)
        uses the applied stresses; its usage factor was at most 5 % below that of 48 nonlinear shell models ('puls':
        7 %). 'puls' multiplies transverse stress and shear by total area / plate area in the ultimate capacity.
        PULS does this; it has no mechanical derivation. Versions up to 0.1.3 always used 'puls'.
        """
        fields = {}
        if sp_or_up is not KEEP:
            sp_or_up = self._default_puls_panel_type() if sp_or_up is None else str(sp_or_up).strip().upper()
            api_helpers.assert_choice(sp_or_up, api_helpers.PULS_PANEL_TYPES, 'sp_or_up')
            fields['_puls_sp_or_up'] = sp_or_up
        if puls_boundary is not KEEP:
            api_helpers.assert_choice(puls_boundary, api_helpers.PULS_BOUNDARY_TYPES, 'puls_boundary')
            fields['_puls_boundary'] = api_helpers.normalize_puls_boundary(puls_boundary)
        if stiffener_end is not KEEP:
            stiffener_end = api_helpers.normalize_puls_stiffener_end(stiffener_end)
            api_helpers.assert_choice(stiffener_end, api_helpers.SUPPORT_TYPES, 'stiffener_end')
            fields['_puls_stf_end'] = stiffener_end
        if up_boundary is not KEEP:
            up_boundary = str(up_boundary).strip().upper()
            assert len(up_boundary) == 4 and set(up_boundary).issubset({"S", "C"}), \
                "up_boundary must contain four S/C support letters, for example 'SSSS' or 'SCSC'"
            fields['_puls_up_boundary'] = up_boundary
        if sniped_stress_convention is not KEEP:
            convention = 'mechanical' if sniped_stress_convention is None else str(sniped_stress_convention).strip().lower()
            api_helpers.assert_choice(convention, _semi_analytical.SNIPED_STRESS_CONVENTIONS,
                                      'sniped_stress_convention')
            fields['_puls_sniped_stress_convention'] = convention

        for field_name, value in fields.items():
            self._set_puls_field(field_name, value)
        self._set_puls_field("_puls_method", self._buckling_acceptance)
        self._ensure_puls_defaults()

    def set_buckling_parameters(self, calculation_method: str= None, buckling_acceptance: str = None,
                                stiffened_plate_effective_aginst_sigy = KEEP,
                                min_lat_press_adj_span: float = KEEP, buckling_length_factor_stf: float = KEEP,
                                buckling_length_factor_girder: float = KEEP,
                                stf_dist_between_lateral_supp: float = KEEP,
                                girder_dist_between_lateral_supp: float = KEEP,
                                panel_length_Lp: float = KEEP, stiffener_support: str = KEEP,
                                girder_support: str = KEEP,
                                pressure_side: str = KEEP,
                                load_factor_stresses: float = KEEP,
                                load_factor_pressure: float = KEEP,
                                fabrication_method_stiffener: str = KEEP,
                                fabrication_method_girder: str = KEEP,
                                torsional_buckling_beta: str = KEEP):
        '''
        Various buckling realted parameters are set here. For details, see\n
        DNV-RP-C201 Buckling strength of plated structures.\n
        An omitted parameter keeps its value from an earlier call. First use: stiffened plate effective against
        sigma y, lengths and length factors automatic (None), both supports 'Continuous', pressure on 'both sides',
        load factors 1.0, 'welded' fabrication and torsional buckling beta '1.0'. An explicit None restores automatic lengths and factors, and
        means 1.0 for a load factor.

        :param calculation_method: 'DNV-RP-C201 - prescriptive' or 'SemiAnalytical S3/U3'
        :type calculation_method: str
        :param buckling_acceptance: selected UF family, either 'buckling' or 'ultimate'
        :type buckling_acceptance: str
        :param stiffened_plate_effective_aginst_sigy:
        :type stiffened_plate_effective_aginst_sigy:
        :param min_lat_press_adj_span: relative pressure applied on adjacent spans
        :type min_lat_press_adj_span: float
        :param buckling_length_factor_stf:  Buckling length factor: , kstiff
        :type buckling_length_factor_stf: float
        :param buckling_length_factor_girder: Buckling length factor:  kstiff
        :type buckling_length_factor_girder: float
        :param stf_dist_between_lateral_supp:  Distance between tripping brackets: lT
        :type stf_dist_between_lateral_supp: float
        :param girder_dist_between_lateral_supp: Dist.betw.lateral supp.: Ltg
        :type girder_dist_between_lateral_supp: float
        :param panel_length_Lp: Panel length (max.no stiff spans*l): Lp
        :type panel_length_Lp: float
        :param stiffener_support: 'Continuous' or 'Sniped' at ends, for both calculation methods. If omitted, the
                                  value from an earlier call is kept (first use: 'Continuous').
        :type stiffener_support: str
        :param girder_support: continuous or sniped at ends, kept from an earlier call if omitted
        :type girder_support: str
        :param pressure_side: side receiving overpressure, 'plate side', 'stiffener side' or 'both sides'
        :type pressure_side: str
        :param load_factor_stresses: load factor applied to in-plane stresses
        :type load_factor_stresses: float
        :param load_factor_pressure: load factor applied to lateral pressure
        :type load_factor_pressure: float
        :param fabrication_method_stiffener: flat stiffener fabrication method, 'welded' or 'cold formed'
        :type fabrication_method_stiffener: str
        :param fabrication_method_girder: flat girder fabrication method, 'welded' or 'cold formed'
        :type fabrication_method_girder: str
        :param torsional_buckling_beta: beta in the torsional buckling strength of stiffeners, DNV-RP-C201
                                        sec. 7.5.2: '1.0', or 'eq. 7.35 (stocky plates)', which gives a higher
                                        strength and is only allowed for stocky plates (the standard does not
                                        define stocky) with spacing not larger than the span
        :type torsional_buckling_beta: str
        :return:
        :rtype:
        '''
        api_helpers.check_input(
            positive=dict(buckling_length_factor_stf=buckling_length_factor_stf,
                          buckling_length_factor_girder=buckling_length_factor_girder,
                          stf_dist_between_lateral_supp=stf_dist_between_lateral_supp,
                          girder_dist_between_lateral_supp=girder_dist_between_lateral_supp),
            non_negative=dict(min_lat_press_adj_span=min_lat_press_adj_span,
                              panel_length_Lp=panel_length_Lp, load_factor_stresses=load_factor_stresses,
                              load_factor_pressure=load_factor_pressure))
        calculation_method = self._buckling_method if calculation_method is None else calculation_method
        buckling_acceptance = self._buckling_acceptance if buckling_acceptance is None else buckling_acceptance
        api_helpers.assert_choice(calculation_method, api_helpers.BUCKLING_CALCULATION_METHODS, 'calculation_method')
        api_helpers.assert_choice(buckling_acceptance, api_helpers.BUCKLING_ACCEPTANCE_TYPES, 'buckling_acceptance')
        if stiffener_support is not KEEP:
            api_helpers.assert_choice(stiffener_support, api_helpers.SUPPORT_TYPES, 'stiffener_support')
        if girder_support is not KEEP:
            api_helpers.assert_choice(girder_support, api_helpers.SUPPORT_TYPES, 'girder_support')
        for value, choices, label in (
                (pressure_side, api_helpers.FLAT_PRESSURE_SIDES, 'pressure_side'),
                (fabrication_method_stiffener, api_helpers.FLAT_FABRICATION_METHODS, 'fabrication_method_stiffener'),
                (fabrication_method_girder, api_helpers.FLAT_FABRICATION_METHODS, 'fabrication_method_girder'),
                (torsional_buckling_beta, api_helpers.TORSIONAL_BUCKLING_BETA, 'torsional_buckling_beta')):
            if value is not KEEP:
                api_helpers.assert_choice(value, choices, label)
        sigy_mapper = {True: 'Stf. pl. effective against sigma y', False:'All sigma y to girder'}
        self._buckling_method = calculation_method
        self._buckling_acceptance = buckling_acceptance
        if stiffened_plate_effective_aginst_sigy is not KEEP:
            stiffened_plate_effective_aginst_sigy = sigy_mapper[stiffened_plate_effective_aginst_sigy]
        if load_factor_stresses is None:
            load_factor_stresses = 1.0
        if load_factor_pressure is None:
            load_factor_pressure = 1.0
        if fabrication_method_stiffener is not KEEP:
            fabrication_method_stiffener = api_helpers.normalize_flat_fabrication_method(fabrication_method_stiffener)
        if fabrication_method_girder is not KEEP:
            fabrication_method_girder = api_helpers.normalize_flat_fabrication_method(fabrication_method_girder)
        self._FlatStructure.method = buckling_acceptance
        # AllStructure starts with the first-use values, so an omitted option is simply not assigned.
        for attribute, value in (
                ('_stiffened_plate_effective_aginst_sigy', stiffened_plate_effective_aginst_sigy),
                ('_overpressure_side', pressure_side),
                ('_stress_load_factor', load_factor_stresses),
                ('_lat_load_factor', load_factor_pressure),
                ('_fab_method_stiffener', fabrication_method_stiffener),
                ('_fab_method_girder', fabrication_method_girder),
                ('_torsional_buckling_beta', torsional_buckling_beta),
                ('_min_lat_press_adj_span', min_lat_press_adj_span),
                ('_buckling_length_factor_stf', buckling_length_factor_stf),
                ('_buckling_length_factor_girder', buckling_length_factor_girder),
                ('_girder_dist_between_lateral_supp', girder_dist_between_lateral_supp),
                ('_stf_dist_between_lateral_supp', stf_dist_between_lateral_supp),
                ('_panel_length_Lp', panel_length_Lp)):
            if value is not KEEP:
                setattr(self._FlatStructure, attribute, value)
        if stiffener_support is not KEEP:
            self._FlatStructure._stf_end_support = stiffener_support
            self._set_puls_field("_puls_stf_end", stiffener_support)
        if girder_support is not KEEP:
            self._FlatStructure._girder_end_support = girder_support
        self._set_puls_field("_puls_method", buckling_acceptance)
        self._ensure_puls_defaults()

    def get_special_provisions_results(self):
        '''
        Special provisions for plating and stiffeners in steel structures.\n
        Return a dictionary:\n
        \n
        'Plate thickness' : The thickness of plates shall not be less than this check.\n
        'Stiffener section modulus' : The section modulus for longitudinals, beams, frames and other stiffeners\n
                                      subjected to lateral pressure shall not be less than this check.\n
        'Stiffener shear area' : The shear area of the plate/stiffener shall not be less than this ckeck.\n
        :return: minium dimensions and actual dimensions for the current structure in mm/mm^2/mm^3
        :rtype: dict
        '''
        self._prepare_evaluation(need_fixation=True)
        min_pl_thk = self.Plate.get_dnv_min_thickness(design_pressure_kpa=self._FlatStructure.lat_press * 1000)
        min_sec_mod = self.Stiffeners.get_dnv_min_section_modulus(
            design_pressure_kpa=self._FlatStructure.lat_press * 1000) * 1000**3
        min_area = self.Stiffeners.get_minimum_shear_area(pressure=self._FlatStructure.lat_press * 1000) * 1000**2

        this_pl_thk = self.Plate.t
        this_secmod = self.Stiffeners.get_section_modulus()
        this_area = self.Stiffeners.get_shear_area()* 1000**2
        return {'Plate thickness':{'minimum': min_pl_thk, 'actual': this_pl_thk},
                'Stiffener section modulus': {'minimum': min_sec_mod, 'actual': min(this_secmod)* 1000**3},
                'Stiffener shear area': {'minimum': min_area, 'actual': this_area}}



class CylStru():
    ''' API class for all cylinder options.\n
     Calculation domains are:\n
    1.  'Unstiffened shell'\n
    2.  'Unstiffened panel'\n
    3.  'Longitudinal Stiffened shell'\n
    4.  'Longitudinal Stiffened panel'\n
    5.  'Ring Stiffened shell'\n
    6.  'Ring Stiffened panel'\n
    7.  'Orthogonally Stiffened shell'\n
    8.  'Orthogonally Stiffened panel'\n
    9.  'Unstiffened conical shell'\n

    Input is set through the setters. Changing the internal objects directly is not supported and may not
    be picked up.
     '''

    geotypes = api_helpers.CYLINDER_STRUCTURE_DOMAINS
    def __init__(self, calculation_domain: str = 'Unstiffened shell'):
        '''
        :param calculation_domain:   calculation domain, 'Unstiffened shell', 'Unstiffened panel',
                                'Longitudinal Stiffened shell', 'Longitudinal Stiffened panel', 'Ring Stiffened shell',
                                'Ring Stiffened panel', 'Orthogonally Stiffened shell', 'Orthogonally Stiffened panel'
        :type calculation_domain: str
        '''
        super().__init__()
        calculation_domain = api_helpers.normalize_domain_string(calculation_domain)
        geometry = api_helpers.geometry_id_for_domain(calculation_domain)
        self._load_type = api_helpers.cylinder_input_mode(calculation_domain)
        # Loads whose stresses or forces are derived from the geometry; converted again at evaluation.
        self._geometry_load = None
        self._ring_pitch_given = {}  # setter name -> explicitly given ring pitch, mm

        self._calculation_domain = api_helpers.cylinder_domain_with_input_mode(calculation_domain) \
            if calculation_domain in api_helpers.CYLINDER_STRUCTURE_DOMAINS else api_helpers.domain_for_geometry_id(geometry)
        self._CylinderMain = CylinderAndCurvedPlate()
        self._CylinderMain.geometry = geometry
        self._CylinderMain.ShellObj = Shell()
        if geometry in [1, 2, 9]:
            self._CylinderMain.LongStfObj = None
            self._CylinderMain.RingStfObj = None
            self._CylinderMain.RingFrameObj = None
        elif geometry in [3, 4]:
            self._CylinderMain.LongStfObj = Structure()
            self._CylinderMain.RingStfObj = None
            self._CylinderMain.RingFrameObj = None
        elif geometry in [5, 6]:
            self._CylinderMain.LongStfObj = None
            self._CylinderMain.RingStfObj = Structure()
            self._CylinderMain.RingFrameObj = None
        elif geometry in [7, 8]:
            self._CylinderMain.LongStfObj = Structure()
            self._CylinderMain.RingStfObj = None
            self._CylinderMain.RingFrameObj = Structure()

    def set_stresses(self, sasd = 0, smsd = 0, tTsd = 0, tQsd = 0, psd = 0, shsd = 0):
        '''
        Cylinder stresses.
        Use negative numbers for compression pressure, stresses and forces.

        :param sasd: Design axial stress, sa,sd [MPa]
        :type sasd: float
        :param smsd: Design bending stress, sm,sd [MPa]
        :type smsd: float
        :param tTsd: Design torsional stress, tT,sd [MPa]
        :type tTsd: float
        :param tQsd: Design shear stress, tQ,sd [MPa]
        :type tQsd: float
        :param psd: Design lateral pressure, psd [MPa]
        :type psd: float
        :param shsd: Additional hoop stress, sh,sd [MPa]
        :type shsd: float
        :return:
        :rtype:
        '''
        api_helpers.check_loads(sasd=sasd, smsd=smsd, tTsd=tTsd, tQsd=tQsd, psd=psd, shsd=shsd)

        if self._CylinderMain.geometry == 9:
            self.set_conical_stresses(sasd=sasd, smsd=smsd, tTsd=tTsd, tQsd=tQsd, psd=psd, shsd=shsd)
            return

        self._geometry_load = None  # the last load definition wins
        self._CylinderMain.sasd = api_helpers.mpa_to_pa(sasd)
        self._CylinderMain.smsd = api_helpers.mpa_to_pa(smsd)
        self._CylinderMain.tTsd = abs(api_helpers.mpa_to_pa(tTsd))
        self._CylinderMain.tQsd = abs(api_helpers.mpa_to_pa(tQsd))
        self._CylinderMain.psd = api_helpers.mpa_to_pa(psd)
        self._CylinderMain.shsd = api_helpers.mpa_to_pa(shsd)

    def set_forces(self, Nsd: float = 0, Msd: float = 0, Tsd: float = 0, Qsd: float = 0, psd: float = 0):
        '''
        Forces applied to cylinder.
        Use negative numbers for compression pressure, stresses and forces.

        :param Nsd: Design Axial force, Nsd [kN]
        :param Msd: Design bending mom., Msd [kNm]
        :param Tsd: Design torsional mom., Tsd [kNm]
        :param Qsd: Design shear force, Qsd [kN]
        :param psd: Design lateral pressure, psd [N/mm2]

        :return:
        '''
        api_helpers.check_loads(Nsd=Nsd, Msd=Msd, Tsd=Tsd, Qsd=Qsd, psd=psd)
        geometry = api_helpers.geometry_id_for_domain(self._calculation_domain)
        if geometry == 9:
            self.set_conical_forces(Nsd=Nsd, M1sd=Msd, M2sd=0, Tsd=Tsd, Q1sd=Qsd, Q2sd=0, psd=psd)
            return
        self._CylinderMain.psd = api_helpers.mpa_to_pa(psd)
        self._set_geometry_load(self._convert_forces, forces=[Nsd, Msd, Tsd, Qsd])

    def _convert_forces(self, forces):
        '''Cylinder forces to membrane stresses with the current geometry.'''
        geometry = self._CylinderMain.geometry
        longitudinal_stiffener = self._CylinderMain.LongStfObj
        sasd, smsd, tTsd, tQsd, shsd = helper_cylinder_stress_to_force_to_stress(
            stresses=None, forces=forces, geometry=geometry, shell_t=self._CylinderMain.ShellObj.thk,
            shell_radius=self._CylinderMain.ShellObj.radius,
            shell_spacing=None if longitudinal_stiffener is None else longitudinal_stiffener.spacing / 1000,
            hw=None if longitudinal_stiffener is None else longitudinal_stiffener.hw / 1000,
            tw=None if longitudinal_stiffener is None else longitudinal_stiffener.tw / 1000,
            b=None if longitudinal_stiffener is None else longitudinal_stiffener.b / 1000,
            tf=None if longitudinal_stiffener is None else longitudinal_stiffener.tf / 1000,
            CylinderAndCurvedPlate=CylinderAndCurvedPlate, length_unit='m')

        self._CylinderMain.sasd = sasd
        self._CylinderMain.smsd = smsd
        self._CylinderMain.tTsd = abs(tTsd)
        self._CylinderMain.tQsd = abs(tQsd)
        self._CylinderMain.shsd = shsd

    def _set_section_thickness(self):
        '''The shell plate thickness of the stiffener sections, in mm; the shell may be given after them.'''
        main = self._CylinderMain
        if main.ShellObj.thk is None:
            return
        for section in (main.LongStfObj, main.RingStfObj, main.RingFrameObj):
            if section is not None and section._web_height is not None:
                section.t = main.ShellObj.thk * 1000

    def _missing_inputs(self):
        '''Names of the setters that have not given what the evaluation needs.'''
        main = self._CylinderMain
        shell = main.ShellObj
        missing = []
        if main.geometry == 9:
            if None in (shell.thk, shell.cone_r1):
                missing.append('set_conical_shell_geometry')
        elif None in (shell.thk, shell.radius, shell.dist_between_rings):
            missing.append('set_shell_geometry')
        if None in (main._mat_yield, main._E, main._v, main._mat_factor):
            missing.append('set_material')
        if main._sasd is None and self._geometry_load is None:
            missing.append('set_stresses or set_forces')
        for section, excluded, setter in (
                (main.LongStfObj, False, 'set_longitudinal_stiffener'),
                (main.RingStfObj, main._ring_stiffener_excluded, 'set_ring_stiffener'),
                (main.RingFrameObj, main._ring_frame_excluded, 'set_ring_girder')):
            if section is not None and not excluded and section._web_height is None:
                missing.append(setter)
        if missing:
            return missing
        return [setter for value, setter in (
            (main._delta0, 'set_imperfection'), (main._fab_method_ring_stf, 'set_fabrication_method'),
            (main._end_cap_pressure_included, 'set_end_cap_pressure_included_in_stress'),
            (main._uls_or_als, 'set_uls_or_als'), (shell._k_factor, 'set_shell_buckling_parmeters'),
            (main._length_between_girders, 'set_length_between_girder'),
            (main._panel_spacing, 'set_panel_spacing')) if value is None]

    def _conversion_geometry(self):
        '''The geometry used to convert between forces and stresses, or None while it is incomplete.'''
        shell = self._CylinderMain.ShellObj
        if self._CylinderMain.geometry == 9:
            values = (shell.thk, shell.cone_r1, shell.cone_r2, shell.cone_length, shell.cone_alpha)
        else:
            stiffener = self._CylinderMain.LongStfObj
            values = (shell.thk, shell.radius) + (() if stiffener is None else (
                stiffener._web_height, stiffener._web_th, stiffener._flange_width, stiffener._flange_th,
                stiffener._spacing))
        return None if None in values else values

    def _core_loads(self):
        return tuple(getattr(self._CylinderMain, name, None) for name in (
            '_sasd', '_smsd', '_tTsd', '_tQsd', '_psd', '_shsd', '_cone_Nsd', '_cone_M1sd', '_cone_M2sd',
            '_cone_Tsd', '_cone_Q1sd', '_cone_Q2sd'))

    def _set_geometry_load(self, convert, **values):
        self._geometry_load = dict(convert=convert, values=values, geometry=None, loads=self._core_loads())
        self._apply_geometry_load()

    def _apply_geometry_load(self):
        '''Convert the last load definition again if the geometry differs from the one it was converted with.'''
        load = self._geometry_load
        if load is None:
            return
        if self._core_loads() != load['loads']:
            self._geometry_load = None  # loads defined directly on the cylinder object are newer
            return
        geometry = self._conversion_geometry()
        if geometry is not None and geometry != load['geometry']:
            load['convert'](**load['values'])
            load.update(geometry=geometry, loads=self._core_loads())

    def set_conical_shell_geometry(self, r1: float = 0, r2: float = 0, length: float = 0, thickness: float = 0):
        '''
        Set unstiffened conical shell geometry.

        :param r1: radius at one end of cone [mm]
        :param r2: radius at the other end of cone [mm]
        :param length: axial cone length, l [mm]
        :param thickness: nominal shell thickness [mm]
        '''
        api_helpers.check_input(positive=dict(r1=r1, r2=r2, length=length, thickness=thickness))
        shell = self._CylinderMain.ShellObj
        shell.thk = api_helpers.mm_to_m(thickness)
        shell.set_conical_geometry(
            api_helpers.mm_to_m(r1),
            api_helpers.mm_to_m(r2),
            api_helpers.mm_to_m(length),
        )
        self._CylinderMain.panel_spacing = shell.cone_equivalent_length()

    def set_conical_forces(self, Nsd: float = 0, M1sd: float = 0, M2sd: float = 0,
                           Tsd: float = 0, Q1sd: float = 0, Q2sd: float = 0, psd: float = 0):
        '''
        Set DNV-RP-C202 Sec. 4.2 conical shell force input.

        :param Nsd: design axial force [kN]
        :param M1sd: design bending moment about principal axis 1 [kNm]
        :param M2sd: design bending moment about principal axis 2 [kNm]
        :param Tsd: design torsional moment [kNm]
        :param Q1sd: design shear force parallel to principal axis 1 [kN]
        :param Q2sd: design shear force parallel to principal axis 2 [kN]
        :param psd: design lateral pressure [N/mm2]
        '''
        api_helpers.check_loads(Nsd=Nsd, M1sd=M1sd, M2sd=M2sd, Tsd=Tsd, Q1sd=Q1sd, Q2sd=Q2sd, psd=psd)
        self._CylinderMain.psd = api_helpers.mpa_to_pa(psd)
        self._set_geometry_load(self._convert_conical_forces, forces=(Nsd, M1sd, M2sd, Tsd, Q1sd, Q2sd))

    def _convert_conical_forces(self, forces):
        Nsd, M1sd, M2sd, Tsd, Q1sd, Q2sd = forces
        shell = self._CylinderMain.ShellObj
        self._CylinderMain._cone_Nsd = Nsd
        self._CylinderMain._cone_M1sd = M1sd
        self._CylinderMain._cone_M2sd = M2sd
        self._CylinderMain._cone_Tsd = Tsd
        self._CylinderMain._cone_Q1sd = Q1sd
        self._CylinderMain._cone_Q2sd = Q2sd
        governing = self._CylinderMain.conical_stress_state(
            min(val for val in [shell.cone_r1, shell.cone_r2] if val is not None)
        )
        self._CylinderMain.sasd = governing['sasd']
        self._CylinderMain.smsd = governing['smsd']
        self._CylinderMain.tTsd = abs(governing['tTsd'])
        self._CylinderMain.tQsd = abs(governing['tQsd'])
        self._CylinderMain.shsd = governing['shsd']
        # Force input: the hoop stress is p*r/te at every radius (4.2.4); there is no additional hoop stress.
        self._CylinderMain._cone_additional_shsd = 0.0

    def set_conical_stresses(self, sasd: float = 0, smsd: float = 0, tTsd: float = 0,
                             tQsd: float = 0, psd: float = 0, shsd: float = 0):
        '''
        Set conical shell stress input and derive equivalent directional forces.

        Scalar bending and shear stresses are mapped to principal axis 1:
        ``M2sd = 0`` and ``Q2sd = 0``.
        '''
        api_helpers.check_loads(sasd=sasd, smsd=smsd, tTsd=tTsd, tQsd=tQsd, psd=psd, shsd=shsd)
        self._CylinderMain.psd = api_helpers.mpa_to_pa(psd)
        self._set_geometry_load(self._convert_conical_stresses, sasd=sasd, smsd=smsd, tTsd=tTsd, tQsd=tQsd,
                                psd=psd, shsd=shsd)

    def _convert_conical_stresses(self, sasd, smsd, tTsd, tQsd, psd, shsd):
        shell = self._CylinderMain.ShellObj
        radius = min(val for val in [shell.cone_r1, shell.cone_r2] if val is not None)
        forces_with_shsd = helper_cylinder_stress_to_force_to_stress(
            stresses=(
                api_helpers.mpa_to_pa(sasd),
                api_helpers.mpa_to_pa(smsd),
                abs(api_helpers.mpa_to_pa(tTsd)),
                abs(api_helpers.mpa_to_pa(tQsd)),
                api_helpers.mpa_to_pa(shsd),
            ),
            geometry=self._CylinderMain.geometry,
            shell_t=shell.thk,
            shell_radius=radius,
            shell_spacing=shell.cone_equivalent_length(),
            CylinderAndCurvedPlate=CylinderAndCurvedPlate,
            conical=True,
            psd=psd,
            cone_r1=shell.cone_r1,
            cone_r2=shell.cone_r2,
            cone_alpha=shell.cone_alpha,
            shell_lenght_l=shell.cone_length,
            length_unit='m',
        )
        Nsd, M1sd, M2sd, Tsd, Q1sd, Q2sd = forces_with_shsd[:6]
        self._convert_conical_forces((Nsd, M1sd, M2sd, Tsd, Q1sd, Q2sd))
        self._CylinderMain.sasd = api_helpers.mpa_to_pa(sasd)
        self._CylinderMain.smsd = api_helpers.mpa_to_pa(smsd)
        self._CylinderMain.tTsd = abs(api_helpers.mpa_to_pa(tTsd))
        self._CylinderMain.tQsd = abs(api_helpers.mpa_to_pa(tQsd))
        self._CylinderMain.shsd = api_helpers.mpa_to_pa(shsd)
        # Stress input: shsd is an additional hoop stress on top of p*r/te (4.2.4), as for set_stresses.
        self._CylinderMain._cone_additional_shsd = api_helpers.mpa_to_pa(shsd)

    def set_material(self, mat_yield = KEEP, emodule = KEEP, material_factor = KEEP, poisson = KEEP):
        '''
        Set the material properties for all structure. An omitted property keeps its value from an earlier call;
        on first use the defaults are fy = 355 MPa, E = 210000 MPa, material factor 1.15 and poisson 0.3.

        :param mat_yield: material yield, fy,  given in MPa
        :type mat_yield: float
        :param emodule: elastic module, E, given in MPa
        :type emodule: float
        :param material_factor: material factor, typically 1.15 or 1.1
        :type material_factor: float
        :param poisson: poisson number of matieral
        :type poisson: float
        :return:
        :rtype:
        '''
        api_helpers.check_material(mat_yield, emodule, material_factor, poisson)
        main = self._CylinderMain
        for attribute, value, first_use in (('_mat_yield', mat_yield, 355), ('_E', emodule, 210000)):
            if value is not KEEP:
                setattr(main, attribute, api_helpers.mpa_to_pa(value))
            elif getattr(main, attribute, None) is None:
                setattr(main, attribute, api_helpers.mpa_to_pa(first_use))
        keep_or_set(main, '_v', poisson, 0.3)
        keep_or_set(main, '_mat_factor', material_factor, 1.15)

    def set_imperfection(self, delta_0 = KEEP):
        '''
        Initial out of roundness of stiffener: delta_0 * r
        An omitted value keeps the one from an earlier call (first use: the typical value 0.005).

        :param delta_0: Initial out of roundness of stiffener
        :type delta_0: float
        :return:
        :rtype:
        '''
        api_helpers.check_input(non_negative=dict(delta_0=delta_0))
        keep_or_set(self._CylinderMain, '_delta0', delta_0, 0.005)

    def set_fabrication_method(self, stiffener: str = KEEP, girder: str = KEEP):
        '''
        Fabrication method for stiffener and girder. Either 'Fabricated' or 'Cold formed'. An omitted method
        keeps its value from an earlier call (first use: 'Fabricated').

        :param stiffener: set fabrication method of stiffeners, either 'Fabricated' or 'Cold formed'
        :type stiffener: str
        :param girder: set fabrication method of girder, either 'Fabricated' or 'Cold formed'
        :type girder: str
        :return:
        :rtype:
        '''
        if stiffener is not KEEP:
            api_helpers.assert_choice(stiffener, api_helpers.FABRICATION_METHODS, 'stiffener fabrication method')
        if girder is not KEEP:
            api_helpers.assert_choice(girder, api_helpers.FABRICATION_METHODS, 'girder fabrication method')
        keep_or_set(self._CylinderMain, '_fab_method_ring_stf', stiffener, 'Fabricated')
        keep_or_set(self._CylinderMain, '_fab_method_ring_girder', girder, 'Fabricated')

    def set_end_cap_pressure_included_in_stress(self, is_included: bool = KEEP):
        '''
        State whether the axial stress input already includes the axial stress from pressure on end caps.

        DNV-RP-C202 Table 3-2, notes 1 and 2: if the axial stress does NOT include the end-cap pressure
        (is_included=False, the default), the hydrostatic pressure coefficient psi = 2 is used, which accounts
        for the pressure on the shell and the end caps. If it DOES include it (is_included=True), the lateral
        pressure coefficient psi = 4 is used so that the end-cap effect is not counted twice.

        An omitted value keeps the one from an earlier call (first use: False).

        :param is_included: True if the axial stress input includes the end-cap pressure contribution
        :type is_included: bool
        :return:
        :rtype:
        '''
        if is_included is not KEEP and is_included:
            warnings.warn('set_end_cap_pressure_included_in_stress(True) means the axial stress input already '
                          'includes the end-cap pressure (lateral pressure coefficient psi = 4). Earlier versions '
                          'documented True as "not included" but always used psi = 2; check that this is the '
                          'intended setting.', UserWarning, stacklevel=2)
        keep_or_set(self._CylinderMain, '_end_cap_pressure_included', is_included, False)
    def set_uls_or_als(self, kind = KEEP):
        '''
        This is used to calculate th resulting material factor.
        ALS is Accidental Limit State
        ULS is Ultimate Limit State
        An omitted value keeps the one from an earlier call (first use: 'ULS').

        :param kind: set load condition, either 'ULS' or 'ALS'
        :type kind: str
        :return:
        :rtype:
        '''
        if kind is not KEEP:
            api_helpers.assert_choice(kind, api_helpers.LIMIT_STATE_TYPES, 'limit state')
        keep_or_set(self._CylinderMain, '_uls_or_als', kind, 'ULS')
    def set_exclude_ring_stiffener(self, is_excluded: bool = True):
        '''
        If for example orthogonally stiffened cylinder is selected and there are no ring stiffeners, set this to True.
        In this case only ring girders are included.

        :param is_excluded: set no ring stiffeners
        :type is_excluded: bool
        :return:
        :rtype:
        '''
        self._CylinderMain._ring_stiffener_excluded = is_excluded
    def set_exclude_ring_frame(self, is_excluded: bool = True):
        '''
        If for example orthogonally stiffened cylinder is selected and there are no ring girder, set this to True.
        The resulting structure will then be only longitudinal and ring stiffeners.

        :param is_excluded: set no ring girders
        :type is_excluded: bool
        :return:
        :rtype:
        '''
        self._CylinderMain._ring_frame_excluded= is_excluded

    def set_length_between_girder(self, val: float = 0):
        '''
        Distance between the girders along the cylinder.

        :param val: length/span between girders (heavy ring frames), L_H in DNV-RP-C202 Figure 3-1 d, mm
        :type val: float
        :return:
        :rtype:
        '''
        api_helpers.check_input(non_negative=dict(val=val))
        self._CylinderMain.length_between_girders = api_helpers.mm_to_m(val)
    def set_panel_spacing(self, val: float = 0):
        '''
        In case a curved panel is selected, not a complete cylinder, this value sets the width of the panel.

        :param val: spacing between stiffeners
        :type val: float
        :return:
        :rtype:
        '''
        api_helpers.check_input(non_negative=dict(val=val))
        self._CylinderMain.panel_spacing = api_helpers.mm_to_m(val)

    def set_shell_geometry(self, radius: float = 0, thickness: float = 0,distance_between_rings: float = 0,
                           tot_length_of_shell: float = 0):
        '''
        Sets the baic parameters for the cylinder.

        :param radius: radius of cylinder
        :type radius: float
        :param thickness: thickness of cylinder
        :type thickness: float
        :param distance_between_rings: distance between girders
        :type distance_between_rings: float
        :param tot_length_of_shell: total length of the cylinder
        :type tot_length_of_shell: float
        :return:
        :rtype:
        '''
        api_helpers.check_input(positive=dict(radius=radius, thickness=thickness,
                                              distance_between_rings=distance_between_rings),
                                non_negative=dict(tot_length_of_shell=tot_length_of_shell))

        self._CylinderMain.ShellObj.radius = api_helpers.mm_to_m(radius)
        self._CylinderMain.ShellObj.thk = api_helpers.mm_to_m(thickness)
        self._CylinderMain.ShellObj.dist_between_rings = api_helpers.mm_to_m(distance_between_rings)
        if tot_length_of_shell == 0:
            # Setting a default.
            self._CylinderMain.ShellObj.length_of_shell = api_helpers.mm_to_m(distance_between_rings * 10)
            self._CylinderMain.ShellObj.tot_cyl_length = api_helpers.mm_to_m(distance_between_rings * 10)
        else:
            self._CylinderMain.ShellObj.tot_cyl_length = api_helpers.mm_to_m(tot_length_of_shell)
        self._set_section_thickness()

    def set_shell_buckling_parmeters(self, eff_buckling_length_factor: float = KEEP):
        '''
        Sets the buckling length paramenter of the cylinder. Used for global column buckling calculations.

        An omitted value keeps the one from an earlier call (first use: 1.0).

        :param eff_buckling_length_factor: effective length factor, column buckling
        :type eff_buckling_length_factor: float
        :return:
        :rtype:
        '''
        api_helpers.check_input(positive=dict(eff_buckling_length_factor=eff_buckling_length_factor))
        keep_or_set(self._CylinderMain.ShellObj, '_k_factor', eff_buckling_length_factor, 1.0)

    def set_longitudinal_stiffener(self, hw: float = 260, tw: float = 12, bf: float = 49,
                                   tf: float = 28, stf_type: str = 'bulb', spacing: float = KEEP):
        '''
        Sets the longitudinal stiffener dimensions. May be excluded.

        :param hw: web height
        :type hw: float
        :param tw: web thickness
        :type tw: float
        :param bf: flange width
        :type bf: float
        :param tf: flange thickness
        :type tf: float
        :param stf_type: stiffener type, either T, FB, L or L-bulb
        :type stf_type: str
        :param spacing: distance between stiffeners, mm. It is not derived from set_panel_spacing (the panel width).
            If omitted, 680 mm is used with a UserWarning.
        :type spacing: float

        '''
        if spacing is KEEP:
            spacing = 680
            warnings.warn('set_longitudinal_stiffener was called without spacing; the default 680 mm is used.',
                          UserWarning, stacklevel=2)
        api_helpers.check_stiffener(hw, tw, *api_helpers.flange_dimensions(stf_type, bf, tf), spacing)
        self._CylinderMain.LongStfObj.hw = hw
        self._CylinderMain.LongStfObj.tw = tw
        bf, tf = api_helpers.flange_dimensions(stf_type, bf, tf)
        self._CylinderMain.LongStfObj.b = bf
        self._CylinderMain.LongStfObj.tf = tf
        self._CylinderMain.LongStfObj.stiffener_type = api_helpers.normalize_bulb_stiffener_type(stf_type)
        self._CylinderMain.LongStfObj.spacing = spacing
        self._set_section_thickness()

    def set_ring_stiffener(self, hw: float = 260, tw: float = 12, bf: float = 49,
                                   tf: float = 28, stf_type: str = 'bulb', spacing: float = KEEP):
        '''
        Sets the ring stiffener dimensions. May be excluded.

        :param hw: web height
        :type hw: float
        :param tw: web thickness
        :type tw: float
        :param bf: flange width
        :type bf: float
        :param tf: flange thickness
        :type tf: float
        :param stf_type: stiffener type, either T, FB, L or L-bulb
        :type stf_type: str
        :param spacing: distance between stiffeners, mm. Not used by the check, where the ring distance is
                        distance_between_rings from set_shell_geometry; a different value given here gives a
                        UserWarning. Stored as 680 if omitted.
        :type spacing: float
        :return:
        :rtype:
        '''
        given = None if spacing is KEEP else spacing
        spacing = 680 if spacing is KEEP else spacing
        api_helpers.check_stiffener(hw, tw, *api_helpers.flange_dimensions(stf_type, bf, tf), spacing)


        self._CylinderMain.RingStfObj.hw = hw
        self._CylinderMain.RingStfObj.tw = tw
        bf, tf = api_helpers.flange_dimensions(stf_type, bf, tf)
        self._CylinderMain.RingStfObj.b = bf
        self._CylinderMain.RingStfObj.tf = tf
        self._CylinderMain.RingStfObj.stiffener_type = api_helpers.normalize_bulb_stiffener_type(stf_type)
        self._ring_pitch_given['set_ring_stiffener'] = given
        self._CylinderMain.RingStfObj.s = spacing
        self._set_section_thickness()

    def set_ring_girder(self, hw: float = 500, tw: float = 15, bf: float = 200,
                                   tf: float = 25, stf_type: str = 'T', spacing: float = KEEP):
        '''
        Sets the ring girder dimensions. May be excluded.

        :param hw: web height
        :type hw: float
        :param tw: web thickness
        :type tw: float
        :param bf: flange width
        :type bf: float
        :param tf: flange thickness
        :type tf: float
        :param stf_type: stiffener type, either T, FB, L or L-bulb
        :type stf_type: str
        :param spacing: distance between stiffeners, mm. Not used by the check, where the ring distance is
                        distance_between_rings from set_shell_geometry; a different value given here gives a
                        UserWarning. Stored as 700 if omitted.
        :type spacing: float
        :return:
        :rtype:
        '''
        given = None if spacing is KEEP else spacing
        spacing = 700 if spacing is KEEP else spacing
        api_helpers.check_stiffener(hw, tw, *api_helpers.flange_dimensions(stf_type, bf, tf), spacing)

        self._CylinderMain.RingFrameObj.hw = hw
        self._CylinderMain.RingFrameObj.tw = tw
        bf, tf = api_helpers.flange_dimensions(stf_type, bf, tf)
        self._CylinderMain.RingFrameObj.b = bf
        self._CylinderMain.RingFrameObj.tf = tf
        self._CylinderMain.RingFrameObj.stiffener_type = api_helpers.normalize_bulb_stiffener_type(stf_type)
        self._ring_pitch_given['set_ring_girder'] = given
        self._CylinderMain.RingFrameObj.s = spacing
        self._set_section_thickness()


    def _warn_ring_pitch(self):
        '''The ring distance of the shell is used; say so if a ring setter was given another one.'''
        main = self._CylinderMain
        used = main.ShellObj.dist_between_rings
        if used is None:
            return
        for setter in ('set_ring_stiffener', 'set_ring_girder'):    # an excluded ring is still in the results
            given = self._ring_pitch_given.get(setter)
            if given is not None and not math.isclose(given, used * 1000, rel_tol=1e-9):
                warnings.warn(f'{setter} spacing {given:g} mm differs from distance_between_rings '
                              f'{used * 1000:g} mm; {used * 1000:g} mm is used.', UserWarning, stacklevel=3)

    def get_buckling_results(self):
        '''
        Return a dict including all buckling results
        :return:
        :rtype:
        '''
        pending = self._geometry_load is not None and self._conversion_geometry() is None
        if pending:
            raise ValueError('missing input, call before evaluating: ' + ', '.join(self._missing_inputs()))
        self._apply_geometry_load()  # the geometry may have changed after the loads were set
        self._set_section_thickness()
        self._warn_ring_pitch()
        try:
            return self._CylinderMain.get_utilization_factors()
        except (AssertionError, AttributeError, TypeError) as err:
            missing = self._missing_inputs()
            if not missing:
                raise
            raise ValueError('missing input, call before evaluating: ' + ', '.join(missing)) from err
