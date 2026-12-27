'''
Buckling of beams and columns (members), as opposed to the plates and shells in the rest of the package.

Units are N, m and Pa in all input and output::

    from anybuckling.members import MemberSection, check_ec3

    heb200 = MemberSection.rolled_i(h=0.200, b=0.200, tw=0.009, tf=0.015, r=0.018)
    result = check_ec3(heb200, fy=355e6, length=4.0, buckling_length_y=4.0, buckling_length_z=4.0,
                       buckling_length_t=4.0, N=-500e3, My=(80e3, 0.0), Mz=(10e3, 0.0))
    result.passed, result.uf, result.governing        # True, 0.776, 'beam-column (6.62)'
'''
from ._input import MemberInputError
from .ec3 import MemberResult, NationalValues, check_ec3
from .sections import MemberSection

__all__ = ['MemberInputError', 'MemberResult', 'MemberSection', 'NationalValues', 'check_ec3']
