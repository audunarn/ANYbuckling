'''Input checks shared by the member modules. Everything is in N, m and Pa.'''
import math
import numbers


class MemberInputError(ValueError):
    '''Input that is missing, not a finite number, physically impossible, or a section outside the verified range.'''


def number(value, name, low=None, high=None, strict=False):
    '''Return value as float. Refuse anything that is not a finite real number within the limits.'''
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise MemberInputError(f'{name} must be a number, not {value!r}')
    try:
        value = float(value)
    except (OverflowError, ValueError) as error:
        raise MemberInputError(f'{name} is outside the range of numbers') from error
    if not math.isfinite(value):
        raise MemberInputError(f'{name} must be finite, not {value}')
    if low is not None and (value <= low if strict else value < low):
        raise MemberInputError(f'{name} must be {"above" if strict else "at least"} {low:g}, not {value:g}')
    if high is not None and value > high:
        raise MemberInputError(f'{name} must be at most {high:g}, not {value:g}')
    return value


def positive(value, name, high=None):
    return number(value, name, 0.0, high, strict=True)


def modulus(value, name):
    '''Elastic modulus in Pa. A value given in MPa is refused, not converted.'''
    return number(value, f'{name} [Pa]', 1e9, 1e13)


def flag(value, name):
    if not isinstance(value, bool):
        raise MemberInputError(f'{name} must be True or False, not {value!r}')
    return value


def choice(value, name, options):
    if not isinstance(value, str) or value not in options:
        raise MemberInputError(f'{name} must be one of {", ".join(map(repr, options))}, not {value!r}')
    return value
