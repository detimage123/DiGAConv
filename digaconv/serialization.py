"""Represent undefined numeric report values as JSON null, never as a score."""
import math
from numbers import Real, Integral


def json_ready(value):
    if isinstance(value,dict):return {k:json_ready(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_ready(v) for v in value]
    if isinstance(value,Real) and not isinstance(value,Integral):
        return float(value) if math.isfinite(value) else None
    return value
