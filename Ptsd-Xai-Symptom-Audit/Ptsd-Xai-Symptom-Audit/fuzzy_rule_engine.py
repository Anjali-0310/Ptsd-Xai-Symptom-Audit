"""Deterministic 12-rule score transformation used for ablation only.

This is an authored research policy, not a clinically validated rule system.
Input binary indicators must already be normalized to 0=No and 1=Yes.
"""
from __future__ import annotations
import numpy as np

DEFAULT_BOUNDS = {0:(0.00,0.08), 1:(0.00,0.35), 2:(0.25,0.60), 3:(0.50,1.00)}
DEFAULT_MULTIPLIERS = {'Low':1.2,'Medium':1.0,'High':0.6}


def apply_rule_policy(raw_probability, *, indicator_count, resilience_score,
                      low_cut=23, high_cut=37, bounds=None, multipliers=None):
    """Apply rule table to probabilities. Returns (adjusted_scores, audit_details).

    Indicator count S = number of positive values among the five trauma indicators
    plus psychiatric_history. S is capped into states 0, 1, 2, and >=3.
    Resilience categories: Low < low_cut; Medium < high_cut; otherwise High.
    """
    p=np.asarray(raw_probability,dtype=float)
    s=np.asarray(indicator_count,dtype=int)
    r=np.asarray(resilience_score,dtype=float)
    if not (p.shape == s.shape == r.shape):
        raise ValueError('raw_probability, indicator_count, and resilience_score must have equal shapes')
    if np.any((p<0)|(p>1)): raise ValueError('raw_probability must be in [0,1]')
    bounds = DEFAULT_BOUNDS if bounds is None else bounds
    multipliers = DEFAULT_MULTIPLIERS if multipliers is None else multipliers
    state=np.minimum(s,3)
    low=np.array([bounds[int(k)][0] for k in state],dtype=float)
    high=np.array([bounds[int(k)][1] for k in state],dtype=float)
    categories=np.where(r<low_cut,'Low',np.where(r<high_cut,'Medium','High'))
    mult=np.array([multipliers[str(c)] for c in categories],dtype=float)
    clipped=np.minimum(np.maximum(p,low),high)
    adjusted=np.clip(clipped*mult,0.01,0.95)
    return adjusted, {'indicator_count':s,'rule_state':state,'resilience_category':categories,
                      'lower_bound':low,'upper_bound':high,'multiplier':mult,
                      'pre_multiplier_score':clipped,'adjusted_score':adjusted}
