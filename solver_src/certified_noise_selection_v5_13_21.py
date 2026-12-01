"""V5.13.21: bounded, *audited* H-infinity-based choice of exact observers.

The original finite search is heuristic.  This module can rigorously order a
small certified shortlist without asserting global optimality over augmentations.
If norm intervals overlap, minimizing their *certified upper bounds* is still a
well-defined selection rule, but is NOT a proof of actual norm ordering.
"""
from __future__ import annotations
import copy
import math
import sympy as sp
from noise_hinf_certificate_v5_13_20 import certify_hinf_interval, audit_hinf_interval


def _est(item):
    m=item['metrics']
    x=m.get('noise_estimated_peak_gain')
    if x is None:x=m.get('noise_sampled_peak_gain')
    try:
        x=float(x)
        return x if math.isfinite(x) and x>=0 else math.inf
    except (ValueError,TypeError,OverflowError):
        return math.inf


def select_certified_noise(pool,r,*,shortlist_size=3,decimal_places=4,
                           original_choice=None,refine_overlap_decimals=0):
    """Select smallest exact full-band *upper bound* from an audited shortlist.

    `pool` entries contain exact Lcal/observer/Z and screening metrics. The
    current heuristic winner is included in the shortlist when supplied.
    Only successful interval certificates enter the ranking.  Failure never
    becomes a mathematical claim about an uncertified candidate.
    """
    if not isinstance(shortlist_size,int) or shortlist_size<1:
        raise ValueError('shortlist_size must be >=1')
    if not 1<=decimal_places<=8:
        raise ValueError('decimal_places must be 1..8')
    if refine_overlap_decimals and not decimal_places<refine_overlap_decimals<=8:
        raise ValueError('refine_overlap_decimals must exceed initial decimal places and be <=8')
    if not pool:raise ValueError('No exact candidates')
    # Each distinct observer realization is independently verified upstream.
    ordered=sorted(pool,key=lambda item:(_est(item),item['id']))
    if original_choice is not None and shortlist_size>1:
        shortlist=ordered[:shortlist_size]
        if all(x['id']!=original_choice['id'] for x in shortlist):
            shortlist=ordered[:shortlist_size-1]+[original_choice]
    else:
        shortlist=ordered[:shortlist_size]
    # Avoid charging twice for exact identical observer realizations.
    fingerprints=set();unique=[]
    for item in shortlist:
        ob=item['observer']
        key=(tuple(ob['N']),tuple(ob['J']),tuple(ob['E']))
        if key in fingerprints:continue
        fingerprints.add(key);unique.append(item)
    entries=[];success=[]
    for item in unique:
        record={'candidate_id':item['id'],'source':item['source'],
                'screening_estimate':None if math.isinf(_est(item)) else _est(item),
                'exact_observer':{key:{'shape':[obmat.rows,obmat.cols],
                    'rows':[[str(x) for x in row] for row in obmat.tolist()]}
                    for key,obmat in ((k,item['observer'][k]) for k in ('N','J','E'))},
                'status':'NOT_CERTIFIED'}
        try:
            cert=certify_hinf_interval(item['observer'],r,
                 initial_estimate=record['screening_estimate'],
                 decimal_places=decimal_places)
            if not audit_hinf_interval(item['observer'],r,cert):
                raise AssertionError('Independent exact interval audit failed')
            record['status']='CERTIFIED'
            record['certificate']=cert
            success.append((item,record))
        except (ValueError,TypeError,ArithmeticError,AssertionError,OverflowError,
                sp.PolynomialError) as exc:
            record['reason']=str(exc)[:300]
        entries.append(record)
    if not success:
        return original_choice,{'status':'NO_CERTIFIED_CANDIDATE',
           'choice_rule':'Heuristic fallback; no numerical robustness claim',
           'shortlist_size_requested':shortlist_size,
           'certified_count':0,'failed_count':len(entries),
           'candidates':entries,'global_optimality_certified':False}

    def upper(pair):
        return sp.Rational(pair[1]['certificate']['upper_bound_exact'])
    def lower(pair):
        return sp.Rational(pair[1]['certificate']['lower_bound_exact'])
    best=min(success,key=lambda pair:(upper(pair),pair[0]['id']))
    def overlaps_best():
        return [entry for entry in success if entry[0]['id']!=best[0]['id']
                and not upper(best)<lower(entry)]
    refined=False
    if overlaps_best() and refine_overlap_decimals:
        # For a strict ordering, improve precision only for ambiguous competitors.
        # Replacing a certificate always requires a fresh independent audit.
        competitors=[best]+overlaps_best()
        for item,entry in competitors:
            try:
                new=certify_hinf_interval(item['observer'],r,
                      initial_estimate=entry['screening_estimate'],
                      decimal_places=refine_overlap_decimals)
                if not audit_hinf_interval(item['observer'],r,new):
                    raise AssertionError('Refined interval audit failed')
                entry['certificate']=new
                refined=True
            except (ValueError,TypeError,ArithmeticError,AssertionError,OverflowError,
                    sp.PolynomialError) as exc:
                entry['refinement_notice']=str(exc)[:200]
        best=min(success,key=lambda pair:(upper(pair),pair[0]['id']))
    other_certified=[pair for pair in success if pair[0]['id']!=best[0]['id']]
    strict=bool(other_certified) and all(upper(best)<lower(pair) for pair in other_certified)
    failures=len(entries)-len(success)
    status=('PROVED_LOWER_HINF_THAN_ALL_CERTIFIED_COMPARATORS'
            if strict and not failures else
            'MINIMUM_CERTIFIED_UPPER_BOUND_ORDERING_UNRESOLVED')
    selected=best[0]
    return selected,{
        'status':status,'choice_rule':'minimize the exact certified strict upper endpoint',
        'selected_candidate_id':selected['id'],
        'selected_source':selected['source'],
        'selected_certificate':copy.deepcopy(best[1]['certificate']),
        'selected_lower_exact':str(lower(best)),
        'selected_upper_exact':str(upper(best)),
        'shortlist_size_requested':shortlist_size,
        'distinct_realizations_compared':len(entries),
        'certified_count':len(success),'failed_count':failures,
        'refined_overlapping_intervals':refined,
        'strictly_better_than_each_certified_comparator':strict,
        'all_proposed_candidates_examined':len(entries)==len(pool),
        'global_optimality_certified':False,
        'limitations':'Certified only for exact tested realizations; no global augmentation optimum, and overlapping intervals do not prove actual norm ordering.',
        'candidates':entries}


def audit_certified_noise_selection(report,r):
    """Independent exact recomputation, including shortlist choice/ranking."""
    from audit_certificates_v5_13_9 import mat
    try:
        successes=[]
        for candidate in report['candidates']:
            if candidate['status']!='CERTIFIED':continue
            ob={k:mat(candidate['exact_observer'][k]) for k in ('N','J','E')}
            cert=candidate['certificate']
            if not audit_hinf_interval(ob,r,cert):return False
            successes.append(candidate)
        if len(successes)!=report['certified_count']:return False
        if not successes:
            return report['status']=='NO_CERTIFIED_CANDIDATE'
        best=min(successes,key=lambda e:(sp.Rational(e['certificate']['upper_bound_exact']),e['candidate_id']))
        if best['candidate_id']!=report['selected_candidate_id']:return False
        if report['selected_certificate']!=best['certificate']:return False
        if str(sp.Rational(best['certificate']['upper_bound_exact']))!=report['selected_upper_exact']:return False
        if str(sp.Rational(best['certificate']['lower_bound_exact']))!=report['selected_lower_exact']:return False
        strictly=all(sp.Rational(best['certificate']['upper_bound_exact'])<
                     sp.Rational(e['certificate']['lower_bound_exact'])
                     for e in successes if e['candidate_id']!=best['candidate_id']) and len(successes)>1
        if strictly!=report['strictly_better_than_each_certified_comparator']:return False
        failures=len(report['candidates'])-len(successes)
        expected=('PROVED_LOWER_HINF_THAN_ALL_CERTIFIED_COMPARATORS'
                  if strictly and not failures else
                  'MINIMUM_CERTIFIED_UPPER_BOUND_ORDERING_UNRESOLVED')
        return report['status']==expected and failures==report['failed_count']
    except (KeyError,ValueError,TypeError,ArithmeticError,sp.PolynomialError):
        return False
