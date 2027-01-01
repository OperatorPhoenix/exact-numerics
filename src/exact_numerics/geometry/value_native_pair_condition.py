"""Q1-Q3: a joint affine/quadratic antecedent for native value protection."""
from fractions import Fraction as Q
from . import native_tanh32_contract as N,native_tanh32_pair as P

LAW='joint-value-cone-native-pair-condition/v1'

def requirement(pair,lower,upper,tolerance,*,K,weight=1):
    N.need(isinstance(pair,P.Reader),'Admitted native pair component required')
    lo,hi,tau,k,w=map(N.rational,(lower,upper,tolerance,K,weight))
    N.need(lo<=hi and tau>=0 and k>0 and 0<w<=1,'Ordered range, nonnegative tolerance, positive K and SAME positive copy weight required')
    m=pair.pair(lo,hi,hi-lo);W=Q(m['baseline_independent_hulls'])
    alpha=Q(m['polynomial_displacement_coefficient'])
    beta=Q(m['table_join_budget'])+2*Q(m['one_execution_native_error'])
    diameter=Q(m['effective_delta_raw_upper']);rule='joint-cone-to-paired-modulus'
    if -N.IDENTITY<=lo<=hi<=N.IDENTITY:alpha,beta=Q(1),Q(0)
    if W<=tau:
        budget=diameter;rule='range-alone';cone_required=False
    elif alpha==0 and beta<=tau:
        budget=diameter;rule='uniform-native-envelope';cone_required=False
    elif alpha>0 and tau>beta:
        budget=min(diameter,(tau-beta)/alpha);cone_required=True
    else:
        budget=Q(0);rule='deterministic-raw-equality-required';cone_required=True
    return dict(law=LAW,raw_region=list(map(str,(lo,hi))),native_tolerance=str(tau),K=str(k),
        weight=str(w),raw_displacement_budget=str(budget),copied_budget=str(w*budget),
        copied_raw_region=list(map(str,(w*lo,w*hi))),cone_required=cone_required,rule=rule,
        predicate=dict(F='F_delta of the SAME copied incoming state and actual contacts',
            J='J_delta of those SAME variables',F_degree=2,J_degree=1,K_degree=0,
            inequality='F>=0 AND abs(J)<=copied_budget AND 4*K*F<=(copied_budget-abs(J))^2',
            raw_range='both actual copied raws lie in copied_raw_region; these are lambda*raw, not inputs to tanh'),
        native_modulus=dict(alpha=str(alpha),beta=str(beta),baseline_independent_hulls=str(W),
            witness=m),source_support_proved=False,original_family_proved=False,
        future_guarantee=False,zero_copy_admitted=False)

def check(pair,record,F_delta,J_delta):
    N.need(record.get('law')==LAW,'Complete joint requirement required')
    N.need(record==requirement(pair,*record['raw_region'],record['native_tolerance'],
                K=record['K'],weight=record['weight']),'Joint native requirement changed')
    f,j=map(N.rational,(F_delta,J_delta));k=Q(record['K']);d=Q(record['copied_budget'])
    N.need(f>=0,'The shared quadratic form must be nonnegative')
    center_slack=d-abs(j);square_slack=center_slack*center_slack-4*k*f
    ok=(not record['cone_required']) or center_slack>=0 and square_slack>=0
    return dict(law=LAW+'/check',status='conditional-implication' if ok else 'insufficient-joint-premise',
        F_delta=str(f),J_delta=str(j),center_slack=str(center_slack),square_slack=str(square_slack),
        native_tolerance=record['native_tolerance'] if ok else None,
        numeric_predicate_checked=True,source_support_proved=False,original_family_proved=False,
        missing_premise='the authenticated original pairs and native contacts satisfy the SAME raw region and joint predicate universally',
        bitwise_guarantee=False,policy_guarantee=False,coobservation_guarantee=False,future_guarantee=False)
