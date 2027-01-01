"""CR affine proof region for the complete reflected path and signed consumer.

Rows are ordinary producer_native_rows. Proof auxiliaries are existential,
never source replacements. The enclosing source owner must bind the complete
suffixes, affine head and native contacts to one original and runtime.
"""
from fractions import Fraction as Q
from . import producer_native_rows as R, complete_response_slope as S

LAW = 'complete-concave-path-existential-region/v1'


def region(record, suffix_keys, reference_reset, head_rows, head_bias,
           head_contact_keys, prefix, *, coordinate=1, contact_key=None,
           margin=0, strict=False):
    """CR-B/C; suffix_keys omits only the identically-zero final suffix."""
    S.need(record['law'] == S.LAW, 'Complete signed consumer required')
    depth=len(suffix_keys);size=len(reference_reset);count=len(record['coefficients'])
    S.need(depth>0 and size>0 and all(len(r)==size for r in suffix_keys), 'Complete suffix extent required')
    S.need(all(type(k) is int and 0<=k<=depth for k in reference_reset), 'Unadmitted reference suffix')
    S.need(len(head_rows)==len(head_bias)==len(head_contact_keys)==count, 'Complete affine head required')
    ports=[k for r in suffix_keys for k in r]+list(head_contact_keys)
    if contact_key is not None:ports.append(contact_key)
    S.need(all(isinstance(k,str) and k for k in ports) and len(set(ports))==len(ports),
           'Shared source ports must have unique roles; aliases require an enclosing source proof')
    c=list(map(Q,record['coefficients']));pi=record['positive_indices'];ni=record['negative_indices']
    S.need(pi==[i for i,v in enumerate(c) if v>0] and ni==[i for i,v in enumerate(c) if v<0]
           and list(record['n'])==[-c[i] for i in ni] and len(record['f'])==len(ni),
           'Complete signed response binding required')
    S.need(record['strips'], 'All complete selection strips required')
    u=[f'{prefix}/suffix-upper/{i}' for i in range(size)]
    z=[[f'{prefix}/response/{j}/{k}' for k in range(len(ni))] for j in range(len(record['strips']))]
    auxiliary=u+[k for row in z for k in row]
    S.need(not set(auxiliary)&set(ports), 'Proof variable aliases a source port')
    guards=[]
    for i in range(size):
        for k in range(depth):guards.append(R.row([(u[i],1),(suffix_keys[k][i],-1)],0,f'{prefix}/suffix/{k}/{i}'))
        guards.append(R.row([(u[i],1)],0,f'{prefix}/suffix/zero/{i}'))
    lower=[];upper=[]
    for j,source_row in enumerate(head_rows):
        indices=[i for i,w in source_row]
        S.need(len(set(indices))==len(indices) and all(type(i) is int and 0<=i<size for i in indices),
               'Complete combined affine incidence required')
        ls=[(head_contact_keys[j],1)];us=list(ls)
        for i,w in source_row:
            w=Q(w);k=reference_reset[i];lk=suffix_keys[k][i] if k<depth else None
            if w>=0:
                if lk is not None:ls.append((lk,w))
                us.append((u[i],w))
            else:
                ls.append((u[i],w))
                if lk is not None:us.append((lk,w))
        lower.append(R.row(ls,head_bias[j],f'{prefix}/head-lower/{j}'))
        upper.append(R.row(us,head_bias[j],f'{prefix}/head-upper/{j}'))
    comparisons=[]
    for j,s in enumerate(record['strips']):
        S.need(len(s['a'])==len(s['v'])==len(pi) and s['lower']<=s['upper'], 'Complete strip required')
        eta=Q(coordinate)-s['anchor']
        for k,(i,f) in enumerate(zip(ni,record['f'])):
            guards.append(R.row([(z[j][k],1)],0,f'{prefix}/response/{j}/{k}/nonnegative'))
            terms=[(z[j][k],1)]+[(key,-Q(a)) for key,a in upper[i]['coefficients'].items()]
            guards.append(R.row(terms,eta*f-Q(upper[i]['bias']),f'{prefix}/response/{j}/{k}/complete'))
        for endpoint,q in [('lower',s['lower']),('upper',s['upper'])]:
            terms=[(key,-n) for key,n in zip(z[j],record['n'])]
            bias=record['bias']-q*eta-Q(margin)
            if contact_key is not None:terms.append((contact_key,1))
            for i,a,v in zip(pi,s['a'],s['v']):
                coefficient=a+q*v;row=lower[i] if coefficient>=0 else upper[i]
                terms.extend((key,coefficient*Q(w)) for key,w in row['coefficients'].items())
                bias+=coefficient*Q(row['bias'])
            row=R.row(terms,bias,f'{prefix}/strip/{j}/{endpoint}');row['strict']=strict
            comparisons.append(row)
    return dict(law=LAW,guards=guards,comparisons=comparisons,source_ports=ports,
                suffix_upper_ports=u,response_ports=z,head_lower=lower,head_upper=upper,
                quantifiers='boundary fixed; suffix and response upper bounds existential',
                exact_equivalence='CP-F head-box sufficient region, not exact source decision region',
                suffix_depth=depth,suffix_extent=size,coordinate=str(Q(coordinate)),margin=str(Q(margin)),
                response_binding=dict(indices=list(ni),direction=list(map(str,record['f'])),
                                      anchors=[str(s['anchor']) for s in record['strips']]),
                source_admission_supplied_by_caller=True,source_family_proved=False,future_guarantee=False)


def least_witness(region, record, values, suffix_keys):
    """Construct the CR2 least proof bounds; never updates actual source state."""
    S.need(region['law']==LAW, 'Complete path region required')
    S.need(region['response_binding']==dict(indices=list(record['negative_indices']),
               direction=list(map(str,record['f'])),anchors=[str(s['anchor']) for s in record['strips']]),
           'Changed complete response binding')
    v={k:Q(x) for k,x in values.items()}
    S.need(set(region['source_ports'])<=set(v), 'Missing shared boundary port')
    S.need(len(suffix_keys)==region['suffix_depth'] and all(len(r)==region['suffix_extent'] for r in suffix_keys),
           'Changed suffix layout')
    S.need([k for row in suffix_keys for k in row]==region['source_ports'][:len(suffix_keys)*region['suffix_extent']],
           'Changed suffix roles')
    for i,key in enumerate(region['suffix_upper_ports']):v[key]=max([Q(0)]+[v[r[i]] for r in suffix_keys])
    for j,s in enumerate(record['strips']):
        eta=Q(region['coordinate'])-s['anchor']
        for key,i,f in zip(region['response_ports'][j],record['negative_indices'],record['f']):
            v[key]=max(Q(0),R.evaluate(region['head_upper'][i],v)-eta*f)
    S.need(all(R.evaluate(r,v)>=0 for r in region['guards']), 'Least witness violates a proof guard')
    return v
