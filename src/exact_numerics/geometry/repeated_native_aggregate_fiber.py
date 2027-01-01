"""Shared repeated-input aggregate fibers: affine sandwich and exact cell proofs.

No native arithmetic or source executor is called. Boundary proof construction
does infer new local instruction values, charged separately from inherited data.
"""
from fractions import Fraction as Q
from . import exact_rounding_preimage as R, native_additive_tail as T
from . import ordered_affine_native as O, producer_native_rows as P

LAW = 'shared-repeated-native-aggregate-fiber/v1'


def parameters(fmt, n):
    f = R.format_spec(fmt)
    bias = 2**(f['exponent_bits']-1)-1
    u = R.power2(-f['fraction_bits']-1)
    eta = R.power2(1-bias-f['fraction_bits'])
    P.need(type(n) is int and n >= 1 and (n+2)*u < 1, 'Admitted ordered aggregate extent required')
    d = 1-(n+2)*u
    result = (n+2)*u/d, (2*n+1)*eta/d
    if f == R.format_spec('binary32'):
        P.need(result == O.parameters(n), 'Changed inherited native allowance')
    return result


def cell_witness(fmt, precursor):
    """Nominate by integer arithmetic, then certify in the owned exact RNE cell."""
    f = R.format_spec(fmt)
    z = Q(precursor)
    if z == 0:
        bits = 0
    else:
        x = abs(z)
        e = x.numerator.bit_length()-x.denominator.bit_length()
        if x < R.power2(e):
            e -= 1
        bias = 2**(f['exponent_bits']-1)-1
        e = max(1-bias, e)
        q = x / R.power2(e-f['fraction_bits'])
        n, rem = divmod(q.numerator, q.denominator)
        if 2*rem > q.denominator or 2*rem == q.denominator and n % 2:
            n += 1
        if n == 2**(f['fraction_bits']+1):
            n //= 2
            e += 1
        P.need(e <= bias, 'Exact precursor rounds outside finite native domain')
        exponent = 0 if n < 2**f['fraction_bits'] else e+bias
        fraction = n if exponent == 0 else n-2**f['fraction_bits']
        bits = (exponent << f['fraction_bits']) | fraction
        if z < 0 and bits:
            bits |= 1 << (f['exponent_bits']+f['fraction_bits'])
    P.need(R.contains(R.cell(f, bits), z), 'Rational candidate fails its exact native cell')
    return bits


def interval(rows):
    """Intersect a*u+b>=0 with [0,1], retaining signed/zero slopes."""
    lo, hi = Q(0), Q(1)
    for a, b in rows:
        a, b = Q(a), Q(b)
        if not a:
            if b < 0:
                return None
        elif a > 0:
            lo = max(lo, -b/a)
        else:
            hi = min(hi, -b/a)
        if lo > hi:
            return None
    return lo, hi


def merge(blocks):
    out = []
    for lo, hi in sorted(blocks):
        if lo > hi:
            continue
        if out and lo <= out[-1][1]+1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def subtract(block, covered):
    if block is None:
        return []
    lo, hi = block
    out = []
    for a, b in merge(covered):
        if b < lo or a > hi:
            continue
        if lo < a:
            out.append([lo, a-1])
        lo = max(lo, b+1)
    if lo <= hi:
        out.append([lo, hi])
    return out


def enclosure(fmt, rows):
    P.need(type(rows) is list and rows, 'Complete nonempty shared row family required')
    necessary, sufficient, prepared = [], [], []
    zero_ok = True
    largest = Q(R.finite_domain(fmt)['largest_finite'])
    for row in rows:
        P.need(set(row) == {'id', 'weights', 'lower', 'upper'} and type(row['id']) is str,
               'Explicit source row, weights and complete target fiber required')
        weights = [R.decoded(fmt, b)['value'] for b in row['weights']]
        gamma, nu = parameters(fmt, len(weights))
        A, B = sum(weights, Q(0)), sum(map(abs, weights), Q(0))
        P.need((1+gamma)*B+nu < largest/2, 'Finite aggregate intermediates not proved')
        lo, hi = Q(row['lower']), Q(row['upper'])
        P.need(-largest <= lo <= hi <= largest, 'Finite ordered target interval required')
        a, b = A-gamma*B, A+gamma*B
        necessary += [(b, nu-lo), (-a, hi+nu)]
        sufficient += [(a, -nu-lo), (-b, hi-nu)]
        zero_ok &= lo <= 0 <= hi
        prepared.append(dict(id=row['id'], signed=str(A), absolute=str(B), gamma=str(gamma), underflow=str(nu)))
    n, s = interval(necessary), interval(sufficient)
    P.need(s is None or n is not None and n[0] <= s[0] <= s[1] <= n[1], 'Invalid interval sandwich')
    def native(v):
        if v is None:
            return None
        b = T.inward(fmt, *v, True, True)
        return None if b is None else [b['first']['rank'], b['last']['rank']]
    nr, sr = native(n), native(s)
    safe = [] if sr is None else [sr]
    if zero_ok:
        z = T.rank_of(fmt, 0)
        P.need(nr is not None and nr[0] <= z <= nr[1], 'Zero violates necessary enclosure')
        safe.append([z, z])
    safe = merge(safe)
    unknown = subtract(nr, safe)
    return dict(rows=prepared,
        necessary_real=None if n is None else list(map(str, n)),
        sufficient_real=None if s is None else list(map(str, s)),
        necessary_native=nr, sufficient_native=sr, exact_zero_membership=zero_ok,
        admitted_without_instruction_proofs=safe, residual_blocks=unknown,
        residual_count=sum(b-a+1 for a, b in unknown))


def instruction_witness(fmt, row, input_bits):
    u = R.decoded(fmt, input_bits)['value']
    value, steps = Q(0), []
    for weight in row['weights']:
        product = cell_witness(fmt, R.decoded(fmt, weight)['value']*u)
        result = cell_witness(fmt, value+R.decoded(fmt, product)['value'])
        steps.append(dict(product_bits=product, sum_bits=result))
        value = R.decoded(fmt, result)['value']
    return dict(row_id=row['id'], steps=steps,
        admitted=Q(row['lower']) <= value <= Q(row['upper']))


def verify_instruction(fmt, row, input_bits, proof):
    P.need(proof['row_id'] == row['id'] and len(proof['steps']) == len(row['weights']), 'Changed ordered row binding')
    u = R.decoded(fmt, input_bits)['value']
    value = Q(0)
    for weight, step in zip(row['weights'], proof['steps']):
        z = R.decoded(fmt, weight)['value']*u
        P.need(R.contains(R.cell(fmt, step['product_bits']), z), 'Product cell loses shared input or weight')
        z = value+R.decoded(fmt, step['product_bits'])['value']
        P.need(R.contains(R.cell(fmt, step['sum_bits']), z), 'Ordered addition cell failed')
        value = R.decoded(fmt, step['sum_bits'])['value']
    accepted = Q(row['lower']) <= value <= Q(row['upper'])
    P.need(proof['admitted'] == accepted, 'Changed complete target membership')
    return accepted


def derive(fmt, rows, *, budget=4096):
    fmt = R.format_spec(fmt)
    P.need(type(budget) is int and budget >= 0, 'Declared finite proof budget required')
    enc = enclosure(fmt, rows)
    complete = enc['residual_count'] <= budget
    proofs, good = [], list(enc['admitted_without_instruction_proofs'])
    instructions = 0
    if complete:
        for lo, hi in enc['residual_blocks']:
            for rank in range(lo, hi+1):
                bits = R.finite_rank(fmt, rank)['bits']
                p = []
                for row in rows:
                    witness = instruction_witness(fmt, row, bits)
                    accepted = verify_instruction(fmt, row, bits, witness)
                    p.append(witness)
                    instructions += 2*len(witness['steps'])
                    if not accepted:
                        break
                if accepted:
                    good.append([rank, rank])
                proofs.append(dict(rank=rank, bits=bits, admitted=accepted, rows=p))
    result = dict(law=LAW, format=fmt, source_rows=rows, budget=budget, enclosure=enc,
        status='COMPLETE' if complete else 'INCOMPLETE_BOUNDARY_CERTIFICATES',
        admitted_native_blocks=merge(good), boundary_proofs=proofs,
        unresolved_native_blocks=[] if complete else enc['residual_blocks'],
        local_instruction_cell_certificates=instructions,
        native_primitive_calls=0, complete_source_executions=0, model_queries=0,
        source_original_coupling='all rows and occurrences use the same native amplitude',
        whole_model_topology_proved=False, actual_future_proved=False)
    verify(result)
    return result


def verify(record):
    P.need(record.get('law') == LAW, 'Repeated shared-input fiber law required')
    fmt, rows = record['format'], record['source_rows']
    enc = enclosure(fmt, rows)
    P.need(record['enclosure'] == enc, 'Changed complete affine sandwich or source weights')
    complete = enc['residual_count'] <= record['budget']
    P.need(record['status'] == ('COMPLETE' if complete else 'INCOMPLETE_BOUNDARY_CERTIFICATES'), 'Changed coverage claim')
    good = list(enc['admitted_without_instruction_proofs'])
    expected = [r for lo, hi in enc['residual_blocks'] for r in range(lo, hi+1)] if complete else []
    P.need([p['rank'] for p in record['boundary_proofs']] == expected, 'Missing or reordered residual input proof')
    instructions = 0
    for p in record['boundary_proofs']:
        P.need(p['bits'] == R.finite_rank(fmt, p['rank'])['bits'], 'Changed native amplitude')
        P.need(0 < len(p['rows']) <= len(rows), 'Empty or oversized joint proof')
        flags = []
        for row, witness in zip(rows, p['rows']):
            flags.append(verify_instruction(fmt, row, p['bits'], witness))
            instructions += 2*len(witness['steps'])
        accepted = all(flags) and len(flags) == len(rows)
        P.need(all(flags[:-1]) and (accepted or not flags[-1]), 'Missing joint row obligation')
        P.need(p['admitted'] == accepted, 'Changed shared fiber membership')
        if accepted:
            good.append([p['rank'], p['rank']])
    P.need(record['admitted_native_blocks'] == merge(good), 'Changed proved native interval union')
    P.need(record['unresolved_native_blocks'] == ([] if complete else enc['residual_blocks']), 'Unreported open inputs')
    P.need(record['local_instruction_cell_certificates'] == instructions, 'Uncharged local proof reconstruction')
    return dict(verified=True, complete=complete, local_instruction_cell_certificates=instructions)


def intersect_real(a, b):
    lo, hi = max(Q(a['lower']), Q(b['lower'])), min(Q(a['upper']), Q(b['upper']))
    lc = all(v['lower_closed'] for v in (a, b) if Q(v['lower']) == lo)
    uc = all(v['upper_closed'] for v in (a, b) if Q(v['upper']) == hi)
    if lo > hi or lo == hi and not (lc and uc):
        return None
    return dict(lower=str(lo), upper=str(hi), lower_closed=lc, upper_closed=uc)


def real_preimage(fmt, blocks, *, reflected=False):
    result = []
    unit = dict(lower='0', upper='1', lower_closed=True, upper_closed=True)
    for lo, hi in blocks:
        lower = R.cell(fmt, R.finite_rank(fmt, lo)['bits'])
        upper = R.cell(fmt, R.finite_rank(fmt, hi)['bits'])
        if reflected:
            item = dict(lower=str(1-Q(upper['upper'])), upper=str(1-Q(lower['lower'])),
                lower_closed=upper['upper_closed'], upper_closed=lower['lower_closed'])
        else:
            item = dict(lower=lower['lower'], upper=upper['upper'],
                lower_closed=lower['lower_closed'], upper_closed=upper['upper_closed'])
        item = intersect_real(item, unit)
        if item is not None:
            result.append(item)
    return sorted(result, key=lambda r: Q(r['lower']))


def coupled_original(plus, minus):
    verify(plus); verify(minus)
    P.need(plus['format'] == minus['format'], 'Both original input stores require the same format')
    p = real_preimage(plus['format'], plus['admitted_native_blocks'])
    m = real_preimage(minus['format'], minus['admitted_native_blocks'], reflected=True)
    values = []
    for a in p:
        for b in m:
            c = intersect_real(a, b)
            if c is not None:
                values.append(c)
    return dict(law=LAW+'/coupled-original',
        complete=plus['status'] == minus['status'] == 'COMPLETE',
        original_guard='0<=t<=1; plus=RN(t), minus=RN(1-t), same t in every role',
        intervals=sorted(values, key=lambda r: Q(r['lower'])),
        numerical_complement_identity_assumed=False,
        scope='exact original fiber if complete; otherwise proved inner subset only',
        legal_board_or_actual_future_proved=False)
