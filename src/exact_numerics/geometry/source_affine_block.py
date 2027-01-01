"""AB: merge complete affine source covectors before supporting contacts.

Pure proof arithmetic. The binding owns authenticated source, native premises,
uniform response guards and fixed-ancestry facts. No native/source evaluator.
"""
import numpy as np
from fractions import Fraction as Q
from . import continuous_source_carrier as F
from . import producer_native_rows as R
try:
    from ..construct import spatial_shared_pullback as P
except ImportError:
    P = None  # type: ignore[assignment]

LAW = 'shared-affine-source-block/v1'


def rational_array(values):
    v = np.asarray(values, object)
    out = [np.empty(v.shape), np.empty(v.shape)]
    for i in np.ndindex(v.shape):
        a = F.rational(Q(v[i]))
        for k in (0, 1): out[k][i] = a[k]
    return tuple(out)


def guard(argument):
    low, high = argument.bounds()
    R.need(((low >= 0) | (high <= 0)).all(), 'Unresolved source response guard')
    return low >= 0


def scalar_field(value, domain, count):
    value = tuple(np.broadcast_to(v, (count,)) for v in value)
    return F.Field(tuple(np.stack([v, np.zeros_like(v), np.zeros_like(v)]) for v in value),
                   F.point(np.zeros(count)), domain, np.zeros(count, bool))


def dense_pull(lam, weights):
    # lam: batch,out; weights: out,in, with outward coefficient intervals.
    return P.sum_axis(F.mul(tuple(v[:, :, None] for v in lam),
                            tuple(v[None] for v in weights)), 1)


class Block:
    """One complete shared affine DAG, with guards and source-bound contacts.

    controller contains the already verified K,k,J, not fitted row data.
    Independent output rows are only requests; every request first joins all
    routes to each source wire and then prices that wire's native contact.
    """
    def __init__(self, binding, fields, contacts, guards, controller, *, domain):
        self.b = binding
        self.fields, self.contacts, self.guards = fields, contacts, guards
        self.controller = controller
        self.domain = domain
        R.need(all(f.domain == domain for f in fields.values()), 'Mismatched shared assignment')
        self.cut = 's0063'
        self.order = [n['id'] for n in binding.graph['nodes'] if n['id'] in fields]
        for wire, mask in guards.items():
            n = binding.source.by[wire]
            R.need(n['kind'] == 'relu' and np.array_equal(mask, guard(fields[n['inputs'][0]])),
                   'Guard bank does not prove the actual source mask')
        R.need(set(guards) == {'s0057', 's0069', 's0012'}, 'Complete three-response guard bank required')
        R.need(controller['K'][0].shape == (64, 32) and controller['J'][0].shape == (64, 16),
               'Complete controller coefficient layouts required')

    def contract(self, requests):
        R.need(requests and set(requests) <= {'s0049', 's0082', 's0055', 's0057'},
               'Unsupported or empty complete block consumer')
        pending = {}; count = None
        for wire, value in requests.items():
            value = tuple(np.asarray(v, np.float64) for v in value)
            R.need(len(value) == 2 and value[0].shape == value[1].shape and
                   value[0].shape[1:] == self.fields[wire].shape and
                   np.isfinite(value[0]).all() and np.isfinite(value[1]).all() and
                   (value[0] <= value[1]).all(), 'Incomplete or invalid consumer layout')
            if count is None: count = len(value[0])
            R.need(len(value[0]) == count and count > 0, 'Mismatched consumer batch')
            pending[wire] = value
        bias = F.point(np.zeros(count)); error = F.point(np.zeros(count)); prices = []
        cut = None

        def join(wire, value):
            pending[wire] = P.add(pending[wire], value) if wire in pending else value

        def price(wire, lam, contact):
            nonlocal error
            R.need(contact is not None, 'Missing actual native contact for '+wire)
            paid = P.dot(lam, tuple(v[None] for v in contact))
            error = P.add(error, paid)
            prices.append(dict(wire=wire, lower=paid[0].tolist(), upper=paid[1].tolist(),
                               complete_coordinates=int(np.prod(contact[0].shape))))

        for wire in reversed(self.order):
            if wire not in pending: continue
            lam = pending.pop(wire); field = self.fields[wire]
            # Genuine constant ancestry only; a zero of a local guard does not
            # authorize substituting an outside-domain anchor.
            fixed = ~field.dependent
            literal = tuple(np.where(fixed[None], v, 0.0) for v in lam)
            bias = P.add(bias, P.dot(literal, F.point(self.b.native_left[wire][None])))
            lam = tuple(np.where(fixed[None], 0.0, v) for v in lam)
            if wire == self.cut:
                cut = lam; continue
            if not np.any(lam[0]) and not np.any(lam[1]): continue
            n = self.b.source.by[wire]; kind = n['kind']; original = n['inputs'][0]
            if wire == 's0055':
                # Q's whole controller component replaces all three source
                # operations at once. Its native test and joint contacts survive.
                c = self.controller
                bias = P.add(bias, P.dot(lam, tuple(v[None] for v in c['k'])))
                join('s0082', dense_pull(lam, c['K']))
                price('s0037', dense_pull(lam, c['J']), self.contacts['s0037'])
                price('s0055', lam, self.contacts[wire])
            elif kind == 'relu':
                R.need(wire in self.guards, 'Unproved response mask')
                join(original, P.scale(lam, self.guards[wire][None].astype(float)))
            elif kind == 'spatial_mean':
                extent = int(np.prod(self.fields[original].shape[1:]))
                R.need(extent == 64, 'Unadmitted native mean extent')
                value = F.mul(tuple(v[:, :, None, None] for v in lam), F.rational(Q(1,extent)))
                join(original, tuple(np.broadcast_to(v, (count,)+self.fields[original].shape) for v in value))
                price(wire, lam, self.contacts[wire])
            elif kind == 'eval_batch_norm':
                mu, _, gain, offset = [self.b.parameters[k] for k in n['parameters']]
                dims = (len(mu),)+(1,)*(len(field.shape)-1)
                slopes = [Q(float(g))/d for g,d in zip(gain,self.b.divisors[wire])]
                shifts = [Q(float(b))-s*Q(float(m)) for b,s,m in zip(offset,slopes,mu)]
                slope = tuple(v.reshape(dims) for v in rational_array(slopes))
                shift = tuple(v.reshape(dims) for v in rational_array(shifts))
                bias = P.add(bias, P.dot(lam, tuple(np.broadcast_to(v,field.shape)[None] for v in shift)))
                join(original, F.mul(lam, tuple(v[None] for v in slope)))
                price(wire, lam, self.contacts[wire])
            elif kind == 'conv2d':
                R.need(n['attrs']['dialect'] == 'f32-sequential', 'Unadmitted source convolution arithmetic')
                w = self.b.parameters[n['parameters'][0]]
                if len(n['parameters']) > 1:
                    b = self.b.parameters[n['parameters'][1]].reshape((-1,1,1))
                    bias = P.add(bias, P.dot(lam,F.point(np.broadcast_to(b,field.shape)[None])))
                join(original, P.convolution_adjoint(lam,w,self.fields[original].shape))
                price(wire, lam, self.contacts[wire])
            else: raise ValueError('Unadmitted source block operation '+kind)
        R.need(not pending, 'Unresolved source supplier '+str(list(pending)))
        if cut is None: cut = F.point(np.zeros((count,32,8,8)))
        result, inlet_price = self.inlet(cut, bias)
        result = F.with_remainder(result, error)
        return result, dict(law=LAW,domain=self.domain,complete_signed_consumer=True,
            named_contact_supports=prices,inlet=inlet_price,
            native_execution=0,zero_relaxation_gap_claim=False,
            cut_coefficients=cut)

    def inlet(self, lam, bias):
        count = len(lam[0]); result = scalar_field(bias,self.domain,count)
        rows = self.b.inlet_rows
        indices = [r['index'] for r in rows]
        coeff = tuple(v.reshape(count,-1)[:,indices] for v in lam)
        slopes = rational_array([r['calibrated'].slope for r in rows])
        shifts = rational_array([r['calibrated'].bias for r in rows])
        result = F.plus(result,scalar_field(P.dot(coeff,tuple(v[None] for v in shifts)),self.domain,count))
        role_prices = {}
        for role in ('plus','minus'):
            mask = np.asarray([r['role'] == role for r in rows])
            joined = P.sum_axis(F.mul(tuple(v[:,mask] for v in coeff),
                                      tuple(v[None,mask] for v in slopes)),1)
            supplier = self.b.suppliers[role].reshape((1,)).broadcast((count,))
            term = F.scale(supplier,joined)
            result = F.plus(result,term)
            role_prices[role] = dict(coefficient_lower=joined[0].tolist(),coefficient_upper=joined[1].tolist(),
                                    store_contact_width=float(np.max(term.remainder[1]-term.remainder[0])))
        lo,hi = self.b.original_interval
        radius = []
        for row in rows:
            a,b = (lo,hi) if row['role']=='plus' else (1-hi,1-lo)
            radius.append(row['calibrated'].radius.maximum(a,b))
        upper = rational_array(radius)[1]
        price = P.dot(coeff,F.symmetric(upper[None]))
        result = F.with_remainder(result,price)
        return result,dict(roles=role_prices,native_contact_lower=price[0].tolist(),
                           native_contact_upper=price[1].tolist(),complete_affected_rows=256,
                           independent_role_choices=False)
