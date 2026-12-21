#!/usr/bin/env python3
"""Exact, local ADM diagnostics; not a nonlinear BD constraint proof.

LdGS (M-only sector): S = integral sqrt(-g)[R/(2 kappa)
 - 1/2 G_AB(q) g^{mu nu} partial_mu q^A partial_nu q^B - V(q)],
 q = independent components of M = E g^{-1} E.T.
ADM: M = E_i gamma^{ij} E_j.T - Q Q.T/N**2, Q=E_0-E_i beta^i.
H_m = N[p.T G^- p/(2 sqrt(gamma)) + sqrt(gamma) U]
      + beta^i p_A partial_i q^A + primary-constraint multipliers,
where p lies in image(G); G^- is only a local inverse on that image.
Two-EH comparator only: W_n=[t^n]det(E_+ + t E_-).
Zero-shift condition: V(-x**2,r_i**2)=A(r_i)+x B(r_i), x=L/N>0.
Actual quadratic target metric: projector + minor block + amplitudes;
its rank is eight, not ten, with positive coefficients on a smooth stratum.
All gates below are exact symbolic equalities/ranks; no floating tolerance.
Run: python -B ldgs_adm.py [--mutate wedge|fp|canonical|kinetic|det|shift|polynomial-shift]
Each mutation deliberately breaks a load-bearing gate and must exit nonzero.
"""
from argparse import ArgumentParser
from itertools import combinations
import platform
from time import perf_counter

import sympy as s


def elementary(values, degree):
    return sum((s.prod(c) for c in combinations(values, degree)), s.S.Zero)


def equal(actual, expected, label):
    delta = actual - expected
    entries = list(delta) if isinstance(delta, s.MatrixBase) else [delta]
    if any(s.simplify(x) != 0 for x in entries):
        raise AssertionError(label + ': residual ' + str(delta))


def reject(actual, expected, label):
    """The same equality consumer must reject the supplied broken identity."""
    try:
        equal(actual, expected, label)
    except AssertionError:
        return
    raise AssertionError('mutation escaped: ' + label)


def diagonal(mutation):
    N, L = s.symbols('N L', positive=True)
    a = s.symbols('a1:4', positive=True)
    b = s.symbols('b1:4', positive=True)
    r = [b[i]/a[i] for i in range(3)]
    volume = s.prod(a)
    for sign in (1, -1):  # signed tetrad branch, not an absolute-value shortcut
        for n in range(5):
            density = N*volume*elementary([sign*L/N] + r, n)
            if mutation == 'wedge' and sign == 1 and n == 1:
                density += L**2/N
            equal(s.diff(density, N, 2), 0, 'signed wedge lapse')
            equal(s.diff(density, L, 2), 0, 'signed wedge second lapse')
    c = s.symbols('c0:5')
    spatial = [z**2 for z in r]
    B = sum(c[n]*elementary(spatial, n-1) for n in range(1, 5))
    V = sum(c[n]*elementary([-L**2/N**2]+spatial, n) for n in range(5))
    equal(s.diff(N*V, N, 2), -2*L**2*B/N**3, 'polynomial curvature')
    equal(s.diff(N*V, L, 2), -2*B/N, 'polynomial second-lapse curvature')
    # Compare coefficients using independent positive spatial eigenvalues x_i.
    x = s.symbols('x1:4', positive=True)
    polynomial = s.Poly(sum(c[n]*elementary(x, n-1) for n in range(1, 5)), *x)
    equal(s.Matrix([s.solve(polynomial.coeffs(), c[1:])[z] for z in c[1:]]),
          s.zeros(4, 1), 'only constant polynomial family')
    # An explicit non-HR, non-polynomial counterexample to diagonal uniqueness.
    A, Bnon = sum(z**4 for z in x), s.exp(sum(x))
    equal(s.diff(N*(A+(L/N)*Bnon), N, 2), 0, 'general temporal affine family')
    equal(s.diff(N*(A+(L/N)*Bnon), L, 2), 0, 'general second-lapse affine family')
    y = s.symbols('y', negative=True)
    F = A+s.sqrt(-y)*Bnon
    equal(2*y*s.diff(F, y, 2)+s.diff(F, y), 0, 'temporal ODE')
    reject(s.diff(N*((L/N)**2+A), N, 2), 0, 'squared temporal root')
    print('diagonal: 10 signed wedge cases; polynomial obstruction; non-HR affine counterexample')


def quadratic(mutation):
    z = s.symbols('z0:4')
    c = s.symbols('c0:5')
    for sign in (1, -1):
        values = [sign*(1+z[0])**2]+[(1+t)**2 for t in z[1:]]
        V = sum(c[n]*elementary(values, n) for n in range(5))
        tuning = ({c[1]: -3*c[2]-3*c[3]-c[4]} if sign == 1 else
                  {c[1]: 3*c[3]+2*c[4], c[2]: -2*c[3]-c[4]})
        H = s.hessian(V, z).subs(dict.fromkeys(z, 0)).subs(tuning).applyfunc(s.expand)
        equal(H[0, 0], 0, 'coframe diagonal temporal square')
        equal(H[1, 1], 0, 'coframe diagonal spatial square')
        target = 4*(c[2]+2*c[3]+c[4]) if sign == 1 else 0
        if mutation == 'fp' and sign == -1:
            target = -8*(c[3]+c[4])
        equal(H[0, 1], target, 'coframe temporal-spatial cross')
        equal(H[1, 2], target if sign == 1 else -8*(c[3]+c[4]), 'spatial cross')
        equal(s.Matrix([s.diff(V, t).subs(dict.fromkeys(z, 0)).subs(tuning)
                        for t in z]), s.zeros(4, 1), 'coframe tadpoles')
    N, r = s.symbols('N r', positive=True)
    for sign in (1, -1):
        V = sum(c[n]*elementary([sign/N**2, r**2, r**2, r**2], n)
                for n in range(5))
        tuning = ({c[1]: -3*c[2]-3*c[3]-c[4]} if sign == 1 else
                  {c[1]: 3*c[3]+2*c[4], c[2]: -2*c[3]-c[4]})
        curvature = s.diff(N*V, N, 2).subs(tuning)
        expected = (2*(r**2-1)*(3*c[2]+3*(r**2+1)*c[3]+(r**4+r**2+1)*c[4])/N**3
                    if sign == 1 else -2*(r**2-1)**2*(3*c[3]+(r**2+2)*c[4])/N**3)
        equal(curvature, expected, 'tuned nonlinear polynomial curvature')
        if sign == 1:
            equal(curvature.subs({r: 2, c[2]: 7, c[3]: 0, c[4]: -1}), 0,
                  'eta accidental cancellation with nonzero quadratic mass')
    # Nonzero mass, accidental cancellation at r=2: not "every r != 1".
    equal(expected.subs({r: 2, c[3]: 2, c[4]: -1}), 0, 'compact accidental cancellation')
    print('quadratic: eta and compact coframe coefficients/tadpoles; tuned curvature is generic, not universal')


def canonical(mutation):
    N, L, beta, b = s.symbols('N L beta b', positive=True)
    ginv = s.Matrix([[-1/N**2, beta/N**2],
                    [beta/N**2, 1-beta**2/N**2]])
    E = s.diag(L, b)
    M = E*ginv*E.T
    Q = E[:, 0]-beta*E[:, 1]
    equal(M, E[:, 1]*E[:, 1].T-Q*Q.T/N**2, 'nonzero shift ADM identity')
    # Pullback of an arbitrary singular/regular target Hessian uses the full J.
    n, v, e0, e1 = s.symbols('n v e0 e1', real=True)
    q = s.Matrix([-e0**2/n**2, e0*e1*v/n**2, e1**2*(1-v**2/n**2)])
    coords = s.Matrix([n, v, e0, e1])
    J = q.jacobian(coords)
    G = s.diag(2, 0, 3)  # deliberately singular: no hidden inverse(G)
    H = J.T*G*J
    if mutation == 'canonical':
        H[0, 2] = H[2, 0] = 0  # dropping the lapse-coframe mixing is the false ghost
    nullN = s.Matrix([n, v, e0, 0])  # diagonal E chart also rescales its shift
    equal(H*nullN, s.zeros(4, 1), 'pulled-back ADM primary')
    equal(H.rank(), 2, 'singular target rank retained')
    # Scalar one-form: P_N=p_N+L p_L/N; p_L=(dq/dL) pi.
    pi = s.symbols('pi')
    q0 = -L**2/N**2
    equal(pi*s.diff(q0, N)+(L/N)*pi*s.diff(q0, L), 0, 'canonical lapse primary')
    reject(s.diag(H[0, 0], H[2, 2])*s.Matrix([n, e0]), s.zeros(2, 1), 'false unmixed lapse Hessian')
    # Generic 4D congruence has rank ten and six fibre directions, not sixteen q's.
    A = s.diag(3, 1, 2, 4)
    eta = s.diag(-1, 1, 1, 1)
    columns = []
    for i in range(4):
        for j in range(4):
            dA = s.zeros(4); dA[i, j] = 1
            dM = dA*eta*A.T+A*eta*dA.T
            columns.append(s.Matrix([dM[k, l] for k in range(4) for l in range(k, 4)]))
    equal(s.Matrix.hstack(*columns).rank(), 10, 'congruence quotient rank')
    print('canonical: nonzero shift identity; singular Hessian rank 2; lapse primary; quotient rank 10/16')


def target_metric(mutation):
    # Exact actual anisotropic spectrum; no eigenvector chart in degenerate minor plane.
    lam = [-9, 1, s.Rational(1, 4), s.Rational(1, 4)]
    coords = s.symbols('h00 h11 h22 h33 h01 h02 h03 h12 h13 h23')
    h = s.Matrix([[coords[0], coords[4], coords[5], coords[6]],
                  [coords[4], coords[1], coords[7], coords[8]],
                  [coords[5], coords[7], coords[2], coords[9]],
                  [coords[6], coords[8], coords[9], coords[3]]])
    dPu = s.zeros(4)
    for i in range(1, 4):
        dPu[0, i] = dPu[i, 0] = h[0, i]/(lam[0]-lam[i])
    Pm = s.diag(0, 0, 1, 1)
    # At a degenerate minor eigenvalue, equal amplitude weights give tr(h_minor^2),
    # including its off-diagonal component; labelled diagonal entries alone are wrong.
    minor = s.trace(Pm*h*Pm*h)
    K = s.trace(dPu*dPu)/4+s.Rational(3, 2)*minor+(h[0, 0]**2+h[1, 1]**2)/2
    split = dict.fromkeys(coords, 0) | {coords[2]: 1, coords[3]: -1}
    rotated = dict.fromkeys(coords, 0) | {coords[9]: 1}
    equal(K.subs(split), K.subs(rotated), 'minor spectral amplitude rotation')
    reject((K-h[2, 3]**2).subs(rotated), K.subs(split), 'omitted minor amplitude cross')
    if mutation == 'kinetic':
        K += h[1, 2]**2+h[1, 3]**2
    G = s.hessian(K, coords)
    equal(G.rank(), 8, 'actual target metric rank')
    equal(G*s.eye(10)[:, 7], s.zeros(10, 1), 'charge-minor null direction')
    # det tangent: sum h_aa/lambda_a=0; eliminate h00.
    tangent = s.Matrix([9*(coords[1]+4*coords[2]+4*coords[3])]+list(coords[1:])).jacobian(coords[1:])
    equal((tangent.T*G*tangent).rank(), 7, 'determinant tangent target rank')
    # Actual K pullback at nonzero 3-shift: 16 coframe + 4 ADM velocities.
    lapse = s.Integer(2)
    shift = s.Matrix([s.Rational(1, 3), s.Rational(1, 2), s.Rational(1, 4)])
    theta = s.eye(4); theta[0, 0] = lapse
    for i in range(3):
        theta[i+1, 0] = shift[i]
    E = s.diag(3, 1, s.Rational(1, 2), s.Rational(1, 2))*theta
    eta = s.diag(-1, 1, 1, 1)
    ginv = theta.inv()*eta*theta.inv().T
    Q = E[:, 0]-E[:, 1:4]*shift
    pairs = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    def vec(matrix):
        return s.Matrix([matrix[i, j] for i, j in pairs])
    columns = []
    for i in range(4):
        for j in range(4):
            dE = s.zeros(4); dE[i, j] = 1
            columns.append(vec(dE*ginv*E.T+E*ginv*dE.T))
    columns.append(vec(2*Q*Q.T/lapse**3))
    columns.extend(vec((E[:, i+1]*Q.T+Q*E[:, i+1].T)/lapse**2) for i in range(3))
    J = s.Matrix.hstack(*columns)
    H = J.T*G*J
    equal(H.rank(), 8, 'actual shifted pullback rank')
    for j in range(4):
        null = s.zeros(20, 1); null[16+j] = 1
        change = Q/lapse if j == 0 else E[:, j]
        for i in range(4):
            null[4*i] = change[i]
        equal(H*null, s.zeros(20, 1), 'actual compensated ADM velocity')
    lapse_null = s.zeros(20, 1); lapse_null[16] = 1
    for i in range(4):
        lapse_null[4*i] = Q[i]/lapse
    wrong = H.copy(); wrong[16, 16] += 1
    reject(wrong*lapse_null, s.zeros(20, 1), 'added independent lapse kinetic term')
    print('kinetic: actual K rank 8; det tangent rank 7; 20-velocity shifted pullback rank 8, four ADM nulls')


def determinant(mutation):
    N = s.symbols('N', positive=True)
    values = [-9/N**2, 1, s.Rational(1, 4), s.Rational(1, 4)]
    curvatures = [s.diff(N*elementary(values, k), N, 2).subs(N, 1) for k in range(1, 5)]
    equal(s.Matrix(curvatures), s.Matrix([-18, -27, -s.Rational(81, 8), -s.Rational(9, 8)]), 'actual vacuum curvature')
    equal(curvatures[1]-3*curvatures[0], 27, 'Minkowski tuning fails at actual vacuum')
    D, L = s.symbols('D L', positive=True)
    x = s.symbols('x1:4', positive=True)
    constraint = -L**2*s.prod(x)/N**2+D
    equal(constraint.subs(L, N*s.sqrt(D/s.prod(x))), 0, 'determinant restriction')
    constrained = [-D/s.prod(x)]+list(x)
    for k in range(5):
        equal(s.diff(N*elementary(constrained, k), N, 2), 0, 'restricted path curvature')
    # Fixed determinant is not a uniform gap bound on its noncompact level set.
    t = s.symbols('t', positive=True)
    spectrum = [-t, t, 1, t**-2]
    equal(s.prod(spectrum), -1, 'fixed determinant gap counterexample')
    if mutation == 'det':
        equal(s.limit(spectrum[1]-spectrum[0], t, 0), 1, 'false uniform gap')
    equal(s.limit(spectrum[1]-spectrum[0], t, 0), 0, 'gap can approach zero')
    print('determinant: vacuum curvatures =', curvatures, '; fixed-det path affine, gap infimum zero')


def shift_and_engineered_metric(mutation):
    N, v = s.symbols('N v', positive=True)
    # E=I, gamma=I, one nonzero shift; two untouched roots contribute 2N.
    compact = s.sqrt(s.sqrt((N**2-1-v**2)**2+4*N**2)+2*N)+2*N
    lorentz = s.sqrt((N+1)**2-v**2)+2*N
    # Substitute BEFORE determinant/simplification to bound symbolic expression growth.
    Hc = s.hessian(compact, (N, v)).subs({N: 1, v: 1}).applyfunc(s.simplify)
    detc = s.simplify(Hc.det())
    if detc == 0:
        raise AssertionError('finite compact shift obstruction disappeared')
    equal(s.det(s.hessian(lorentz, (N, v))), 0, 'eta relative lapse-shift degeneracy')
    n = s.symbols('n', positive=True)
    eta_redefined = (N+1)*s.sqrt(1-n**2)+2*N
    equal(s.diff(eta_redefined, N, 2), 0, 'eta shift redefinition')
    C = (1-N)/(1+N**2)
    curvature = s.diff(compact, v, 2).subs(v, 0)
    # Positive N fixes sqrt((N^2+1)^2)=N^2+1 and sqrt((N+1)^2)=N+1.
    curvature = curvature.subs(s.sqrt(4*N**2+(1-N**2)**2), N**2+1)
    curvature = curvature.subs(s.sqrt(N**2+2*N+1), N+1)
    equal(curvature, C, 'compact shift curvature')
    obstruction = (C*s.diff(C, N, 2)/2-s.diff(C, N)**2).subs(N, 2)
    equal(obstruction, -s.Rational(2, 125), 'small shift determinant coefficient')
    equal(obstruction*C.subs(N, 2)**2, -s.Rational(2, 3125),
          'full four-auxiliary leading coefficient at isotropic point')
    a, b = s.symbols('a b', real=True)
    L, r = s.symbols('L r', positive=True)
    u = L/N
    block = s.Matrix([[-u**2, u*r*v/N], [u*r*v/N, r**2*(1-v**2/N**2)]])
    lam = s.symbols('lam')
    characteristic = (block-lam*s.eye(2)).det()
    dneg = -u**2*r**2/(u**2+r**2)/N**2
    dpos = -r**4/(u**2+r**2)/N**2
    for base, correction in ((-u**2, dneg), (r**2, dpos)):
        equal(s.expand(characteristic.subs(lam, base+correction*v**2)).coeff(v, 2),
              0, 'spectral shift perturbation')
    Bval, Ai, Bi = s.symbols('B A_i B_i')
    Cspectral = 2*N*(-Bval*dneg/(2*u)+(Ai+u*Bi)*dpos/(2*r))
    equal(Cspectral, r**2*(L*(Bval-r*Bi)-N*r*Ai)/(L**2+r**2*N**2),
          'general temporal-affine spectral shift coefficient')
    rational_C = (a*N+b)/(L**2+r**2*N**2)
    equal(rational_C*s.diff(rational_C, N, 2)/2-s.diff(rational_C, N)**2,
          -(a**2*L**2+b**2*r**2)/(L**2+r**2*N**2)**3,
          'general regular compact shift obstruction')
    if mutation == 'shift':
        equal(detc, 0, 'false compact equals eta shift root')
    # Genuine loophole: f*=E.T sign(M) E, NOT C=E.T E; different EH kinetic term.
    E = s.diag(3, 1)
    g = s.Matrix([[-3, 1], [1, 1]])  # N=2, beta=1, gamma=1
    M = E*g.inv()*E.T
    J = (2*M-s.trace(M)*s.eye(2))/s.sqrt(s.trace(M)**2-4*M.det())
    equal(J*J, s.eye(2), 'spectral sign involution')
    fstar = E.T*J*E
    equal(E*(g.inv()*fstar)*E.inv(), M*J, 'engineered absolute-root similarity')
    equal(s.simplify(fstar.det()), -E.det()**2, 'engineered metric Lorentzian determinant')
    # Time/spatial absolute-root collision destroys the inverse map C -> f*.
    boost = s.Matrix([[s.Rational(5, 4), s.Rational(3, 4)],
                      [s.Rational(3, 4), s.Rational(5, 4)]])
    eta = s.diag(-1, 1)
    equal(boost*eta*boost.T, eta, 'collision boost congruence')
    equal(boost.T*eta*boost, eta, 'same engineered metric at collision')
    reject(boost.T*boost, s.eye(2), 'different compact C at collision')
    print('shift: compact reduced Hessian det at N=v=1 =', detc)
    print('shift: small-shift coefficient N=2 =', obstruction, '; eta det = 0; engineered f* identity exact')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mutate', choices=['wedge', 'fp', 'canonical', 'kinetic', 'det', 'shift', 'polynomial-shift'])
    args = parser.parse_args()
    start = perf_counter()
    for check in (diagonal, quadratic, canonical, target_metric, determinant, shift_and_engineered_metric, polynomial_shift):
        check(args.mutate)
    print('PASS: exact scoped audit; Python', platform.python_version(), 'SymPy', s.__version__)
    print('wall_seconds =', round(perf_counter()-start, 3))


def polynomial_shift(mutation):
    """Generic polynomial, all three shifts: independent principal minors and Hessian."""
    N, L, t = s.symbols('N L t', positive=True)
    r = s.symbols('r1:4', positive=True)
    v = s.symbols('v1:4', real=True)
    c = s.symbols('c0:5')
    x = [z**2 for z in r]
    Q = s.Matrix([L]+[-r[i]*v[i] for i in range(3)])
    M = s.diag(0, *x)-Q*Q.T/N**2
    P = s.prod(1+t*z for z in x)
    shift_terms = sum(x[i]*v[i]**2*s.prod(1+t*x[j] for j in range(3) if j != i)
                      for i in range(3))
    lemma = s.expand(P-t*(L**2*P+shift_terms)/N**2)
    # Direct principal minors do not use the rank-one formula being tested.
    direct = []
    for degree in range(5):
        minors = [M.extract(index, index).det(method='domain-ge')
                  for index in combinations(range(4), degree)]
        direct.append(s.factor(sum(minors)))
        equal(direct[-1], lemma.coeff(t, degree), 'rank-one determinant coefficient')
    A = sum(c[n]*elementary(x, n) for n in range(4))
    B = sum(c[n]*elementary(x, n-1) for n in range(1, 5))
    d = [x[i]*sum(c[n]*elementary([x[j] for j in range(3) if j != i], n-1)
                  for n in range(1, 4)) for i in range(3)]
    density = N*A-(L**2*B+sum(d[i]*v[i]**2 for i in range(3)))/N
    if mutation == 'polynomial-shift':
        density += 2*d[0]*v[0]**2/N  # reverse the first shift contribution
    direct_density = N*sum(c[n]*direct[n] for n in range(5))
    equal(direct_density, density, 'polynomial nonzero-shift density')
    reject(direct_density, density+2*d[0]*v[0]**2/N, 'wrong polynomial shift sign')
    # Independent four-variable Hessian with arbitrary coefficients d_i and B.
    b, d1, d2, d3, a = s.symbols('B d1 d2 d3 A')
    auxiliary = N*a-(L**2*b+d1*v[0]**2+d2*v[1]**2+d3*v[2]**2)/N
    H = s.hessian(auxiliary, (N, *v))
    equal(H.det(method='domain-ge'), 16*L**2*b*d1*d2*d3/N**6,
          'full polynomial auxiliary Hessian determinant')
    sample = {N: 2, L: 3, b: 1, d1: 1, d2: 4, d3: 9,
              v[0]: s.Rational(1, 3), v[1]: s.Rational(1, 2), v[2]: s.Rational(1, 4)}
    equal(H.subs(sample).rank(), 4, 'regular polynomial shift rank')
    equal(H.subs({d1: 0, d2: 0, d3: 0}).rank(), 1, 'c4-only singular shift branch')
    R, P1, P2, P3 = s.symbols('R P1 P2 P3')
    full = auxiliary+N*R+sum(P*v_i for P, v_i in zip((P1, P2, P3), v))
    solved = {v_i: N*P/(2*d_i) for v_i, P, d_i in zip(v, (P1, P2, P3), (d1, d2, d3))}
    equal(s.Matrix([s.diff(full, v_i).subs(solved) for v_i in v]), s.zeros(3, 1),
          'affine EH shift equations')
    reduced = full.subs(solved)
    equal(reduced, N*(a+R+P1**2/(4*d1)+P2**2/(4*d2)+P3**2/(4*d3))-L**2*b/N,
          'polynomial shift elimination')
    equal(s.diff(reduced, N, 2), -2*L**2*b/N**3, 'reduced relative lapse curvature')
    print('polynomial shift: all principal minors; full detH = 16 L^2 B d1 d2 d3/N^6; ranks 4/1')


if __name__ == '__main__':
    main()
