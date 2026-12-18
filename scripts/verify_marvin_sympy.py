#!/usr/bin/env python3
"""Bounded symbolic oracles for memory/marvin/proposals, not PDE or spectrum solvers."""

import json
import os
from decimal import Decimal
from itertools import combinations
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"

import sympy as s
from sympy import Rational as R
from sympy.matrices.normalforms import smith_normal_form


def _require(condition, label: str) -> None:
    if not condition:
        raise AssertionError(label)


def _zero(expression, label: str) -> None:
    residual = s.factor(expression)
    if residual != 0:
        raise AssertionError(f"{label}: residual {residual}")


def _reported(value, decimal: str) -> None:
    """Compare to a published rounded value, not a physical error budget."""
    unit = s.Integer(10) ** Decimal(decimal).as_tuple().exponent
    error = abs(s.N(value - R(decimal), 40))
    _require(error <= unit / 2, f"{s.N(value, 20)} does not round to {decimal}")


def _binary_tree(depth: int):
    # Breadth-first order. Retain every sibling, including the outer boundary.
    size = 2 ** (depth + 1) - 1
    incidence, shift = s.zeros(size - 1, size), s.zeros(size)
    for child in range(1, size):
        parent = (child - 1) // 2
        incidence[child - 1, child] = 1
        incidence[child - 1, parent] = -1
        shift[child, parent] = 1 / s.sqrt(2)
    return incidence, shift


def check_p255() -> None:
    """Turn P255's analytic exposing variations into explicit checks."""
    k, y, z, decay = s.symbols("k y z decay", positive=True)
    m = s.Symbol("m", real=True)
    profile = s.exp(-m * y)  # y>0; the other half is its reflection
    _zero(profile.diff(y) + m * profile, "odd-mass zero equation")
    density = s.exp(k * y) * profile**2
    norm = 2 * s.integrate(density.subs(m, (k + decay) / 2), (y, 0, s.oo))
    _zero(norm * decay / 2 - 1, "kinetic norm, decay=2m-k")
    for mass in (0, k / 2, -k):
        _require(s.integrate(density.subs(m, mass), (y, 0, s.oo)) == s.oo, "untrapped chirality")
    _zero(2 * s.integrate(density.subs(m, k), (y, 0, s.oo)) - 2 / k, "joined m=k witness")

    warp = 1 / (1 + k * z)
    mode = s.sqrt(k) * warp ** R(3, 2)
    connection = -R(3, 2) * s.diff(s.log(warp), z)
    _zero(mode.diff(z) + connection * mode, "tensor Q zero mode")
    _zero(connection**2 - connection.diff(z) - 15 * k**2 * warp**2 / 4, "tensor bulk potential")
    _zero((2 * mode.diff(z) + 3 * k * mode).subs(z, 0), "delta jump")
    _zero(2 * s.integrate(mode**2, (z, 0, s.oo)) - 1, "tensor kinetic norm")
    X, Y = s.symbols("X Y")
    bare = X - Y / 3
    restored = (-2 * bare + 2 * Y / 6) / -2
    _zero(restored - (X - Y / 2), "bending constraint")
    _require((restored / bare).subs({X: 1, Y: 1}) == R(3, 4), "no-bending Newton calibration")

    _, shift = _binary_tree(3)
    size = shift.rows
    root, sibling = s.eye(size)[:, 0], s.zeros(size, 1)
    sibling[1], sibling[2] = 1 / s.sqrt(2), -1 / s.sqrt(2)
    r = R(1, 2)
    defect = shift.T - r * s.eye(size)
    for seed in (root, sibling):
        _require(shift.T * seed == s.zeros(size, 1) and seed.dot(seed) == 1, "wandering vector")
        tower = seed.row_join(shift * seed).row_join(shift**2 * seed)
        _require(tower.T * tower == s.eye(3), "full counting norm")
        truncated = tower * s.Matrix([1, r, r**2])
        _require(defect * truncated == -r**3 * tower[:, 2], "finite boundary residual")
    _require(defect.det() == (-r) ** size != 0, "finite regulator is not an unpaired mode")
    n = s.Symbol("n", integer=True, nonnegative=True)
    _require((1 - r**2) * s.summation(r ** (2 * n), (n, 0, s.oo)) == 1, "tower norm")
    _require(s.limit(1 / (2 ** (n + 1) - 1), n, s.oo) == 0, "constant root pole vanishes")
    q = s.Symbol("q", positive=True)
    alpha = 1 / s.sqrt(q)
    a, b = s.symbols("a b", real=True)
    lower = (1 - alpha) * a**2 + (1 - 1 / alpha) * b**2
    _zero((b - a)**2 - lower - (alpha * a - b)**2 / alpha, "edge square per real component")
    gap = (s.sqrt(q) - 1)**2
    _zero(q * (1 - alpha) + 1 - 1 / alpha - gap, "branching interior bound")
    _zero(q * (1 - alpha) - gap - (s.sqrt(q) - 1), "root correction")
    _require(gap.subs(q, 2) > 0 and gap.subs(q, 1) == 0, "branch deletion")


def check_p256() -> None:
    x, y, z = s.symbols("x y z", real=True)
    radius, lam, mu, u, scale = s.symbols("R lambda mu u scale", positive=True)
    r2 = x*x + y*y + z*z
    den = r2 + radius**2
    field = s.Matrix([2*radius*x, 2*radius*y, 2*radius*z, r2 - radius**2]) / den
    _zero(field.dot(field) - 1, "unit stereographic map")
    grad = field.jacobian([x, y, z]).T
    gram = grad * grad.T - 4 * radius**2 / den**2 * s.eye(3)
    _require(gram.applyfunc(s.factor) == s.zeros(3), "conformal derivative Gram")
    jac = s.factor(s.Matrix.vstack(field.T, grad).det(method="domain-ge"))
    _zero(jac - 8 * radius**3 / den**3, "positive orientation")
    density = jac / (2 * s.pi**2)
    root_v = s.factor((1 - field[3])**3)
    sextic, potential = lam * s.pi**2 * density, mu * root_v
    _zero(sextic**2 + potential**2 - (sextic - potential)**2 - 2*sextic*potential, "BPS square")
    _zero((sextic - potential).subs(lam, 2*mu*radius**3), "pointwise saturation")

    # Integrate the actual radial densities with r=R*u on R^3.
    def radial(expr):
        integrand = s.factor(expr.subs({x: radius*u, y: 0, z: 0}) * 4*s.pi*radius**3*u**2)
        return s.integrate(integrand, (u, 0, s.oo))

    _zero(radial(density) - 1, "degree")
    chi = s.Symbol("chi", real=True)
    W = 2 / s.pi * s.integrate(s.sin(chi)**2 * (1 - s.cos(chi))**3, (chi, 0, s.pi))
    _zero(W - R(7, 4), "target average")
    bound = 2 * lam * mu * s.pi**2 * W
    E6, E0 = radial(sextic**2), radial(potential**2)
    _zero(E6 - 7*s.pi**2*lam**2/(8*radius**3), "sextic energy")
    _zero(E0 - 7*s.pi**2*mu**2*radius**3/2, "potential energy")
    _zero((E6 + E0 - bound).subs(lam, 2*mu*radius**3), "integrated saturation")
    energy = E6/scale**3 + E0*scale**3
    _zero(energy.diff(scale).subs({scale: 1, lam: 2*mu*radius**3}), "scale stationarity")
    _require(s.limit(E0*scale**3, scale, 0, dir="+") == 0, "collapse without sextic")
    _require(s.limit(E6/scale**3, scale, s.oo) == 0, "dispersion without potential")
    m1, m2, m3 = s.symbols("m1 m2 m3", positive=True)
    shear = s.diag(scale, 1/scale, 1)
    cov = shear.inv() * s.diag(m1, m2, m3) * shear.inv().T
    _require(shear.det() == 1 and cov == s.diag(m1/scale**2, m2*scale**2, m3), "sheared moment")
    _require(s.limit(s.trace(cov), scale, s.oo) == s.oo, "unbounded fixed-energy shape")

    def delta3(b):
        quotient, remainder = divmod(b - b**3, 3)
        _require(remainder == 0, "nonintegral jet")
        return quotient

    b, k = s.symbols("b k", integer=True)
    period = s.Poly(((b+9*k) - (b+9*k)**3 - b + b**3)/3, b, k)
    _require(all(c % 3 == 0 for c in period.coeffs()), "jet period modulo nine")
    for a in range(-90, 91):
        _require((a % 3 == 1 and delta3(a) % 3 == 1) == (a % 9 == 4), "signed sector")
    coarse = [a for a in range(9) if a % 3 == 1]
    _require([a for a in coarse if delta3(a) % 3 == 0] == [1], "changed jet target")
    _require(1 in coarse and delta3(2) != 2*delta3(1), "jet deletion and nonadditivity")
    _require((1, 1) not in {(a % 3, 0) for a in range(9)}, "zeroed jet gives empty sector")
    minimum = min(abs(a) for a in range(-9, 10) if a % 3 == 1 and delta3(a) % 3 == 1)
    _require(minimum == 4 and minimum * bound > bound, "sector cost vs degree-one saturator")
    for limit in (0, 3, 4, 5, 13, 100):
        count = max(0, (limit-4)//9 - ((-limit-4+8)//9) + 1)
        _require(count == sum(a % 9 == 4 for a in range(-limit, limit+1)), "sector population")

    for charge, expected in [(1, {}), (4, {2: 2}), (-5, {5: 1}), (13, {13: 1}), (R(4, 9), {2: 2, 3: -2})]:
        num, den = abs(R(charge)).as_numer_denom()
        profile = {**s.factorint(num), **{p: -v for p, v in s.factorint(den).items()}}
        _require(profile == expected, "signed prime valuations")
        product = abs(charge) * s.prod(s.Integer(p)**(-v) for p, v in profile.items())
        _require(product == 1, "adelic product")
        if charge == 4:
            _require(product * 2**profile[2] == 4, "missing 2-adic factor")


def _source_residues(*, raised: bool) -> None:
    # P257 uses covariant sources; P262 raises both indices.
    eta = s.diag(-1, 1, 1, 1)
    a, b, c, d, e, f = s.symbols("a b c d e f", real=True)
    T = s.Matrix([[a,b,c,-a], [b,d,f,-b], [c,f,e,-c], [-a,-b,-c,a]])
    q = s.Matrix([1, 0, 0, 1])
    if raised:
        T, q = eta*T*eta, eta*q
    _require(q.T*T == s.zeros(1, 4), "null Ward identity")
    X, Y = s.trace(eta*T*eta*T), s.trace(eta*T)**2
    _zero(X - Y/2 - ((d-e)**2/2 + 2*f**2), "two physical null helicities")
    T = s.diag(0, 1, 1, 1)
    _require(s.Matrix([[1, 0, 0, 0]]) * T == s.zeros(1, 4), "timelike Ward identity")
    X, Y = s.trace(eta*T*eta*T), s.trace(eta*T)**2
    _require(X - Y/3 == 0 and X - Y/2 == -R(3, 2), "massive Einstein mimic")


def check_p257() -> None:
    _source_residues(raised=False)
    eps = s.Symbol("eps")
    v = s.Matrix(s.symbols("v0:4"))
    _require((eps**2*v*v.T).diff(eps).subs(eps, 0) == s.zeros(4), "planar linear vertex")
    q, eta = s.Matrix(s.symbols("q0:4")), s.diag(-1, 1, 1, 1)
    H = q*q.T
    _zero((q.T*eta*q)[0]**2 - s.trace(eta*H*eta*H), "quadratic EH boundary identity")


def check_p260() -> None:
    D, V = _binary_tree(4)
    a = R(1, 8)
    weights = [a**(i.bit_length()-1) for i in range(1, V.rows+1)]
    U = s.diag(*(s.sqrt(w) for w in weights))
    r = s.sqrt(2*a)
    B = U[1:, 1:] * D * U.inv()
    _require(B == (s.eye(31) - r*V)[1:, :], "full weighted incidence conjugation")
    _require(D.rank() == 30 and D*s.ones(31, 1) == s.zeros(30, 1), "sole constant kernel; onto")
    _require(1/sum(weights) == R(256, 341), "finite root weight")
    n = s.Symbol("n", positive=True, integer=True)
    _require(1/s.summation((2*a)**n, (n, 0, s.oo)) == R(3, 4), "infinite root weight")
    bn, following = 1/(n+1), 1/(n+2)
    rayleigh = s.factor(bn**2 + r**2*following**2)
    residual = s.factor(rayleigh**2 + r**2*following**4)
    _zero(4*(n+1)**2*(n+2)**2*rayleigh - (5*n**2+18*n+17), "sibling Rayleigh quotient")
    _zero(16*(n+1)**4*(n+2)**4*residual - (29*n**4+196*n**3+518*n**2+628*n+293), "Weyl norm")
    _require(s.limit(rayleigh, n, s.oo) == s.limit(residual, n, s.oo) == 0, "gap closure")
    for depth in (4, 16, 64):
        _require(residual.subs(n, depth) <= ((1+r)/(depth+1))**4, "Weyl bound")

    for matrix, divisors, height, norm2 in [
        (s.Matrix([[2]]), [2], 2, 4), (s.Matrix([[2, 2]]), [2], 2, 8),
        (2*s.eye(2), [2, 2], 2, 8), (s.diag(1, 2), [1, 2], R(4, 3), 5),
    ]:
        smith = smith_normal_form(matrix, domain=s.ZZ)
        ds = [abs(v) for v in smith.diagonal() if v != 0]
        valuations = [s.factorint(v) for v in ds]
        primes = set().union(*valuations)
        product = s.prod(len(ds)/sum(s.Integer(p)**(-v.get(p, 0)) for v in valuations) for p in primes)
        frobenius = sum(x**2 for x in matrix)
        _require((ds, product, frobenius) == (divisors, height, norm2), "Smith and Frobenius data")
        _require(product**2*len(ds) <= frobenius, "arithmetic bound")
    # <nx^2>=1/3, <nx^4>=1/5, <nx^2 ny^2>=1/15 on the unit sphere.
    curvature = 4*s.pi*(2*R(2, 3) - (2*R(1, 5) - 2*R(1, 15)))
    _zero(curvature - 64*s.pi/15, "surface shear")
    direct, split = abs(2-0), (abs(2-1), abs(1-0))
    _require(sum(split) == direct and sum(map(s.log, split)) == 0 < s.log(direct), "log jump relaxation")


def check_p262() -> None:
    p, x = s.symbols("s x", positive=True)
    Z, mass = s.Matrix([[2, 1], [1, 3]]), s.Matrix([[3, -1], [-1, 3]])
    _require(Z*mass != mass*Z and Z.is_positive_definite and mass.is_positive_definite, "Schur pencil")
    K, J = p*Z + mass, s.Matrix([1, 2])
    _zero(K.det() - (5*p**2 + 17*p + 8), "pencil determinant")
    A, B, D = K[0, 0], K[0, 1], K[1, 1]
    complement = A - B**2/D
    reduced = (J[0] - B*J[1]/D)**2 / complement
    full = (J.T*K.inv()*J)[0]
    _zero(full - reduced - J[1]**2/D, "Schur source contraction")
    _require(full.subs(p, 2) == R(33, 62) and (full-reduced).subs(p, 2) == R(4, 9), "direct term")
    _require((full - J[0]**2/complement - J[1]**2/D).subs(p, 2) != 0, "unshifted source")
    _source_residues(raised=True)

    common = s.sqrt(1+p) - 1 + s.sqrt(p)/4*s.tanh(2*s.sqrt(p))
    relative = s.sqrt(1+p) - 1 + s.sqrt(p)/4*s.coth(2*s.sqrt(p))
    for sign, channel in [(-1, s.tanh), (1, s.coth)]:
        identity = s.coth(4*x) + sign*s.csch(4*x) - channel(2*x)
        _zero(identity.rewrite(s.exp), "two-face eigenvalue")
    _zero(s.series(common, p, 0, 3).removeO() - p + 19*p**2/24, "common film expansion")
    _zero(s.series(relative, p, 0, 3).removeO() - R(1, 8) - 2*p/3 + 61*p**2/360, "odd film expansion")
    _require(s.limit(p/common, p, 0) == 1 and s.limit(p/relative, p, 0) == 0, "isolated common atom")
    _require(s.limit(1/relative, p, 0) == 8, "independent relative response")
    gapless = s.sqrt(p) + s.sqrt(p)/4*s.tanh(2*s.sqrt(p))
    _require(s.limit(p/gapless, p, 0) == 0 and s.limit(s.sqrt(p)/gapless, p, 0) == 1, "branch, not pole")
    # pi/4 < 1 < pi/2 gives cot(1)<1 at the other end of the odd-state bracket.
    _require(s.pi/4 < 1 < s.pi/2 and s.sqrt(3)/2 - 1 + R(1, 8) < 0, "odd subthreshold bracket")
    masses = list(map(s.Integer, [4, 9, 16]))
    weights = [-s.prod((u-1)/(v-u) for u in masses if u != v) for v in masses]
    _require(weights == [-2, R(9, 7), -R(2, 7)], "signed PV weights")
    for n in range(3):
        _zero(1 + sum(w*v**n for w, v in zip(weights, masses)), "PV moment")
    F3 = x**2 - 4*x + 2*s.log(x) + 3
    F4 = x**2 - 6*x + 6*s.log(x) + 3 + 2/x
    _zero(F3.diff(x) - 2*(x-1)**2/x, "three-mass derivative")
    _zero(F4.diff(x) - 2*(x-1)**3/x**2, "four-mass derivative")


def _single_metric_exchange() -> None:
    """P265: solve the contributor's 20-component exchange witness over ℚ.

    At k along z, the four common variations h_{μz} = l_{μz} are gauge.
    Fix h_{μz} = 0 in the solve, then check *all* original field equations.
    """
    eta = s.diag(-1, 1, 1, 1)
    k = s.Matrix([0, 0, 0, R(7, 10)])
    k2 = k.dot(eta*k)
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    fields = s.symbols("h0:10")
    h = s.zeros(4)
    for (i, j), component in zip(pairs, fields, strict=True):
        h[i, j] = h[j, i] = component
    trace = s.trace(eta*h)
    fp = s.trace(eta*h*eta*h) - trace**2
    kh = h*eta*k
    eh = k2*fp - 2*kh.dot(eta*kh) + 2*trace*k.dot(eta*kh)
    kinetic, mass = s.hessian(eh, fields)/4, s.hessian(fp, fields)/4
    a, b, coupling = 1, R(3, 2), R(39, 125)
    kernel = s.diag(a*kinetic, b*kinetic) + coupling*s.kronecker_product(
        s.Matrix([[1, -1], [-1, 1]]), mass)
    gauge = [i for i, (_, j) in enumerate(pairs) if j == 3]
    for i in gauge:
        _require(kernel[:, i] + kernel[:, i+10] == s.zeros(20, 1), "diagonal gauge mode")

    # A nonsingular reduced system proves there are no further null modes.
    # Couple to the g frame only, probing every conserved symmetric component.
    transverse = [i for i in range(10) if i not in gauge]
    keep = transverse + list(range(10, 20))
    sources = s.eye(20).extract(range(20), transverse)
    rhs = sources.extract(keep, range(len(transverse)))
    solution = kernel.extract(keep, keep).LUsolve(rhs)
    _require(kernel.extract(range(20), keep) * solution == sources, "20D quotient field equations")
    # The probes T00 and T11 distinguish the two trace residues.
    tt, xx = transverse.index(pairs.index((0, 0))), transverse.index(pairs.index((1, 1)))
    m2 = coupling*(a+b)/(a*b)
    for i, numerator in [(tt, R(2, 3)), (xx, R(1, 3))]:
        expected = 2*(R(1, 2)/((a+b)*k2) + b*numerator/(a*(a+b)*(k2+m2)))
        _zero(solution[tt, i] - expected, "single-metric exchange normalization")


def check_p265() -> None:
    eta, eye = s.diag(-1, 1, 1, 1), s.eye(4)
    axes = [eye[:, i] for i in range(4)]
    pairs = list(combinations(range(4), 2))
    vectors = axes + [axes[i] + axes[j] for i, j in pairs]
    rows = [(i, i) for i in range(4)] + pairs
    shape = s.Matrix([[v[i]*v[j] for v in vectors] for i, j in rows])
    _require(shape.det() == 1 and shape.rank() == 10, "ten independent forms")
    C = sum((v*v.T for v in vectors), s.zeros(4))
    _require(C == 3*eye + s.ones(4), "embedding Gram")
    base = eta - C/100
    spatial = base[1:, 1:]
    _require(spatial.eigenvals() == {R(97, 100): 2, R(47, 50): 1}, "spatial signature")
    _zero(base[0, 0] - (base[0, 1:]*spatial.inv()*base[1:, 0])[0] + R(9779, 9400), "one time")
    k = s.Matrix([1, 1, 0, 0])
    _require(sum(v.dot(k)**4 for v in vectors) == 22, "null extrinsic moment")
    _require(sum((v.T*eta*v)[0]**2 for v in vectors) == 16, "mean curvature")
    tx, ty = s.diag(0, 1, -1, 0), s.zeros(4)
    ty[1, 2] = ty[2, 1] = 1
    sources = [tx, ty]
    gram = s.Matrix([[s.trace(A*eta*B*eta) - s.trace(eta*A)*s.trace(eta*B)/2
                      for B in sources] for A in sources])
    v = s.Matrix(s.symbols("vx vy"))
    _require(gram == 2*s.eye(2) and (v*v.T).det() == 0, "Einstein vs one shape source")
    a, b = s.symbols("a b", positive=True)
    total, w = a+b, a*b/(a+b)
    transform = s.Matrix([[1, b/total], [1, -a/total]])
    kinetic = transform.T*s.diag(a, b)*transform
    _require((kinetic - s.diag(total, w)).applyfunc(s.factor) == s.zeros(2), "kinetic weights")
    common, relative = transform.T * s.Matrix([1, 0])
    _zero(relative**2/w - b/(a*total), "single-g exchange")
    _zero((R(2, 3)*relative**2/w)/(common**2/(2*total)) - 4*b/(3*a), "Yukawa ratio")
    _single_metric_exchange()

    H = eta*s.Matrix([[1,1,0,0], [1,2,1,0], [0,1,-1,1], [0,0,1,0]])
    L = eta*s.Matrix([[0,0,1,0], [0,-1,0,1], [1,0,2,0], [0,1,0,1]])
    _require(H*L != L*H, "noncommuting perturbations")
    c, z = s.Integer(2), s.Symbol("z")
    beta = [-54, 1, 2, 3, -R(49, 8)]
    b0, b1, b2, b3, b4 = beta
    _zero(b0 + 3*c*b1 + 3*c**2*b2 + c**3*b3, "flat g tadpole")
    _zero(c**2*b4 + 3*c*b3 + 3*b2 + b1/c, "flat f tadpole")
    B = c*b1 + 2*c**2*b2 + c**3*b3
    A, Q = L - H, H*H - H*L
    S1, S2 = c*A/2, c*(Q/2 - A*A/8)
    _require(2*c*S2 + S1*S1 == c**2*Q, "ordered square root")
    # Coefficients of det(tI-S) are (-1)^n e_n(S); keep trace and off-diagonal terms.
    coeffs = (c*eye + z*S1 + z**2*S2).charpoly().all_coeffs()
    volume = 1 + z*s.trace(H)/2 + z**2*(s.trace(H)**2 - 2*s.trace(H*H))/8
    potential = s.expand(volume * sum((-1)**n*beta[n]*coeffs[n] for n in range(5)))
    quadratic = B*(s.trace(A*A) - s.trace(A)**2)/8
    _require(potential.coeff(z, 0) == potential.coeff(z, 1) == 0, "flat action and variation")
    _require(B == 42 and potential.coeff(z, 2) == quadratic == R(189, 2), "FP combination")

    u, M2, g, f, t = s.symbols("u M2 rho_g rho_f c2")
    left, right = (g + 3*u*(t-1))/M2, (f*t + 3*u*(1-t))/M2
    c2, = s.solve(left - right, t)
    _zero(c2 - (6*u-g)/(6*u-f), "proportional root off rho_f=6u")
    curvature = left.subs(t, c2)
    _zero(curvature - right.subs(t, c2), "second curved tadpole")
    mass = 2*u*(1+c2)/M2
    gap = mass - 2*curvature/3
    _zero(gap - 2*(6*u-g)/(3*M2), "Higuchi gap")
    for rg, rf, expected in [(0, 0, (1, 0, 4, 4)), (4, 4, (1, 4, 4, R(4, 3))),
                             (7, 7, (1, 7, 4, -R(2, 3))), (1, 2, (R(5, 4), R(7, 4), R(9, 2), R(10, 3)))]:
        row = tuple(x.subs({u: 1, M2: 1, g: rg, f: rf}) for x in (c2, curvature, mass, gap))
        _require(row == expected, f"vacuum ({rg}, {rf})")
    _zero((left - right).subs({g: 6*u, f: 6*u}), "degenerate branch leaves c free")
    N, F, momentum, c0 = s.symbols("N F pi c0", positive=True)
    double = N*F*momentum**2/(2*(N+F))
    cubic = N*(F/N - c0)**3
    _zero(double.diff(F, 2) + N**2*momentum**2/(N+F)**3, "double matter lapse curvature")
    _zero(cubic.diff(F, 2) - 6*(F - c0*N)/N**2, "cubic locking off saddle")


def check_p267() -> None:
    charges = (1, 5, -7, -8, 9)
    q2 = sum(q*q for q in charges)
    _require((sum(charges), sum(q**3 for q in charges), q2) == (0, 0, 220), "anomaly sums")
    _require(all(a+b != 0 for a, b in combinations(charges, 2)), "no mass pairs")
    mutant = charges[:-1] + (10,)
    _require((sum(mutant), sum(q**3 for q in mutant)) == (1, 271), "charge mutation")
    _require(any(a+b == 1 for a, b in combinations(charges, 2)), "charged scalar discharge")
    y, perturb = s.symbols("y epsilon_a", real=True)
    profile = 3*(1-y**2)/4
    displaced = profile + perturb*y*(1-y**2)
    for density in (profile, displaced):
        _zero(s.integrate(density, (y, -1, 1)) - 1, "normalized wall profile")
    for power in (1, 3):
        anomaly = sum(q**power*(displaced if q == 9 else profile) for q in charges)
        inflow = -9**power*perturb*(1-y**2)**2/4
        _zero(anomaly - inflow.diff(y), "local consistent inflow")
        _require(inflow.subs(y, -1) == inflow.subs(y, 1) == 0, "no endpoint remainder")
    for extra, expected in [(0, (1, -2)), (2, (3, 0))]:
        ricci = 3 + 1 + extra + len(charges) - 4*2
        vacuum = 3 + 3 + 2 + extra - 2*len(charges)
        _require((ricci, vacuum) == expected, "rematched heat kernel and supertrace")

    # P266 revision 2: k along the third spatial axis. Use the tensor, not p*I.
    rho, pressure = s.symbols("rho p")
    T = s.diag(rho, 3*pressure/2, 3*pressure/2, 0)
    trace = s.trace(s.diag(-1, 1, 1, 1)*T)
    phi, psi = 2*(T[0, 0] + trace/3), 2*(T[1, 1] - trace/3)
    _zero(2*(T[0, 0] + trace/2) - rho - 3*pressure, "Einstein Phi")
    _zero(2*(T[1, 1] - trace/2) - rho, "Einstein Psi pressure cancellation")
    _zero(phi - 4*rho/3 - 2*pressure, "FP Phi")
    _zero(psi - 2*rho/3 - pressure, "FP Psi")
    _zero(psi - phi/2, "common normalized source")
    _zero(2*(pressure - trace/2) - rho + pressure, "isotropic mutant leaves pressure")

    results = (Path(__file__).resolve().parents[1] / "proposals" / "P266-stage4-compact-emitters-clocks"
               / "attempts" / "0002" / "results.json")
    data = json.loads(results.read_text(encoding="utf-8"), parse_float=R)
    source = data["part2_2_bimetric_potentials"]["extended_mFP_15"]
    common = source["form_factor_common_Phi"]
    _require(common == source["form_factor_common_Psi"] == R("1.166838906483189"), "common form factor")
    shift = common - source["form_factor_rho_only"]
    _require(shift > 0 and abs(shift - source["common_pressure_D_term_shift"]) < R("1e-15"), "pressure shift")
    _reported(source["von_laue_rel"], "2.1366e-10")
    clock = data["part2_1_fixed_J_clock"]
    family = {row["Omega"]: row for row in clock["family"]}
    _reported(max(row["B_err"] for row in family.values()), "1.19e-8")
    _reported(max(row["virial_rel"] for row in family.values()), "1.32e-9")
    core = R(2, 5)
    rotor = family[core]
    _reported(rotor["J"]**2/(2*rotor["Lambda_I"]), "0.0759798227")
    _reported(abs(clock["legendre_dE_dJ_at_040"]/core - 1), "4.27e-5")
    dipole = data["part2_3_tolerance_budget"]["visible_em_dipole_witness"]
    e, amplitude, benchmark = dipole["e4"], dipole["d0"], dipole["omega"]
    _require((e, amplitude, benchmark) == (R(1, 10), R(1, 2), R(3, 20)), "prescribed dipole units")

    # All dimensional quantities below use f=1; Delta=epsilon^-2.
    eps, infrared, mass = R(1, 1000), R(1, 2), source["mFP"]
    Mrel, slow = eps**-3, eps*infrared
    strong = (mass**2*Mrel)**R(1, 3)
    _require(slow < benchmark < core < infrared < 1 < mass < s.sqrt(3) < strong < eps**-2, "window")
    _require(core/infrared == R(4, 5) and 2*core > infrared, "internal frequency trap")
    _reported(strong * eps**2, "0.00131037")
    G = 1/(8*s.pi*4*Mrel**2)
    body, radius = family[0]["E_tot"], family[0]["r_rms"]
    _reported(G*body/radius, "6.5572e-19")
    _reported((G*body/mass**2)**R(1, 3)/radius, "1.20955e-6")
    _reported(slow*radius/eps, "0.20291")
    ratio = (infrared/mass)**2
    _require(ratio == R(1, 9) and ratio**3/(1-ratio) == R(1, 648), "massive-kernel remainder")
    beta = 2*s.Integer(q2)/3
    running = beta*e**2*s.log(infrared/benchmark)/(8*s.pi**2)
    _reported(running, "0.02236446")
    _reported(e/s.sqrt(1-running), "0.10113734")

    ZA, ZF, ca2, vf2 = s.symbols("ZA ZF ca2 vf2", positive=True)
    mismatch = (ZA*ca2 + ZF*vf2)/(ZA+ZF) - vf2
    _zero(mismatch - ZA*(ca2-vf2)/(ZA+ZF), "two photon mechanisms")
    adverse = mismatch.subs({ZA: 1, ZF: 1, vf2: 1, ca2: 1+R("2e-4")})
    _reported(adverse/(1+s.sqrt(1+adverse)), "4.999875e-5")
    n, d, dn, dd = s.symbols("n d dn dd")
    _zero((n+dn)/(d+dd) - n/d - (dn - n/d*dd)/(d+dd), "joint ratio error")
    eta = R("1e-21")/(1-R("1e-6"))
    target = R("1e-20")
    _require(eta < R("1.000002e-21") < 2*target-target**2, "squared-speed budget")
    _require(eta/(1+s.sqrt(1-eta)) < R("5.000011e-22"), "rationalized speed bound")
    x = s.Symbol("x", positive=True)
    integral = s.integrate(x*s.exp(-x**2).diff(x)**2, (x, 0, s.oo))
    _require(integral == R(1, 2), "Gaussian Collins integral")
    xi = R("0.01")**2*(1 + 2*integral)/(6*s.pi**2)
    _reported(xi/4, "8.44343e-7")
    _reported(eps**2/(1+s.sqrt(1-eps**2)), "5.00000125e-7")

    # One component of the polarization Legendre transform; sum over components.
    E, B, P, X, velocity, mu_b, spring = s.symbols("E B P X velocity mu_b kappa_b")
    lagrangian = (E**2 - B**2 + mu_b*velocity**2 - spring*X**2)/2 + P*E
    D, momentum = s.symbols("D Pi")
    conjugates = s.solve([lagrangian.diff(E)-D, lagrangian.diff(velocity)-momentum], [E, velocity])
    H = (D*E + momentum*velocity - lagrangian).subs(conjugates)
    _zero(H - ((D-P)**2 + B**2 + momentum**2/mu_b + spring*X**2)/2, "polarization Hamiltonian")
    Rosc, mu = s.Integer(10), R(160, 9)
    gaussian = s.exp(-(Rosc*x)**2)/(2*s.pi**2)
    coulomb = e**2/3*s.integrate(x**2*gaussian, (x, 0, s.oo))
    inertia = 2*e**2/3*s.integrate(gaussian, (x, 0, s.oo))
    _zero(coulomb - e**2/(24*s.pi**R(3, 2)*Rosc**3), "longitudinal spring")
    _zero(inertia - e**2/(6*s.pi**R(3, 2)*Rosc), "transverse inertia")
    _require(mu > inertia and mu*slow**2 > coulomb > mu*(slow/10)**2, "finite positive matching only")
    _reported(mu - inertia, "17.77774785")
    _reported(mu*slow**2 - coulomb, "4.36961648e-6")
    _reported(1-s.exp(-(slow*Rosc)**2), "2.49996875e-5")
    _reported(e**2*Rosc*slow**2/(3*s.pi**R(3, 2)*mu), "8.41815e-11")

    theta, omega = s.symbols("theta omega", positive=True)
    position = s.Matrix([amplitude*s.cos(theta), 0, 0])
    quadrupole = mu*(position*position.T - position.dot(position)*s.eye(3)/3)
    third = omega**3*quadrupole.diff(theta, 3)
    gw = G/5*s.integrate(sum(v**2 for v in third), (theta, 0, 2*s.pi))/(2*s.pi)
    _zero(gw - R(16, 15)*G*mu**2*amplitude**4*omega**6, "cycle-averaged quadrupole")
    power = (e*amplitude)**2*omega**4/(12*s.pi)
    energy = mu*omega**2*amplitude**2/2
    lifetime, quality = energy/power, omega*energy/power
    _zero(energy - 20*omega**2/9, "oscillator energy, not rest mass")
    _zero(power - omega**4/(4800*s.pi), "dipole power")
    _zero(gw/power - R(256000, 81)*eps**6*omega**2, "normalized gravity leakage")
    for key, prediction in [("P_larmor", power), ("tau_rad", lifetime), ("Q_factor", quality)]:
        _require(abs(s.N(prediction.subs(omega, benchmark)/dipole[key] - 1, 40)) < R("1e-14"), key)
    _require(energy.subs(omega, benchmark) == R(1, 20), "available energy")
    _reported(quality.subs(omega, benchmark), "223402.14")
    _reported(energy.subs(omega, slow), "5.55556e-7")
    _reported(quality.subs(omega, slow), "6.70206e7")
    _reported((gw/power).subs(omega, benchmark), "7.11111e-17")
    _reported((gw/power).subs(omega, slow), "7.90123e-22")
    gamma, extra = s.symbols("eta_gamma eta_extra", nonnegative=True)
    total_q = omega*energy/(power*(1+gamma) + power*extra)
    _zero(total_q - quality/(1+gamma+extra), "lower Q endpoint")
    _zero(total_q.subs({gamma: -gamma, extra: 0}) - quality/(1-gamma), "upper Q endpoint, gamma<1")
    _reported(total_q.subs({omega: benchmark, gamma: 0, extra: 1}), "111701.07")


CHECKS = {
    "P255": check_p255,
    "P256": check_p256,
    "P257": check_p257,
    "P260": check_p260,
    "P262": check_p262,
    "P265": check_p265,
    "P267": check_p267,
}


def main() -> None:
    for proposal, check in CHECKS.items():
        check()
        print(f"[PASS] {proposal} symbolic replay", flush=True)


if __name__ == "__main__":
    main()
