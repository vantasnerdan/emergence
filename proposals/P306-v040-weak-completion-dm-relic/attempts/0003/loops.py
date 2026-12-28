"""Strict one-loop MSbar comparator for the W3 tree currents.

Degrassi, Gambino and Giardino, arXiv:1411.7040, Eqs. (25), (33), (35) and
the appendix. The standard model loops multiply the W3 tree amplitude. The
heavy strip levels are absent from the loops.
"""
from math import fsum, log, pi, sqrt

from scipy.integrate import quad

NC = 3


def b0(s, x, y, mu2):
    """Real finite part of the scalar two-point function."""
    a, b = s, x-y-s
    disc = b*b-4*a*y
    roots = [(-b+sign*sqrt(disc))/(2*a) for sign in (-1, 1)] if disc > 0 else []
    ends = [0., *(t for t in roots if 0 < t < 1), 1.]
    # Integrable logarithms sit only at the interval ends.
    return -fsum(quad(lambda t: log(abs(t*x+(1-t)*y-t*(1-t)*s)/mu2), lo, hi,
                      epsabs=1e-12, limit=200)[0] for lo, hi in zip(ends, ends[1:]))


def coefficients(ch, mz, mt, mb, mh, *, c2=None, mu=None):
    """Return r and Y divided by alpha/(4 pi s_hat^2). ch is c_hat^2."""
    c2 = ch if c2 is None else c2
    mu2 = (mz if mu is None else mu)**2
    s2, z = 1-c2, mz**2
    w, t, b, h = c2*z, mt**2, mb**2, mh**2
    hw, tw, bw = h/w, t/w, b/w
    hz, tz, bz = h/z, t/z, b/z
    lw, lz, lt, lb, lh = [log(m/mu2) for m in (w, z, t, b, h)]
    wz, wh, wtb = b0(w, z, w, mu2), b0(w, h, w, mu2), b0(w, t, b, mu2)
    boson = (11*ch+1)/(3*c2)+4*ch-(8*ch+1)/(12*c2**2)-1/ch+2
    d2 = (tw-bw)**2
    r = fsum([
        (1+8*ch)/(12*c2**2)-(7+80*ch)/(24*c2)+1/ch-8*ch+(794-21*hw+6*hw**2)/72,
        lw*(ch+8*ch**2+64*c2*ch**2-6*c2**2*(8*ch**2-5))/(12*c2*ch*s2),
        lw*(26*c2-hw**2-18*(5+hz)+hw*(82+hz))/(12*s2*(1-hw)),
        lz*((36*c2**3+24*c2**2+4*c2-1)/(12*c2**2*s2)-(3*c2+2)/(2*ch*s2)
            - ch*(15*c2**2-11*c2+2)/(3*c2**2*s2)),
        (12-4*hw+hw**2)/12*(hw*lh/(1-hw)-wh), boson*wz,
        NC*(4*bw*tw-2*bw**2-3*bw-2*tw**2-3*tw-12)/12, NC*2*lw/3,
        NC*bw*(d2+bw+2*tw)/(6*(bw-tw))*lb, NC*tw*(d2+tw+2*bw)/(6*(tw-bw))*lt,
        NC*(d2+tw+bw-2)/6*wtb])
    y = fsum([
        (1+8*ch)/(12*c2**2)+(175-416*ch+240*ch**2)/(36*c2)+(262-288*ch+3*hw**2-3*hw*hz)/36,
        lw*((1+8*ch)/(12*c2)+(hw-30+64*ch-48*ch**2)/12),
        -lz*((1+8*ch)/(12*c2**2)+(hz+34-96*ch+48*ch**2)/(12*c2)),
        -hw**2*s2*lh/12, boson*wz,
        ((1-4*ch-36*ch**2)/(12*c2)+(5-8*ch-12*ch**2)/3)*b0(z, w, w, mu2),
        -((hw-4)*hw/12+1)*wh, ((hz-4)*hw/12+1/ch)*b0(z, h, z, mu2),
        NC*((11-22*ch+20*ch**2)/(9*c2)-d2/6-1+2*lw/3-(40*ch**2-44*ch+22)/(27*c2)*lz),
        NC*(9*(bw-tw)-8-8*ch+16*ch**2)/54*bw*lb,
        NC*(9*(tw-bw)+16-80*ch+64*ch**2)/54*tw*lt,
        NC*(5-4*ch+8*ch**2+(16*ch**2-8*ch-17)*bz)/(54*c2)*b0(z, b, b, mu2),
        NC*(17-40*ch+32*ch**2+(64*ch**2-80*ch+7)*tz)/(54*c2)*b0(z, t, t, mu2),
        NC*(d2+bw+tw-2)/6*wtb])
    return r, y


def higher(s2, mt, mh, alpha_s):
    """Published higher-order fits to r and Y. Their stated range is s2=.230–.232."""
    ds, da = s2/.231-1, alpha_s/.1184-1
    dT, dt, dH = log(mt/173.34), (mt/173.34)**2-1, log(mh/125.15)
    return (1e-4*(-2.8472779+1.620742*ds+1.773226*dT-.364310*dH+1.137797*da),
            1e-4*(-18.616753+15.972019*ds-16.216781*dt+.0152367*dH-13.633472*da))


def scale_test(s2, mz, mt, mb, mh):
    """d/dln mu^2 must reproduce the one-doublet, three-generation running."""
    h = 1e-3
    up, down = [coefficients(1-s2, mz, mt, mb, mh, mu=mz*(1+x)) for x in (h, -h)]
    span = 2*log((1+h)/(1-h))
    got = [(a-b)/span for a, b in zip(up, down)]
    want = [19/6, s2*(19/6+41/6*s2/(1-s2))]
    assert max(abs(a/b-1) for a, b in zip(got, want)) < 1e-8
    return want


def benchmark():
    """Predict M_W from the published inputs, including the higher-order fits."""
    alpha, gmu, mz = 1/137.035999074, 1.1663781e-5, 91.1876
    mt, mb, mh, alpha_s = 173.34, 4.8, 125.15, .1184
    leptons = [m*m/mz**2 for m in (.510998928e-3, .1056583715, 1.77682)]
    s2, c2, bz = .2314, 1-.2314, (mb/mz)**2
    for _ in range(30):
        delta = -alpha/(4*pi)*fsum([
            2/3, *(4*log(x)/3 for x in leptons), -7*log(c2), 16*log((mt/mz)**2)/9,
            NC*(-196/81-4*(1+2*bz)*b0(mz**2, mb**2, mb**2, mz**2)/27-8*bz*log(bz)/27)])
        delta += 1e-4*(1.751181-.523813*(s2/.231-1))+.0275
        ahat = alpha/(1-delta)
        k = ahat/(4*pi*s2)
        r, y = [k*x+h for x, h in zip(coefficients(1-s2, mz, mt, mb, mh, c2=c2),
                                      higher(s2, mt, mh, alpha_s), strict=True)]
        root = sqrt(1-4*pi*ahat*(1-y)*(1+r)/(sqrt(2)*gmu*mz**2))
        old, s2 = s2, (1-root)/2
        c2 = (1+root)/(2*(1-y))
        if abs(s2-old) < 1e-13:
            break
    else:
        raise AssertionError("DGG iteration")
    mw = mz*sqrt(c2)
    # Quoted accuracies are 0.11 MeV, 5.1e-6 and 1.1e-7 in the coupling.
    assert abs(mw-80.35712) < 1.1e-4 and abs(s2-.2314483) < 5.1e-6
    assert abs(ahat-1/128.13385) < 1.1e-7
    return dict(M_W_GeV=mw, sin2=s2, alpha_inv=1/ahat)


def comparator(s2, alpha, mz, gmax, p, gref, mt, mb, mh, alpha_s):
    """Convert the inputs from the top-decoupled convention at first order."""
    c, lt = 1-s2, log((mt/mz)**2)
    r, y = [alpha/(4*pi*s2)*x for x in coefficients(c, mz, mt, mb, mh)]
    a, d = 4*alpha*lt/(9*pi), alpha*(1/s2-8/3)*lt/(6*pi)
    rd, yd = r-a-d, y-s2*d/c

    def rates(dr, dy):
        g = p*p*gmax*(1+dr-dy)
        return dict(M_W_GeV=mz*sqrt(c)*(1+dy/2), G_mu_GeV_m2=g, G_mu_over_ref_minus_1=g/gref-1)

    ho = higher(s2, mt, mh, alpha_s)
    return dict(m_t_GeV=mt, r_nondecoupled=r, Y_nondecoupled=y, r=rd, Y=yd, **rates(rd, yd),
                without_decoupling=rates(r, y),
                with_published_higher_orders=rates(rd+ho[0], yd+ho[1])
                | dict(rho_hat=1/(1-yd-ho[1])))


def alpha_s_run(alpha_z, mz, mu, flavors=5):
    beta = (33-2*flavors)/(12*pi)
    return alpha_z/(1+beta*alpha_z*log((mu/mz)**2))


def widths(pole, mw, mz, alpha_z):
    """Massless inclusive O(alpha_s) factor on the existing quark channels."""
    out = {}
    aw = alpha_s_run(alpha_z, mz, mw)
    for name, scale, born in (("W", aw, fsum(x for row in pole["W_quarks_GeV"] for x in row)),
                              ("Z", alpha_z, fsum(pole["Z_quarks_GeV"]))):
        total = pole[f"{name}_total_free_quarks_GeV"]
        out[name] = dict(alpha_s=scale, quark_Born_GeV=born, total_Born_GeV=total,
                         total_GeV=total+born*scale/pi)
    return out


def leakage(p, s2, mw, gamma_inv_sm):
    """Two alternative input schemes. Their shifts are not independent."""
    loss = 1-p*p
    c = 1-s2
    # Fixed alpha and M_Z give s2*c proportional to p^2/G_measured.
    # The smaller p therefore lowers s2 and RAISES M_W.
    exact = (1-sqrt(1-4*s2*c*p*p))/2
    shift = mw*(sqrt((1-exact)/c)-1)
    linear = mw*s2*loss/(2*(c-s2))
    assert exact < s2 and shift > 0 and abs(shift/linear-1) < 10*loss
    return dict(G_mu_relative=-loss, fixed_couplings_Gamma_inv_GeV=-loss*gamma_inv_sm,
                measured_Gmu_M_W_shift_GeV=shift)
