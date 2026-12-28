"""P306/0002. Degenerate partners, common thermal potential and weak-current tests."""
import os

os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import json
import sys
from math import exp, fsum, hypot, isclose, log, pi, sqrt
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad, simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import k1e, kv, zeta

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "0001"))
import verify_p306 as first
import feedback as legacy
from feedback import check_spurion
from frontier_inputs import (ALPHA_Z_INV, B_CHI, G2, GY, M, M_CHI_GEV as MX, MZ_GEV,
                             SIN2_W, S_STAR, U_MEV, baseline)
from verify_p306 import (EXPANSION, TARGET, TR, bose_decay, scalar_data, transmission,
                         weak, width)
from global_response import global_check


def load(pid):
    return baseline(pid, "0002")


def check_partners(spec, h):
    assert spec["real_triplets"] == 2 and spec["majorana_triplets"] == 1
    assert isclose(spec["m_GeV"], MX, rel_tol=1e-13)
    assert isclose(spec["h_b"], h, rel_tol=1e-11)
    assert spec["r"] == 1 and spec["M_s_GeV"] == 2e4


def current_test(higgs, strip):
    """Inclusive light rates for a common finite-resolution filter."""
    ckm = np.asarray(higgs["ckm_abs"])
    assert .96 < ckm[0, 0] < .99 and 1 < higgs["charged_u_d_GeV"][1][1] < 2
    for axis in (0, 1):
        assert np.max(abs(np.sum(ckm**2, axis=axis)-1)) < 1e-10
    v = higgs["v_GeV"]
    masses, b2, _ = first.strip(v, strip["m_ref_GeV"])
    gmax = strip["G_max_GeV_m2"]
    gref = first.old.G_MU_PHYS*1e6

    def fraction(x):
        return first.channel(masses, b2, x*v)[0, 0]**4

    zfull = 3*(G2**2+GY**2)*MZ_GEV/(96*pi)
    assert abs(strip["pole_widths"]["Z_invisible_GeV"]/zfull-fraction(1)) < 1e-11
    assert abs(strip["G_mu_tree_GeV_m2"]/gmax-fraction(1)) < 1e-11
    needed = gref/gmax
    tune = brentq(lambda x: fraction(x)-needed, 1., 10.)
    assert abs(fraction(tune)-needed) < 1e-13
    assert 1-needed**2 > .01 > strip["rate_leakage"]
    assert min(strip["electron_neutrino_weights"]) > 0
    return dict(Vud=ckm[0, 0], Gref_over_Gmax=needed, tree_Gmu_over_Gref=fraction(1)/needed,
                Gref_fit_Lambda_over_v=tune, Gref_fit_rate_loss=1-needed**2,
                Gref_fit_Z_invisible_GeV=zfull*fraction(tune), unsuppressed_Z_invisible_GeV=zfull)


def free_beta(row, ratio, gv, strip, higgs):
    """Allowed static neutron decay with the point-proton Coulomb factor."""
    me, delta = row["m_e_MeV"], row["delta_np_MeV"]
    neutrinos = np.asarray(higgs["neutrino_eV"])*1e-6
    weights = strip["electron_neutrino_weights"]
    norm = ((strip["G_max_GeV_m2"]*1e-6*higgs["ckm_abs"][0][0]*gv)**2
            * (1+3*ratio**2)/(2*pi**3*first.old.HBAR_MEV_S))

    def integral(m, order, coulomb):
        q = delta-me-m
        if q <= 0:
            return 0.
        x, w = np.polynomial.legendre.leggauss(order)
        theta = pi*(x+1)/4
        # Both energy endpoints are regular in this coordinate.
        a, b = q*np.sin(theta)**2, q*np.cos(theta)**2
        E, nu = me+a, m+b
        p, k = np.sqrt(a*(2*me+a)), np.sqrt(b*(2*m+b))
        if coulomb:
            c = 2*pi*first.old.ALPHA_EM*E
            p = c/(-np.expm1(-c/p))
        return fsum(w*p*E*k*nu*q*np.sin(2*theta))*pi/4

    def rates(order, coulomb=True):
        return [norm*w*integral(m, order, coulomb) for m, w in zip(neutrinos, weights, strict=True)]

    partial = rates(96)
    total = fsum(partial)
    assert [bool(r > 0) for r in partial] == row["free_beta_minus"]
    assert abs(total/fsum(rates(48))-1) < 1e-8
    pw = fsum(rates(96, False))
    assert 0 < pw < total < total/gv**2
    return dict(by_neutrino_s_inv=partial, total_s_inv=total, lifetime_s=1/total,
                plane_wave_s_inv=pw, unit_gV_s_inv=total/gv**2)


class Plasma(first.Bath):
    """Pressure and entropy from the same vacuum-tangent free energy."""
    def __init__(self, higgs, tower, response):
        projection, scalars = scalar_data(higgs)
        super().__init__(higgs, scalars, tower)
        self.proj = projection[:4]
        self.scalars = scalars
        self.v2 = higgs["v_GeV"]**2
        self.radial2 = fsum((projection*np.asarray(higgs["masses_GeV"]))**2)
        self.lam = self.radial2/(2*self.v2)
        assert .12 < self.lam < .15
        # Squared-mass derivatives with respect to the squared order parameter.
        a = self.masses[:, 0]**2/self.v2
        a[3:7] = self.lam*(1+2*self.proj**2)
        a[7:10] = self.lam
        a[20:] = 0.   # Vectorlike strip masses held fixed.
        self.slopes = response*a*self.g/(2*pi*pi)
        self.tc = brentq(lambda T: self.shift(T)[0]-self.radial2/2, 20., 500.)

    def shift(self, T):
        e = np.hypot(self.masses/T, self.u)
        b = np.exp(-e)
        f = b/(1-self.sign*b)
        q = f*(1+self.sign*f)
        return tuple(T*T*fsum(self.slopes*(moment@self.measure))
                     for moment in (f/e, q, q*(e*(1+2*self.sign*f)-1)))

    def state(self, T, restored):
        t, dt, ddt = self.shift(T)
        d = self.v2 if restored else t/self.lam
        assert 0 <= d <= self.v2*(1+1e-10)
        frac = max(0., 1-d/self.v2)
        entropy0, rho0, jac0 = super().__call__(T)
        s0 = entropy0*(2*pi*pi/45)*T**3
        u0 = rho0*(pi*pi/30)*T**4
        p = T*s0-u0+d*t/2-self.lam*d*d/4
        s = s0+d*dt/(2*T)
        ds = 3*s0*jac0+(d*(ddt-dt)+(0. if restored else dt*dt/self.lam))/(2*T)
        rho = T*s-p
        assert min(s, p, rho, ds, t, dt) > 0
        return p, s, rho, ds/(3*s), t, frac

    def audit(self):
        out = {}
        for T in (5., 20., 60., .99*self.tc, 1.01*self.tc, TR):
            def state(u):
                return self.state(T*exp(u), T*exp(u) >= self.tc)

            p, s, rho, jac, t, f = state(0)
            eps = 1e-5
            plus, minus = state(eps), state(-eps)
            assert abs((plus[0]-minus[0])/(2*eps*T*s)-1) < 1e-8
            assert abs((plus[2]-minus[2])/(6*eps*T*s*jac)-1) < 1e-8
            out[str(T)] = dict(gs=s*45/(2*pi*pi*T**3), grho=rho*30/(pi*pi*T**4),
                               jacobian=jac, shift_over_T2=t/T**2, v_over_v0=sqrt(f))
        left, right = [self.state(self.tc, flag) for flag in (False, True)]
        assert np.allclose(left[:3], right[:3], rtol=1e-11) and left[3] > right[3]
        return out


def static_checks(plasma, scalar):
    """Test the radial truncation against P305 and a static-pole mutation."""
    minimum = scalar["phases_energy_over_v4"][0]
    assert isclose(-4*minimum, plasma.lam, rel_tol=1e-10)
    # The projection onto the first four eigenmodes alone is a lower bound.
    transverse2 = fsum((plasma.proj*(plasma.scalars[:4]**2-plasma.radial2))**2)
    gradient = sqrt(transverse2*plasma.v2)/(4*sqrt(2))
    assert gradient > 1e4

    def gap(T):
        shift = plasma.shift(T)[0]
        static2 = plasma.radial2-2*shift
        return 4*static2-(plasma.scalars[1]**2+shift)

    crossing = brentq(gap, 20., plasma.tc)
    t = plasma.shift(crossing)[0]
    residue = (plasma.radial2-2*t)*plasma.proj[1]**2
    assert gap(20.) > 0 > gap(.99*plasma.tc) and residue > 0
    assert plasma.radial2-2*t > (2*MX)**2
    return dict(energy_over_v4=minimum, transverse_force_floor_GeV3=gradient,
                static_pair_crossing_GeV=crossing, static_exchange_residue_GeV2=residue)


class PairCut(first.Scatter):
    """Bose moments for scalar and Majorana daughters on the same invariant cut."""
    def pair(self, i, j, z, proj, strength, threshold):
        a, b = z[i], z[j]
        n, m = np.arange(1, int(42/a)+1), np.arange(1, int(42/b)+1)
        boost = np.add.outer(n*a, m*b)
        keep = boost <= 42
        if not np.any(keep):
            return np.zeros(2)
        base = boost[keep, None]
        nm = np.multiply.outer(n, m)[keep, None]
        d = self.t*(2*base+self.t)/nm
        s = d+(a+b)**2  # s_phys / T²
        assert (a+b)**2 > max(threshold, max(z[:4])**2)
        phase = np.sqrt((d/self.t)*(d+4*a*b)*(1-threshold/s))
        if i == j:
            amplitude = 1.
            if strength:
                for k, r in enumerate(proj):
                    amplitude += strength*r*r*(1+2*(i == k))/(s-z[k]**2)
        else:
            amplitude = strength*proj[i]*proj[j]*(1/(s-z[i]**2)+1/(s-z[j]**2))
        kernel = phase*k1e(base+self.t)*amplitude**2
        factor = np.exp(-base[:, 0])/nm[:, 0]/(8*pi**4)
        return np.array([fsum((w@self.weights)*factor) for w in (kernel, kernel*s)])

    def __call__(self, z, proj, strength, threshold, restored):
        parts = []
        for i in range(len(z)):
            count = 3 if i >= 4 else 1 + 3*int(i == 0 and restored)
            parts.append(count*self.pair(i, i, z, proj, strength, threshold))
            if i < 4 and strength:
                for j in range(i):
                    parts.append(2*self.pair(i, j, z, proj, strength, threshold))
        return tuple(map(fsum, zip(*parts, strict=True)))


def cut_checks():
    # At zero daughter mass the angular average kills the spatial dot product.
    calc = PairCut(48)
    for z in (.5, 1., 3.):
        def moment(power):
            def integrand(p):
                e = hypot(p, z)
                return p*p*e**power/(exp(e)-1)
            return quad(integrand, 0., 60., epsabs=1e-13)[0]/(2*pi*pi)
        unweighted, weighted = calc.pair(0, 0, [z], [1.], 0., 0.)
        assert abs(unweighted/moment(-1)**2-1) < 1e-6
        assert abs(weighted/(2*z*z*moment(-1)**2+2*moment(0)**2)-1) < 1e-6
    # Independent inhomogeneous, massive, nonconstant amplitude angular check.
    z = np.array([1.3, 2.1])
    proj = np.array([.8, .6])
    t, w = np.polynomial.legendre.leggauss(64)
    p = 20*(1+t)
    e = np.hypot(z[:, None], p)
    f = 20*w*p**2/(2*pi*pi*e*np.expm1(e))
    s = fsum(z*z)+2*(np.outer(e[0], e[1])[:, :, None]-np.outer(p, p)[:, :, None]*t)
    amp = .48*(1/(s-z[0]**2)+1/(s-z[1]**2))
    ker = np.sqrt(1-.5/s)*amp**2
    expected = [f[0]@(k@w)@f[1]/2 for k in (ker, ker*s)]
    actual = calc.pair(0, 1, z, proj, 1., .5)
    assert np.max(abs(actual/expected-1)) < 1e-7


def amplitude_bound(plasma):
    return 1+3*plasma.radial2/(4*min(plasma.scalars)**2-max(plasma.scalars[:4])**2)


def high_energy_tail(T, plasma, cutoff):
    # Analytic upper bound for the extrapolated paired kernel above sqrt(s)=cutoff.
    u = cutoff/6
    assert u > T
    moments = 2*((u**2/12)*(pi*pi*u**4/30)+(zeta(3)*u**3/pi**2)**2)
    return exp(-cutoff*(1/T-1/u))*28*amplitude_bound(plasma)**2*moments/(2*MX**2)


CUTOFF = 1e4  # Below the heavy sterile lower bound, alignment sector and mediator.


def thermal_history(grav, higgs, tower, h, resolution, *, response=1., hard=1., tr=TR):
    """Positive source in log(TR/T), including both real triplets and all Majoranas."""
    plasma = Plasma(higgs, tower, response)
    scatter = PairCut(24*resolution)
    energies = (20., 60., 120., TR, tr)
    checks = plasma.audit()
    teq = []
    zcut = (2*MX)**2

    def source(T, restored):
        _, entropy, rho, jac, t, frac = plasma.state(T, restored)
        H = sqrt((rho+grav["V_swap_GeV4"])/(3*grav["D_GeV2"]))
        pref = EXPANSION*jac/(entropy*H)
        poles = np.sqrt(plasma.scalars**2+hard*t)
        assert max(poles) < CUTOFF
        ratios = poles/T
        vT = sqrt(plasma.v2*frac)
        dd = np.array([m*m*T/pi**2*bose_decay(m/T)*width(m, vT*h*r)
                       for m, r in zip(poles[:4], plasma.proj, strict=True)])
        ss, ss_s = scatter(ratios, plasma.proj, frac*plasma.radial2/T**2, zcut/T**2, restored)
        single = 3*h*h*T**4/(64*pi)
        even = fsum(dd)
        fermion = fsum(dd*(poles[:4]**2-zcut)/(2*MX**2))
        fs = single*(T*T*ss_s-zcut*ss)/(2*MX**2)
        combined = fsum((2*even, fermion, 2*single*ss, fs))
        direct = (fsum(dd*poles[:4]**2)+single*T*T*ss_s)/(2*MX**2)
        assert isclose(combined, direct, rel_tol=1e-13)
        # Lower bound on the equilibrium yield of one real or Majorana degree.
        yeq = MX**2*T*kv(2, MX/T)/(4*pi*pi*entropy)
        teq.append((yeq, jac*combined/(entropy*H)))
        return pref*np.array([2*even, fermion, 2*single*ss, fs, combined/jac,
                              single*high_energy_tail(T, plasma, CUTOFF)/T**4,
                              fsum(dd[1:]*poles[1:4]**2)/(2*MX**2)])

    # Split at the heat-capacity jump. Interpolate only within a single phase.
    tc = plasma.tc
    pieces = [(min(tr, tc), 2., False, 112)]
    if tc < tr:
        pieces.insert(0, (tr, tc, True, 32))
    total = np.zeros(7)
    independent = np.zeros(7)
    finite, finite_scatter = {}, {}
    for high, low, restored, n in pieces:
        u = np.linspace(0, log(high/low), n*resolution+1)
        table = np.array([source(high*exp(-x), restored) for x in u])
        assert np.min(table) >= 0
        independent += simpson(table, x=u, axis=0)
        spline = CubicSpline(u, table)
        # Use the positive Simpson integral for the tiny UV envelope.
        solution = solve_ivp(lambda x, y: spline(x), (0., u[-1]), total,
                             method="DOP853", rtol=1e-10, atol=1e-14,
                             max_step=u[1], dense_output=True)
        assert solution.success
        total = solution.y[:, -1]
        for T in energies:
            if low < T <= high:
                state = solution.sol(log(high/T))
                finite[str(T)] = fsum(state[:4])
                finite_scatter[str(T)] = fsum(state[2:4])
    omega = fsum(total[:4])
    pairs = fsum(total[2:4])
    assert abs(fsum(independent[:4])/omega-1) < 2e-5
    assert 0 < independent[5] < 1e-4*pairs
    assert total[1] > total[0] > 0 and total[3] > total[2] > 0
    assert 0 < total[4] < omega
    for key in finite:
        finite[key] = omega-finite[key]
        finite_scatter[key] = pairs-finite_scatter[key]
    y_min = min(q[0] for q in teq)
    return dict(Omega_h2_c1=omega, scalar_decays=total[0], Majorana_decays=total[1],
                scalar_scatter=total[2], Majorana_scatter=total[3], HH_scatter=pairs,
                decays_extra=total[6], decays_125=fsum(total[:2])-total[6],
                one_real_triplet=(total[0]+total[2])/2,
                simpson_c1=fsum(independent[:4]), without_entropy_derivative=total[4],
                extrapolation_above_cutoff_envelope=independent[5],
                finite_TR_c1=finite, finite_TR_scatter=finite_scatter, TR_GeV=tr,
                peak_dY_dlog_TR_over_T=max(q[1] for q in teq), min_equilibrium_Y_floor=y_min,
                max_source_over_equilibrium=max(s/y for y, s in teq), eos=checks,
                radial_m2_GeV2=plasma.radial2, Tc_GeV=tc, quartic=plasma.lam)


def paired_relic(grav, higgs, tower, portal, original):
    h = portal["h_b"]
    check_partners(portal, transmission(grav)[0])
    cut_checks()
    coarse = thermal_history(grav, higgs, tower, h, 1)
    full = thermal_history(grav, higgs, tower, h, 2)
    for key in ("Omega_h2_c1", "HH_scatter", "scalar_scatter", "decays_125", "decays_extra"):
        assert abs(coarse[key]/full[key]-1) < 2e-5, (key, coarse[key], full[key])
    omega = full["Omega_h2_c1"]
    c = sqrt(TARGET/omega)
    lam = c*h
    assert abs(c*c*omega-TARGET) < 1e-14 and c < .1
    assert c*c*full["max_source_over_equilibrium"] < 1e-6
    assert TARGET/EXPANSION < full["min_equilibrium_Y_floor"]*1e-6
    assert original["c_matched"]**2*omega > 30*TARGET
    # Change the thermal tadpoles and hard pole shift independently.
    variations = {}
    for label, a, b in (("half_response", .5, 1.), ("double_response", 2., 1.),
                        ("vacuum_poles", 1., 0.), ("double_hard_shift", 1., 2.)):
        sample = thermal_history(grav, higgs, tower, h, 1, response=a, hard=b)
        variations[label] = {k: sample[k] for k in ("Tc_GeV", "Omega_h2_c1", "HH_scatter")}
    assert variations["half_response"]["Tc_GeV"] > TR > variations["double_response"]["Tc_GeV"]
    assert abs(variations["double_hard_shift"]["Omega_h2_c1"]/omega-1) > .001

    warm = thermal_history(grav, higgs, tower, h, 2, tr=300.)
    assert abs(warm["finite_TR_c1"][str(TR)]/omega-1) < 1e-6
    assert warm["HH_scatter"] > full["HH_scatter"] > 0
    assert abs((warm["Omega_h2_c1"]-omega)/(warm["HH_scatter"]-full["HH_scatter"])-1) < 1e-6
    # Inclusive transition bound for the retained HH cuts at the EFT scale.
    amp = amplitude_bound(Plasma(higgs, tower, 1.))
    growth = lam*amp*sqrt(28*3/2)/MX/(16*pi)
    expansion = lam*higgs["v_GeV"]**2/(2*MX**2)
    assert growth*CUTOFF < 1e-8 and expansion < 1e-8
    assert portal["M_s_GeV"] > CUTOFF and higgs["non_doublet_alignment_GeV"] > CUTOFF
    mb = original["constant_gstar"]["Omega_h2_c1"]*higgs["masses_GeV"][0]**2/(2*MX**2)
    return dict(thermal=full, coarse_c1=coarse["Omega_h2_c1"], c_matched=c,
                lambda_matched=lam, c0_at_r1=2*c, Omega_h2_at_half=omega/4,
                Omega_h2_at_unpaired_fit=omega*original["c_matched"]**2,
                constant_gstar_paired_c1=mb, thermal_variations=variations,
                warmer_history=warm, EFT=dict(cutoff_GeV=CUTOFF, max_HH_factor=amp,
                    partial_wave_bound_at_cutoff=growth*CUTOFF,
                    contact_extrapolation_half_wave_GeV=.5/growth, mass_expansion=expansion,
                    integrated_Y_over_equilibrium_floor=TARGET/EXPANSION/full["min_equilibrium_Y_floor"],
                    peak_source_over_equilibrium=c*c*full["max_source_over_equilibrium"],
                    Majorana_y_radial=lam*higgs["v_GeV"]/(2*MX),
                    Majorana_contact_GeV_inv=lam/(2*MX)))


def evaluate():
    p303, p304, p305 = map(load, ("P303", "P304", "P305"))
    g, partners = p303["transfer"], p303["partners"]
    branches, finite = p304["weak_inputs"], p304["weak_inputs_finite"]
    fields = ("charged_u_d_GeV", "ckm_abs", "ckm_re", "ckm_im", "ckm_J")
    higgs = p305["transfer"] | {k: p305["flavor"][k] for k in fields}
    V = np.asarray(higgs["ckm_re"])+1j*np.asarray(higgs["ckm_im"])
    assert np.max(abs(V@V.conj().T-np.eye(3))) < 1e-10
    assert np.max(abs(abs(V)-higgs["ckm_abs"])) < 1e-12
    J = (V[0, 1]*V[1, 2]*V[0, 2].conjugate()*V[1, 1].conjugate()).imag
    assert isclose(J, higgs["ckm_J"], rel_tol=1e-10) and J > 0
    check_spurion(higgs)
    strip, tower = weak(higgs, branches)
    currents = current_test(higgs, strip)
    threshold = first.thresholds(finite, (np.asarray(higgs["neutrino_eV"])*1e-6).tolist(),
                                 strip["electron_neutrino_weights"], strip["G_max_GeV_m2"],
                                 strip["charged_GeV"][0]*1000, currents["Vud"])
    gv = p304["finite_current"]["gV"]
    assert 0 < gv < 1
    for name, row in threshold["branches"].items():
        if name.startswith("core_"):
            for k in ("singlet_s_inv", "triplet_s_inv"):
                row[k] *= gv**2
            row["gV"] = gv
            row["allowed_beta"] = free_beta(row, finite["core"]["gA"], gv, strip, higgs)
            assert all(row["free_beta_minus"]) and all(row["n_to_H"])
            assert abs(row["A_beta"]-p304["finite_current"]["A_beta"]) < 1e-10
    original = first.relic(g, higgs, tower)
    # The old unpaired counterexample uses only the selected upstream receipts.
    with patch.object(legacy, "load", load):
        feedback = legacy.feedback(original["c_matched"], strip["charged_GeV"][0]*1000)
    assert feedback["sterile_projection"]["heavy_floor_GeV"] > CUTOFF
    paired = paired_relic(g, higgs, tower, partners, original)
    paired["static_checks"] = static_checks(Plasma(higgs, tower, 1.), p305["scalar"])
    transfer = {k: v for k, v in higgs.items() if k != "mixing"}
    transfer["projection"] = scalar_data(higgs)[0].tolist()
    result = dict(upstream=dict(P303=g, P303_partners=partners, P304=branches,
                                P304_finite=finite, P305=transfer),
                  inputs=dict(U_MeV=U_MEV, S=S_STAR, M=M, b=B_CHI, m_chi_GeV=MX,
                              g2=G2, gY=GY, M_Z_GeV=MZ_GEV, alpha_Z_inv=ALPHA_Z_INV,
                              sin2_W=SIN2_W, Tc_GeV=first.TC, TR_GeV=TR),
                  P290=first.old_tower(), W3=strip, W3_finite=threshold,
                  current_closure=currents, relic=original, paired=paired, feedback=feedback)
    result["global_response"] = global_check(result)
    return result


if __name__ == "__main__":
    result = evaluate()
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("[PASS] P306/0002 paired sources, thermal potential and charged-current tests")
