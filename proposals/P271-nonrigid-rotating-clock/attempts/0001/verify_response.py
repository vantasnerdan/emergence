#!/usr/bin/env python3
"""P271: check the rotating current and radiate a meridional solution, not a point dipole.

Pass --profile the NPZ produced by verify_p271.py --export-profile. Without a
profile only the exact identities and analytic source limits are checked.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
from numpy.polynomial.legendre import leggauss
from scipy.linalg import eigvalsh, expm
from scipy.optimize import root
from scipy.special import j0, j1


E4 = 0.1
BETA = E4**2 * sum(q*q for q in (1, 5, -7, -8, 9)) / (24 * math.pi**2)


def identities():
    u, a, b = (sp.Matrix(sp.symbols(f'{name}:4')) for name in ('u', 'a', 'b'))
    tu = sp.Matrix([0, u[2], -u[1], 0])

    def wedge(x, y):
        return x[0]*y[3] - x[3]*y[0]

    # Only on tangent derivatives of a unit field do the two last terms vanish
    # and the leading coefficient become one. Do not use this shortcut on D4.
    det = sp.Matrix.hstack(u, tu, a, b).det()
    assert sp.expand(det + u.dot(u)*wedge(a, b) - u.dot(a)*wedge(u, b)
                     + u.dot(b)*wedge(u, a)) == 0
    # At a spatial Fourier mode, eliminate the longitudinal electric field.
    k, m, d, e = sp.symbols('k m d e', positive=True)
    optimum = k*d/(k*k + m*m)
    assert sp.cancel(e**2 + (d-k*e)**2/m**2 - d**2/(k*k+m*m)
                     - (1+k*k/m**2)*(e-optimum)**2) == 0
    # Elliptical transverse shear. The scalar average is controlled by its
    # discriminant, the vector average by the exact concave tangent remainder.
    x, c, t = sp.symbols('x c t')
    dc, dt = 1+x*(c-1), 1+x*(t-1)
    assert sp.expand(dc**2-x*x*(c*c-1)-1-2*x*(1-x)*(c-1)) == 0
    assert sp.cancel(c/dc+(1-x)*(t-c)/dc**2-t/dt
                     - x*(1-x)*(t-c)**2/(dc**2*dt)) == 0
    # Anomaly coefficients of two opposite mass phases and vector charges.
    f, w = sp.symbols('eF hW')
    assert sp.expand((f+w)**2 - (f-w)**2) == 4*f*w
    y = sp.symbols('y', nonnegative=True)
    point = sp.integrate(sp.cancel(2*y*(y**3-1)/(1-y**2)), (y, 0, 1))
    assert sp.simplify(point - 2*sp.log(2) + sp.Rational(8, 3)) == 0
    # With μ=Ω the regulated photon term is -log(1+1/a). The real
    # logarithm alone grows; the sum tends to the point magnetic answer.
    cuts = np.array([1e-4, 1e-8])
    z = np.sqrt(1-cuts)
    real = 2*np.log1p(z) - np.log(cuts) - 2*z - 2*z**3/3
    inclusive = real - np.log1p(1/cuts)
    assert real[1] - real[0] > 9 and abs(inclusive[1] - float(point)) < 1e-8
    return {'point_subtracted_integral': float(point), 'weyl_beta': BETA}


def components(profile):
    """Return coordinates and the four φ-integrated source prefactors per η."""
    r = profile['r'][:, None]
    mu = profile['mu'][None, :]
    st = np.sqrt(1-mu*mu)
    p = profile['pi_rho']
    weight = math.pi * r**2 * profile['radial_weights'][:, None] * profile['mu_weights'][None, :] * p
    er, et = -profile['omega0_r'], -profile['omega0_theta']/r
    wp = profile['omega_phi']  # includes Ω
    br = (profile['omega_phi_theta'] + (mu/st)*wp)/r
    bt = -profile['omega_phi_r'] - wp/r
    return tuple(x.ravel() for x in (r*st, r*mu, weight*(er*st+et*mu),
                 weight*(er*mu-et*st), weight*(br*st+bt*mu), weight*(br*mu-bt*st)))


def flux(source, omega, x, order):
    """Return inclusive spectral power, plus the on-shell magnetic-only control."""
    rho, z, mr, mz, pr, pz = source
    k = omega * math.sqrt(1-x)
    vv, ww = leggauss(order)
    full = magnetic = 0.0
    for v, weight in zip(vv, ww):
        u = math.sqrt(1-v*v)
        arg = k*u*rho
        b1 = j1(arg)
        # ∫exp(iφ-iξcosφ) e_ρ dφ / π, then the corresponding z coefficient.
        # Interior Gauss nodes and k>0 imply ξ>0.
        even = 2*b1/arg
        phase = np.exp(-1j*k*v*z)
        fx, fy, fz = (2*j0(arg)-even)*phase, 1j*even*phase, -2j*b1*phase
        mom = np.array([fx @ mr, fy @ mr, fz @ mz])
        pol = np.array([fx @ pr, fy @ pr, fz @ pz])
        n = np.array([u, 0., v])
        jm = k*np.cross(n, mom)
        current = jm - omega*pol  # common i omitted
        jl = n @ current
        jt = current - n*jl
        full += weight * (np.vdot(jt, jt).real + x*abs(jl)**2)
        magnetic += weight * np.vdot(jm, jm).real
    return omega*k/(16*math.pi) * np.array([full, magnetic])


def spectral(source, omega, order):
    photon, magnetic = flux(source, omega, 0., order)
    if not (np.isfinite(photon) and photon > 0):
        raise ValueError('No resolved transverse photon signal; no normalized conversion rate')
    # y=k/Ω smooths the square-root endpoint. Subtract the *same* source
    # before integrating; taking a separate logarithmic cut is unnecessary.
    nodes, weights = leggauss(order)
    integral = 0.
    for y, weight in zip((nodes+1)/2, weights):
        x = 1-y*y
        power, _ = flux(source, omega, x, order)
        integral += weight*y*(power-photon)/(x*photon)
    return np.array([photon, magnetic, photon*(1+BETA*integral)])


def gaussian_check():
    """Analytic finite-k source, sensitive to both the relative sign and phase.

    Take a=2 exp(-r²/4), wφ=ρ exp(-r²/4), p=ρ exp(-r²/4)/(2π)^(3/2).
    The magnetic transform is [d-k(k·d)] exp(-k²/2), d=(1,i,0).
    The two transverse currents including polarization are proportional to
    -i[1+Ω k²/2-Ω(1+k²)v²/2] and v(1-Ω/2), v=cosθ. Not a soliton.
    """
    nodes, weights = leggauss(48)
    mu, wm = leggauss(20)
    r = 6*(1+nodes[:, None])
    rho = r*np.sqrt(1-mu**2)
    gaussian = np.exp(-r*r/4)
    source = components(dict(r=r[:, 0], mu=mu, radial_weights=6*weights, mu_weights=wm,
                             pi_rho=rho*gaussian/(2*math.pi)**1.5,
                             omega0_r=-r*gaussian, omega0_theta=0.,
                             omega_phi=rho*gaussian, omega_phi_r=rho*(1/r-r/2)*gaussian,
                             omega_phi_theta=r*mu*gaussian))
    k = 0.8
    a, b = 1+k**3/2, (1+k*k)*k/2
    norm = k**4 * math.exp(-k*k)/(8*math.pi)
    expected = norm * np.array([a*a - 2*a*b/3 + b*b/5 + (1-k/2)**2/3, 4/3])
    np.testing.assert_allclose(flux(source, k, 0., 8), expected, rtol=1e-11, atol=0)


def dynamics(profile, omega, charge, energy):
    """Fixed-Q Galerkin evolution with independent toroidal and longitudinal Proca modes."""
    r = profile['r'][:, None]
    mu = profile['mu'][None, :]
    st = np.sqrt(1-mu*mu)
    rho, z = r*st, r*mu
    weight = 2*math.pi*r**2 * profile['radial_weights'][:, None]*profile['mu_weights'][None, :]

    def integrate(field):
        return np.sum(weight*field)

    def gradient(name):
        dr = profile[name+'_r']
        dt = profile[name+'_theta']/r
        return st*dr+mu*dt, mu*dr-st*dt

    def gram(fields):
        return np.array([[integrate(a*b) for b in fields] for a in fields])

    pion_mass = np.zeros((2, 2))
    ur = integrate((profile['pi_rho']/rho)**2)
    uz = 0.
    for name in ('sigma', 'pi_rho', 'pi_z'):
        dr, dz = gradient(name)
        ur += integrate(dr**2)
        uz += integrate(dz**2)
        pion_mass += gram([rho*dr, z*dz])
    potential = integrate(1-profile['sigma'])
    inertia = integrate(profile['pi_rho']**2)
    w = profile['omega_phi']
    wr, wz = gradient('omega_phi')
    tor = gram([-w-rho*wr, -z*wz, w])
    tz, tr, tw = integrate((wr+w/rho)**2), integrate(wz**2), 3*integrate(w*w)
    source = 15*profile['B0']
    coupling = integrate(source*rho*w)
    # Λ_tor = coupling/Ω. The gradient term includes the azimuthal derivative.
    shear = ur/2 - integrate(source*profile['omega0'])/8 - omega*coupling/2
    assert shear > 0
    a = profile['omega0']
    ar, az = gradient('omega0')
    kr, kz = integrate(ar**2), integrate(az**2)
    electric, static_mass = kr+kz, 3*integrate(a*a)
    divergence = source-3*a
    div2 = integrate(divergence**2)/3
    # Each row contributes 1/2 exp(i α + j β)(A+B·C+D·C²+F·y+G·y²).
    # C rescales the toroidal one-form, 1+y the pushed electric flux.
    rows = np.array([
        [0, 1, ur, 0, tw, 0, 0], [2, -1, uz, 0, 0, 0, 0],
        [2, 1, 2*potential, 0, 0, 0, 0],
        [0, -1, kr, 0, tr, 2*kr, kr], [-2, 1, kz, 0, tz, 2*kz, kz],
        [-2, -1, static_mass+charge**2/inertia, -2*charge*coupling/inertia,
         coupling**2/inertia, -2*electric, div2]])
    scales = rows[:, :2]

    def evaluate(q):
        c, y = q[2:]
        a0, b, d, f, g = (0.5*np.exp(scales @ q[:2])[:, None]*rows[:, 2:]).T
        value = a0 + b*c + d*c*c + f*y + g*y*y
        grad = np.column_stack((scales*value[:, None], b+2*d*c, f+2*g*y))
        hessian = np.zeros((4, 4))
        hessian[:2, :] = scales.T @ grad
        hessian[2:, :2] = hessian[:2, 2:].T
        hessian[2, 2], hessian[3, 3] = 2*d.sum(), 2*g.sum()
        return value.sum(), grad.sum(axis=0), hessian

    initial = np.array([0., 0., 1., 0.])
    assert abs(evaluate(initial)[0]-energy) < 1e-3
    equilibrium = root(lambda q: evaluate(q)[1:], initial, jac=True)
    assert equilibrium.success and np.linalg.norm(equilibrium.fun) < 1e-8
    shift = np.max(abs(equilibrium.x-initial))
    alpha, beta, c, y = equilibrium.x
    vol = math.exp(2*alpha+beta)
    rate = (charge-c*coupling)/(vol*inertia)
    assert shift < 0.01 and abs(rate-omega) < 0.003
    _, _, h = evaluate(equilibrium.x)
    # Eliminate the electric momentum y conjugate to the gradient amplitude D.
    hyy = h[3, 3]
    mass, stiffness, gyro = np.zeros((3, 4, 4))
    mass[:2, :2] = vol*pion_mass
    mass[:3, :3] += math.exp(beta)*tor*np.outer([c, c, 1], [c, c, 1])
    mass[3, 3] = electric**2/hyy
    stiffness[:3, :3] = h[:3, :3]-np.outer(h[:3, 3], h[3, :3])/hyy
    stiffness[3, 3] = 3*(math.exp(beta)*kr+math.exp(2*alpha-beta)*kz)
    half_dim = np.array([1., .5])
    gyro[:2, 3] = (-half_dim*static_mass - y*(np.array([kr, kz])-half_dim*electric)
                    + electric*h[:2, 3]/hyy)
    gyro[3, :2] = -gyro[:2, 3]
    shapes = eigvalsh(stiffness, mass)
    assert shapes[0] > 0 and hyy > 0
    generator = np.vstack((np.eye(4, 8, k=4), -np.linalg.solve(mass, np.hstack((stiffness, gyro)))))
    eigs = np.linalg.eigvals(generator)
    assert max(abs(eigs.real)) < 1e-8
    # A trace-free deformation, at rest in the rotating frame. All modes live.
    state = np.array([1e-3, -2e-3, 0., 0., 0., 0., 0., 0.])
    step = expm(generator*(2*math.pi/rate)/256)
    trajectory = [state]
    for _ in range(8*256):
        trajectory.append(step @ trajectory[-1])
    q, velocity = np.split(np.asarray(trajectory), 2, axis=1)
    energies = np.sum(q*(q@stiffness) + velocity*(velocity@mass), axis=1)/2
    drift = np.max(abs(energies/energies[0]-1))
    assert drift < 1e-9
    return dict(equilibrium_offset=shift, frequency=rate, shear_coefficient=shear,
                no_gyro_frequencies=np.sqrt(shapes).tolist(),
                coupled_frequencies=sorted(float(x.imag) for x in eigs if x.imag > 0),
                peak_displacements_8_turns=np.max(abs(q), axis=0).tolist(),
                quadratic_energy_relative_drift=drift)


def radiate(path):
    with np.load(path, allow_pickle=False) as profile:
        omega, charge, energy = (float(profile[key]) for key in ('Omega', 'J', 'E'))
        if not (0 < omega < 1 and charge > 0):
            raise ValueError('Expected a positive sub-pion-frequency P271 rotor')
        source = components(profile)
        modes = dynamics(profile, omega, charge, energy)
    coarse = spectral(source, omega, 6)
    resolved = spectral(source, omega, 10)
    photon, magnetic, inclusive = resolved
    variation = np.max(abs(coarse-resolved)/resolved)
    assert variation < 1e-4 and inclusive > 0
    # A real source and its opposite-frequency partner. Time averaging is
    # already included; do not multiply by a second polarization count.
    moment = source[2].sum()
    eta = E4/(2*math.pi**2)
    return dict(Omega=omega, J=charge, E=energy, modes=modes, moment_per_eta=moment,
                point_power_per_eta2=omega**4*moment**2/(6*math.pi),
                no_polarization_per_eta2=magnetic, photon_per_eta2=photon,
                inclusive_per_eta2_mu_eq_Omega=inclusive,
                angular_spectral_relative_change=variation,
                example_eta_at_Omega=eta,
                local_rotations_per_fractional_charge=charge*omega**2/(2*math.pi*eta**2*inclusive))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, action='append', default=[])
    args = parser.parse_args()
    result = identities()
    gaussian_check()
    if args.profile:
        result['sources'] = [radiate(path) for path in args.profile]
    print(json.dumps(result, indent=2, allow_nan=False))
