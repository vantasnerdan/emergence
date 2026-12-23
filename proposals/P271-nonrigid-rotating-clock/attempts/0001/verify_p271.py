#!/usr/bin/env python3
"""Standalone P271 axial Adkins--Nappi equilibrium and finite-sector energy test.

Only numpy/scipy are required. Ordinary replay writes results.json beside this
file; --export-profile PATH additionally writes an interpolation-ready NPZ.
The spin labels below are classical proxies, not quantized energy poles.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp
from scipy.interpolate import BSpline
from scipy.linalg import eigh, cholesky, solve_triangular
from scipy.optimize import minimize, root_scalar
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from numpy.polynomial.legendre import leggauss, Legendre

G = 15.0
MV2 = 3.0
TARGETS = (math.sqrt(0.75), math.sqrt(3.75))


def radial_reference(radius):
    """Static spherical solution used only as an initial/reference chart."""
    r0 = 1.e-3
    r = np.unique(np.r_[np.geomspace(r0, 2., 160), np.linspace(2., radius + 2., 140)])
    c = G / (2. * math.pi**2)
    def fun(r, y):
        f, fp, w, wp = y
        return np.array([fp, -2*fp/r + np.sin(2*f)/r**2 + np.sin(f)
                         + c*wp*np.sin(f)**2/r**2,
                         wp, -2*wp/r + MV2*w + c*fp*np.sin(f)**2/r**2])
    def bc(a, b):
        rb = radius + 2.
        slope = (rb*rb + 2*rb + 2)/(rb*(1+rb))
        return np.array([a[0]-math.pi-r0*a[1],
                         a[3]-(MV2*a[2]+c*a[1]**3)*r0/3,
                         b[1]+slope*b[0], b[3]+(math.sqrt(MV2)+1/rb)*b[2]])
    f = 2*np.arctan((.8/r)**2)*np.exp(-.4*r)
    w = .8*np.exp(-.5*math.sqrt(MV2)*r)/(1+r*r)
    sol = solve_bvp(fun, bc, r, np.array([f, np.gradient(f,r),w,np.gradient(w,r)]),
                    tol=2.e-8, max_nodes=15000)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol


class Axial:
    """Tensor-product cubic radial / even Legendre shape discretization.

    q=(sigma,p,z); U=sigma+i[p cos(phi),p sin(phi),z]. Independent smooth
    charged and longitudinal log deformations a,c are unbounded coordinates.
    The stereographic chart changes smoothly between the origin and vacuum,
    preserving a nonzero degree-one background without an artificial sigma=0
    surface. Vector fields are solved in independent scalar/vector harmonics.
    """
    def __init__(self, intervals=34, degree=4, radius=14., nang=22, vector_l=8):
        self.spec = dict(intervals=intervals, degree=degree, radius=radius,
                         angular_quadrature=nang, vector_l=vector_l)
        self.radius = radius
        self.degree = degree
        self.ref = radial_reference(radius)
        edges = .4*np.sinh(np.linspace(0., np.arcsinh(radius/.4), intervals+1))
        knots = np.r_[np.repeat(0.,4), edges[1:-1], np.repeat(radius,4)]
        self.knots = knots
        spline = BSpline(knots, np.eye(len(knots)-4), 3)
        x, w = leggauss(5)
        self.r = np.concatenate([(a+b)/2+(b-a)*x/2 for a,b in zip(edges[:-1],edges[1:])])
        self.wr = np.concatenate([(b-a)*w/2 for a,b in zip(edges[:-1],edges[1:])])
        self.mu, self.wmu = leggauss(nang)
        self.st = np.sqrt(1-self.mu**2)
        self.rho = self.r[:,None]*self.st
        self.weight = 2*math.pi*(self.r**2*self.wr)[:,None]*self.wmu
        self.rb = spline(self.r)
        self.rd = spline(self.r,1)
        # Equal first two spline coefficients enforce radial derivative zero;
        # the final coefficient is fixed to zero, with matched physical tails.
        n = self.rb.shape[1]
        merge = np.zeros((n,n-2))
        merge[0,0] = merge[1,0] = 1.
        for j in range(2,n-1):
            merge[j,j-1] = 1.
        br, dr = self.rb@merge, self.rd@merge
        self.br, self.dr, self.ang, self.at = [], [], [], []
        for l in range(0,degree+1,2):
            poly = Legendre.basis(l)
            self.ang.append(poly(self.mu))
            self.at.append(-self.st*poly.deriv()(self.mu))
            fac = (self.r**2/(self.r**2+.25))**(l/2)
            df = np.zeros_like(fac) if l == 0 else fac*l*.25/(self.r*(self.r**2+.25))
            self.br.append(br*fac[:,None])
            self.dr.append(dr*fac[:,None]+br*df[:,None])
        self.br, self.dr = np.array(self.br), np.array(self.dr)
        self.ang, self.at = np.array(self.ang), np.array(self.at)
        self.shape = (2,len(self.ang),br.shape[1])
        self.size = math.prod(self.shape)
        f, fp = self.ref.sol(self.r)[:2]
        self.t = np.tan(f/2)[:,None]
        self.tlog = (fp/np.sin(f))[:,None]
        self.h = np.exp(-(self.r[:,None]/.7)**4)
        self.hr = -4*self.r[:,None]**3/.7**4*self.h
        self.electric, self.toroidal = [], []
        for l in range(0,vector_l+1,2):
            y = math.sqrt((2*l+1)/(4*math.pi))*Legendre.basis(l)(self.mu)
            yt = -math.sqrt((2*l+1)/(4*math.pi))*self.st*Legendre.basis(l).deriv()(self.mu)
            self.electric.append(self._vector_block(l,y,yt, l==0))
        for l in range(1,vector_l+2,2):
            poly = Legendre.basis(l)
            fac = math.sqrt((2*l+1)/(4*math.pi*l*(l+1)))
            y = fac*self.st*poly.deriv()(self.mu)
            yt = fac*(self.mu*poly.deriv()(self.mu)-(1-self.mu**2)*poly.deriv(2)(self.mu))
            self.toroidal.append(self._vector_block(l,y,yt,False))

    def _vector_block(self,l,y,yt,keep_origin):
        start = 0 if keep_origin else 1
        b, d = self.rb[:,start:-1], self.rd[:,start:-1]
        mat = d.T@((self.wr*self.r**2)[:,None]*d)
        mat += b.T@((self.wr*(l*(l+1)+MV2*self.r**2))[:,None]*b)
        return b,d,y,yt,splu(csc_matrix(mat))

    def coordinates(self,x,om):
        c = x.reshape(self.shape)
        val, dr, dt = [np.zeros((2,len(self.r),len(self.mu))) for _ in range(3)]
        for k in range(len(self.ang)):
            v = c[:,k]@self.br[k].T
            vr = c[:,k]@self.dr[k].T
            val += v[:,:,None]*self.ang[k]
            dr += vr[:,:,None]*self.ang[k]
            dt += v[:,:,None]*self.at[k]
        kap = math.sqrt(1-om*om)
        val[0] += ((1-kap)*self.r+np.log1p(kap*self.r)-np.log1p(self.r))[:,None]
        dr[0] += (1-kap+kap/(1+kap*self.r)-1/(1+self.r))[:,None]
        return val,dr,dt

    def fields(self,val,dr,dt,mu=None):
        # Analytic in all six local variables, allowing local complex-step AD.
        mu = self.mu if mu is None else np.asarray(mu)
        st = np.sqrt(1-mu*mu)
        ea, ec = np.exp(val)
        u = np.stack((ea*st, ec*mu),axis=-1)
        ur = u*np.moveaxis(dr,0,-1)
        ut = np.stack((ea*(mu+st*dt[0]),
                       ec*(-st+mu*dt[1])),axis=-1)
        norm = np.sum(u*u,axis=-1)
        nr = 2*np.sum(u*ur,axis=-1)
        nt = 2*np.sum(u*ut,axis=-1)
        mean = (2*val[0]+val[1])/3
        meanr = (2*dr[0]+dr[1])/3
        meant = (2*dt[0]+dt[1])/3
        anisotropy = np.log(norm)-2*mean
        k = self.t*np.exp(-self.h*anisotropy)
        v = k[...,None]*u
        vr = k[...,None]*(ur+(self.tlog-self.hr*anisotropy-self.h*(nr/norm-2*meanr))[...,None]*u)
        vt = k[...,None]*(ut-self.h[...,None]*(nt/norm-2*meant)[...,None]*u)
        den = 1+np.sum(v*v,axis=-1)
        q = np.concatenate(((2/den-1)[...,None],2*v/den[...,None]),axis=-1)
        def derivative(dv):
            dd = 2*np.sum(v*dv,axis=-1)
            return np.concatenate(((-2*dd/den**2)[...,None],
                                   2*dv/den[...,None]-2*v*dd[...,None]/den[...,None]**2),axis=-1)
        return q,derivative(vr),derivative(vt)

    def vector_solve(self,source,blocks,derivatives=False):
        out = np.zeros_like(source)
        outr, outt = np.zeros_like(source),np.zeros_like(source)
        for b,d,y,yt,lu in blocks:
            rhs = b.T@np.sum(self.weight*source*y,axis=1)
            coef = lu.solve(rhs)
            out += (b@coef)[:,None]*y
            if derivatives:
                outr += (d@coef)[:,None]*y
                outt += (b@coef)[:,None]*yt
        return (out,outr,outt) if derivatives else out

    def evaluate(self,x,om,gradient=True,electric_sign=1.,tor_sign=1.,detail=False,rotation_weight=None):
        om2 = om*om if rotation_weight is None else rotation_weight
        val,dr,dt = self.coordinates(x,om)
        q,qr,qt = self.fields(val,dr,dt)
        p = q[...,1]
        triple = np.sum(q*np.cross(qr,qt),axis=-1)
        bfac = 1/(2*math.pi**2*self.r[:,None]**2*self.st)
        baryon = p*triple*bfac
        w0 = self.vector_solve(G*baryon,self.electric)
        tor = self.vector_solve(G*self.rho*baryon,self.toroidal)
        e2 = .5*np.sum(self.weight*(np.sum(qr*qr,axis=-1)
                     +np.sum(qt*qt,axis=-1)/self.r[:,None]**2+p*p/self.rho**2))
        em = np.sum(self.weight*(1-q[...,0]))
        ee = .5*np.sum(self.weight*G*baryon*w0)
        lp = np.sum(self.weight*p*p)
        lt = np.sum(self.weight*G*self.rho*baryon*tor)
        potential = e2+em+electric_sign*ee
        inertia = lp+tor_sign*lt
        routh = potential-.5*om2*inertia
        grad = None
        if gradient:
            common = G*(electric_sign*w0-tor_sign*om2*self.rho*tor)
            fac = self.weight*common*bfac
            gq = fac[...,None]*(p[...,None]*np.cross(qr,qt))
            gq[...,1] += fac*triple
            gq[...,0] -= self.weight
            gq[...,1] += self.weight*p*(1/self.rho**2-om2)
            gqr = self.weight[...,None]*qr+fac[...,None]*p[...,None]*np.cross(qt,q)
            gqt = self.weight[...,None]*qt/self.r[:,None,None]**2+fac[...,None]*p[...,None]*np.cross(q,qr)
            local = []
            eps = 1.e-24
            for group in range(3):
                target = (val,dr,dt)[group]
                part = np.empty_like(target)
                for j in range(2):
                    changed = target.astype(complex)
                    changed[j] += eps*1j
                    args = [val,dr,dt]
                    args[group] = changed
                    dq,dqr,dqt = self.fields(*args)
                    part[j] = np.sum(gq*dq.imag+gqr*dqr.imag+gqt*dqt.imag,axis=-1)/eps
                local.append(part)
            gc = np.empty(self.shape)
            for k in range(len(self.ang)):
                gc[:,k] = (np.sum(local[0]*self.ang[k],axis=2)@self.br[k]
                           +np.sum(local[1]*self.ang[k],axis=2)@self.dr[k]
                           +np.sum(local[2]*self.at[k],axis=2)@self.br[k])
            grad = gc.ravel()
        info = dict(Omega=om,E=float(potential+.5*om*om*inertia),J=float(om*inertia),
                    Routhian=float(routh),V=float(potential),E2=float(e2),mass_term=float(em),
                    electric_energy=float(ee),Lambda_pi=float(lp),Lambda_toroidal=float(lt),
                    Lambda=float(inertia),B=float(np.sum(self.weight*baryon)),
                    gradient_inf=float(np.max(np.abs(grad))) if grad is not None else None)
        if detail:
            info.update(q=q,qr=qr,qt=qt,baryon=baryon,w0=w0,tor=tor,
                        val=val,dr=dr,dt=dt)
        return float(routh),grad,info

    def linearized_fields(self,x,om):
        val,dr,dt = self.coordinates(x,om)
        eps = 1.e-24
        derivatives = []
        for j in range(2):
            changed = val.astype(complex)
            changed[j] += 1j*eps
            derivatives.append(tuple(z.imag/eps for z in self.fields(changed,dr,dt)))
        basis = np.concatenate([(b[:,:,None]*y[None,None,:]).transpose(0,2,1)
                                for b,y in zip(self.br,self.ang)],axis=2)
        baser = np.concatenate([(b[:,:,None]*y[None,None,:]).transpose(0,2,1)
                                 for b,y in zip(self.dr,self.ang)],axis=2)
        baset = np.concatenate([(b[:,:,None]*y[None,None,:]).transpose(0,2,1)
                                 for b,y in zip(self.br,self.at)],axis=2)
        j0,jr,jt = [],[],[]
        for qa,qra,qta in derivatives:
            j0.append(qa[...,None]*basis[:,:,None,:])
            jr.append(qra[...,None]*basis[:,:,None,:]+qa[...,None]*baser[:,:,None,:])
            jt.append(qta[...,None]*basis[:,:,None,:]+qa[...,None]*baset[:,:,None,:])
        return tuple(np.concatenate(z,axis=-1).reshape(-1,self.size) for z in (j0,jr,jt))

    def solve(self,om,x=None,tol=2.e-7):
        if x is None:
            x = np.zeros(self.size)
        anchor = x.copy()
        j0,jr,jt = self.linearized_fields(anchor,om)
        w = np.repeat(self.weight.ravel(),3)
        wr = np.repeat((self.weight/self.r[:,None]**2).ravel(),3)
        free = j0.T@(w[:,None]*j0)+jr.T@(w[:,None]*jr)+jt.T@(wr[:,None]*jt)
        jp = j0.reshape(len(self.r),len(self.mu),3,self.size)[:,:,1,:].reshape(-1,self.size)
        free += jp.T@((self.weight/self.rho**2).ravel()[:,None]*jp)
        scale = 1/np.sqrt(np.diag(free))
        chol = cholesky(free*scale[:,None]*scale,lower=True)
        def physical(z):
            return anchor+scale*solve_triangular(chol.T,z,lower=False)
        def fun(z):
            value,grad,_ = self.evaluate(physical(z),om)
            return value,solve_triangular(chol,scale*grad,lower=True)
        opt = minimize(fun,np.zeros(self.size),jac=True,method="L-BFGS-B",
                       options=dict(maxiter=350,ftol=2.e-14,gtol=tol,maxls=35,maxcor=20))
        solution = physical(opt.x)
        _,gradient,info = self.evaluate(solution,om)
        info.update(iterations=int(opt.nit),evaluations=int(opt.nfev),solver_message=str(opt.message),
                    preconditioned_gradient_norm=float(np.linalg.norm(solve_triangular(chol,scale*gradient,lower=True))))
        if info["gradient_inf"] > 3.e-5:
            raise RuntimeError(f"Unresolved equilibrium at {om}: {info}")
        print(f"Omega={om:.8f} J={info['J']:.8f} E={info['E']:.8f} "
              f"B={info['B']:.8f} grad={info['gradient_inf']:.2e} n={opt.nit}",flush=True)
        return solution,info

    def diagnostics(self,x,om):
        _,g,d = self.evaluate(x,om,detail=True)
        q,qr,qt,b = d['q'],d['qr'],d['qt'],d['baryon']
        density = b*self.weight
        rr = self.r[:,None]**2
        axial = np.sum(density*rr*self.mu**2)
        transverse = .5*np.sum(density*rr*(1-self.mu**2))
        deformation = (axial-transverse)/(axial+2*transverse)
        angular_mean = np.sum(d['val']*self.wmu,axis=-1)/2
        angular_variance = np.sum(self.weight*np.sum((d['val']-angular_mean[:,:,None])**2,axis=0)*q[...,1]**2)
        # Includes F and orientation changes, so cannot mistake an ellipsoid
        # for a purely radial rescaling.
        changed = d['val'].astype(complex)+1j*1.e-24
        common_sigma_derivative = self.fields(changed,d['dr'],d['dt'])[0][...,0].imag/1.e-24
        sin2 = q[...,1]**2+q[...,2]**2
        common_sensitivity_error = np.max(abs(common_sigma_derivative/sin2+1))
        f = np.arccos(np.clip(q[...,0],-1.,1.))
        fmean = np.sum(f*self.wmu,axis=1)/2
        fm = np.sqrt(np.sum(self.weight*(f-fmean[:,None])**2)/np.sum(self.weight*f*f))
        gc = np.arctan2(q[...,1],q[...,2])-np.arccos(self.mu)
        gm = np.sqrt(np.sum(self.weight*np.sin(f)**2*gc*gc)/np.sum(self.weight*np.sin(f)**2))
        outer = self.r > .75*self.radius
        tail = {"charged_mass":math.sqrt(1-om*om),"neutral_mass":1.,
                "outer_quarter_E2_fraction":float(np.sum(self.weight[outer]*(.5*np.sum(qr[outer]**2,axis=-1)
                     +.5*np.sum(qt[outer]**2,axis=-1)/rr[outer]+.5*q[outer,:,1]**2/self.rho[outer]**2))/d['E2']),
                "outer_quarter_Lambda_pi_fraction":float(np.sum(self.weight[outer]*q[outer,:,1]**2)/d['Lambda_pi']),
                "outer_boundary_charged_reference_decay":float(math.exp(-math.sqrt(1-om*om)*self.radius)),
                "scope":"Tail fractions and domain comparison are empirical diagnostics, not rigorous exterior bounds."}
        # Directional derivative and Legendre identities use the same converged
        # consumer and independent scalar finite differences.
        rng = np.random.default_rng(271)
        direction = rng.normal(size=self.size)
        direction /= np.linalg.norm(direction)
        h = 2.e-5
        fd = (self.evaluate(x+h*direction,om,False)[0]-self.evaluate(x-h*direction,om,False)[0])/(2*h)
        deriv = float(g@direction)
        return dict(baryon_quadrupole= float(deformation),
                    baryon_rms=float(math.sqrt(np.sum(density*rr)/d['B'])),
                    F_angular_rms_relative=float(fm),orientation_angular_rms=float(gm),
                    log_shape_angular_norm=float(angular_variance),tail=tail,
                    common_amplitude_chart_sensitivity_error=float(common_sensitivity_error),
                    gradient_directional_absolute_error=float(abs(fd-deriv)),
                    pointwise_unit_error=float(np.max(abs(np.sum(q*q,axis=-1)-1))))

    def stability(self,x,om):
        """Full retained even axial shape Hessian, with both vector Schurs."""
        start = time.perf_counter()
        jac,_,_ = self.linearized_fields(x,om)
        metric = jac.T@(np.repeat(self.weight.ravel(),3)[:,None]*jac)
        # A central derivative of the analytic first variation, not finite
        # differences of subtractive total energies.
        h, control_h = 1.e-4, 1.e-3
        hes = np.empty((self.size,self.size))
        control = np.empty_like(hes)
        wrong = np.empty_like(hes)
        for j in range(self.size):
            xp,xm = x.copy(),x.copy()
            xp[j] += h; xm[j] -= h
            gp = self.evaluate(xp,om)[1]; gm = self.evaluate(xm,om)[1]
            hes[:,j] = (gp-gm)/(2*h)
            # Expose the wrong electric Schur sign on this same background.
            wp = self.evaluate(xp,om,electric_sign=-1)[1]
            wm = self.evaluate(xm,om,electric_sign=-1)[1]
            wrong[:,j] = (wp-wm)/(2*h)
            xp[j] = x[j]+control_h
            xm[j] = x[j]-control_h
            control[:,j] = (self.evaluate(xp,om)[1]-self.evaluate(xm,om)[1])/(2*control_h)
        scale = 1/np.sqrt(np.diag(metric))
        mass = metric*scale[:,None]*scale
        raw = hes*scale[:,None]*scale
        diagonal_symdef = float(np.linalg.norm(raw-raw.T,2))
        mass_chol = cholesky(mass,lower=True)
        def whiten(matrix):
            left = solve_triangular(mass_chol,matrix,lower=True)
            return solve_triangular(mass_chol,left.T,lower=True).T
        white = whiten(raw)
        control_white = whiten(control*scale[:,None]*scale)
        symdef = float(np.linalg.norm(white-white.T,2))
        step_change = float(np.linalg.norm(white-control_white,2))
        control_vals = eigh((control_white+control_white.T)/2,eigvals_only=True,
                            subset_by_index=[0,5])
        herm = (raw+raw.T)/2
        vals,vec = eigh(herm,mass,subset_by_index=[0,5])
        lm = min(eigh(mass,eigvals_only=True))
        # Fixed-spin correction is positive rank one and includes pion and
        # toroidal derivatives of the inertia, not a frozen inertia.
        lamg = (self.evaluate(x,om,rotation_weight=0.)[1]-self.evaluate(x,om)[1])*2/(om*om)
        lam = self.evaluate(x,om,False)[2]['Lambda']
        fixed = hes+om*om/lam*np.outer(lamg,lamg)
        fixedvals = eigh((fixed+fixed.T)/2*scale[:,None]*scale,mass,
                         eigvals_only=True,subset_by_index=[0,5])
        bad = (wrong+wrong.T)/2*scale[:,None]*scale
        wrongval = float(eigh(bad,mass,eigvals_only=True,subset_by_index=[0,0])[0])
        # Residual is in the normalized finite kinetic metric.
        residuals=[]
        for k in range(len(vals)):
            res = herm@vec[:,k]-vals[k]*mass@vec[:,k]
            residuals.append(float(math.sqrt(res@np.linalg.solve(mass,res))))
        return dict(shape_dimension=self.size,Omega=om,
                    fixed_Omega_lowest_metric_eigenvalues=vals.tolist(),
                    fixed_J_lowest_metric_eigenvalues=fixedvals.tolist(),
                    mass_scaled_min_eigenvalue=float(lm),
                    whitened_antisymmetry_norm=symdef,
                    diagonally_scaled_antisymmetry_norm=diagonal_symdef,
                    finite_difference_control_step=control_h,
                    control_whitened_antisymmetry_norm=float(np.linalg.norm(control_white-control_white.T,2)),
                    control_lowest_metric_eigenvalues=control_vals.tolist(),
                    whitened_step_operator_change=step_change,
                    empirical_curvature_margin=float(vals[0]-step_change-.5*symdef),
                    curvature_margin_scope="Empirical finite-difference/symmetry sensitivity, not a rigorous derivative-error enclosure.",
                    eigenpair_metric_residuals=residuals,
                    wrong_electric_Schur_lowest_eigenvalue=wrongval,
                    derivative_step=h,seconds=time.perf_counter()-start,
                    scope="Even reflection-symmetric equivariant axial amplitude/meridional shapes in the complete retained Galerkin space. Both vector fields respond; finite-Omega mixing is included. Positive augmented-energy criterion, not dynamical frequencies, all azimuthal sectors, continuum proof, or quantum stability.")

    def export(self,x,om,path):
        _,_,d = self.evaluate(x,om,False,detail=True)
        w,wr,wt = self.vector_solve(G*d['baryon'],self.electric,True)
        a,ar,at = self.vector_solve(G*self.rho*d['baryon'],self.toroidal,True)
        axis_mu = np.array([-1.,1.])
        coeff = x.reshape(self.shape)
        axis_val = np.zeros((2,len(self.r),2))
        axis_dr = np.zeros_like(axis_val)
        for k in range(len(self.ang)):
            axis_val += (coeff[:,k]@self.br[k].T)[:,:,None]
            axis_dr += (coeff[:,k]@self.dr[k].T)[:,:,None]
        kap = math.sqrt(1-om*om)
        axis_val[0] += ((1-kap)*self.r+np.log1p(kap*self.r)-np.log1p(self.r))[:,None]
        axis_dr[0] += (1-kap+kap/(1+kap*self.r)-1/(1+self.r))[:,None]
        aq,aqr,aqt = self.fields(axis_val,axis_dr,np.zeros_like(axis_val),axis_mu)
        ec = np.zeros((len(self.electric),self.rb.shape[1]))
        tc = np.zeros((len(self.toroidal),self.rb.shape[1]))
        axis_w = np.zeros((len(self.r),2))
        axis_wr = np.zeros_like(axis_w)
        axis_phit = np.zeros_like(axis_w)
        for j,(b,bd,y,yt,lu) in enumerate(self.electric):
            cf = lu.solve(b.T@np.sum(self.weight*G*d['baryon']*y,axis=1))
            offset = 0 if j==0 else 1
            ec[j,offset:-1] = cf
            ya = math.sqrt((4*j+1)/(4*math.pi))*Legendre.basis(2*j)(axis_mu)
            axis_w += (b@cf)[:,None]*ya
            axis_wr += (bd@cf)[:,None]*ya
        for j,(b,bd,y,yt,lu) in enumerate(self.toroidal):
            cf = lu.solve(b.T@np.sum(self.weight*G*self.rho*d['baryon']*y,axis=1))
            tc[j,1:-1] = om*cf
            l = 2*j+1
            yat = math.sqrt((2*l+1)/(4*math.pi*l*(l+1)))*axis_mu*Legendre.basis(l).deriv()(axis_mu)
            axis_phit += om*(b@cf)[:,None]*yat
        origin_mean = (2*coeff[0,0,0]+coeff[1,0,0])/3
        origin_slopes = -self.ref.sol(0.)[1]*np.exp(coeff[:,0,0]-2*origin_mean)
        conventions = dict(format="p271-axial-profile-v1",units="f_pi=m_pi=1; m_V=sqrt(3); g_omega=15",
            grid="Tensor r[:,None], mu[None,:]=cos(theta); ascending r and mu; open quadrature grid, no coordinate singularities.",
            pion="U=sigma+i tau dot (pi_rho*cos(phi-Omega*t),pi_rho*sin(phi-Omega*t),pi_z)",
            vector="omega_0 scalar; spatial omega=omega_phi e_phi; e_phi=(-sin(phi),cos(phi),0)",
            derivatives="_r at fixed theta; _theta at fixed r; d/dmu=-d/dtheta/sqrt(1-mu^2)",
            current="B0=pi_rho*det(q,q_r,q_theta)/(2*pi^2*r^2*sin(theta)); B_phi=Omega*r*sin(theta)*B0",
            boundaries="Origin sigma=-1,pion=0. Vacuum sigma=+1,pion=0. pi_rho and omega_phi vanish on axis; other fields even there. Interpolate within open grid; use these regular limits at axes/origin, matched massive tails outside R.")
        np.savez_compressed(path,r=self.r,mu=self.mu,radial_weights=self.wr,mu_weights=self.wmu,
            sigma=d['q'][...,0],pi_rho=d['q'][...,1],pi_z=d['q'][...,2],
            sigma_r=d['qr'][...,0],pi_rho_r=d['qr'][...,1],pi_z_r=d['qr'][...,2],
            sigma_theta=d['qt'][...,0],pi_rho_theta=d['qt'][...,1],pi_z_theta=d['qt'][...,2],
            omega0=w,omega0_r=wr,omega0_theta=wt,
            omega_phi=om*a,omega_phi_r=om*ar,omega_phi_theta=om*at,
            B0=d['baryon'],Omega=om,J=d['J'],E=d['E'],
            axis_mu=axis_mu,axis_q=aq,axis_q_r=aqr,axis_q_theta=aqt,
            axis_omega0=axis_w,axis_omega0_r=axis_wr,axis_omega_phi_theta=axis_phit,
            origin_q=np.array([-1.,0.,0.]),origin_pion_cartesian_slopes=origin_slopes,
            origin_omega0=ec[0,0]/math.sqrt(4*math.pi),
            spline_knots=self.knots,shape_coefficients=coeff,
            reference_spline_x=self.ref.sol.x,reference_spline_c=self.ref.sol.c,
            electric_radial_coefficients=ec,toroidal_radial_coefficients=tc,
            conventions_json=json.dumps(conventions))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-profile',type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    solver = Axial()
    x = np.zeros(solver.size)
    family,states = [],[]
    for om in (0.,.45,.70,.85,.92,.97,.99,.997):
        x,rec = solver.solve(om,x)
        family.append(rec); states.append(x.copy())
        if rec['J'] >= TARGETS[1]+.025:
            break
    proxies=[]
    for target in TARGETS:
        indices=[i for i,row in enumerate(family) if row['J']>=target]
        if not indices:
            continue
        i=indices[0]
        lo,hi=family[i-1]['Omega'],family[i]['Omega']
        guess=states[i].copy()
        cache={lo:(states[i-1],family[i-1]),hi:(states[i],family[i])}
        def spin(om):
            nonlocal guess
            if om in cache:
                return cache[om][1]['J']-target
            guess,rec=solver.solve(om,guess)
            cache[om]=(guess.copy(),rec)
            return rec['J']-target
        root=root_scalar(spin,bracket=(lo,hi),xtol=1.e-7)
        xj,rec=cache[root.root]
        rec['target_spin_norm']=target
        rec['s']=target*target
        rec['diagnostics']=solver.diagnostics(xj,root.root)
        proxies.append(rec)
        if target==TARGETS[1]:
            xhigh,ohigh=xj,root.root
    result=dict(model="Adkins-Nappi B=1, f_pi=m_pi=1,m_V=sqrt(3),g_omega=15",
                interpretation="Classical axial relative equilibria and E(s) proxies, not quantized poles or a lifetime.",
                discretization=solver.spec,family=family,spin_proxies=proxies)
    if len(proxies)==2:
        result['proxy_gap']=proxies[1]['E']-proxies[0]['E']
        result['threshold_margin']=1-result['proxy_gap']
        result['static_rigid_gap']=1.5/family[0]['Lambda']
        fine=Axial(intervals=46,degree=6,radius=24.,nang=28,vector_l=10)
        xf,rf=fine.solve(ohigh)
        # At the same Omega this directly measures branch/shape resolution;
        # Legendre cancellation also supplies a fixed-J energy comparison.
        fixed_spin_energy=rf['V']+TARGETS[1]**2/(2*rf['Lambda'])
        comparison=dict(discretization=fine.spec,high_point=rf,
                        fixed_J_trial_energy=fixed_spin_energy,
                        high_E_difference=rf['E']-proxies[1]['E'],
                        high_J_difference=rf['J']-proxies[1]['J'],
                        fixed_J_energy_difference=fixed_spin_energy-proxies[1]['E'],
                        diagnostics=fine.diagnostics(xf,ohigh))
        result['mesh_domain_comparison']=comparison
        result['stability']=solver.stability(xhigh,ohigh)
        if args.export_profile:
            solver.export(xhigh,ohigh,args.export_profile)
    result['seconds']=time.perf_counter()-start
    result['status']='PASS'
    assert len(proxies)==2, 'Upper spin not reached; branch endpoint requires explicit investigation.'
    assert abs(family[0]['E']-26.751675286)<3.e-5
    assert abs(family[0]['Lambda']-1.62083304)<3.e-5
    assert max(abs(row['B']-1) for row in family)<2.e-4
    assert max(row['diagnostics']['common_amplitude_chart_sensitivity_error'] for row in proxies)<2.e-12
    assert result['stability']['empirical_curvature_margin']>0
    assert result['stability']['wrong_electric_Schur_lowest_eigenvalue']<0
    assert result['proxy_gap']<1
    assert abs(result['mesh_domain_comparison']['fixed_J_energy_difference']) < .01
    Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k in ('proxy_gap','threshold_margin','seconds','status')},indent=2),flush=True)


if __name__=='__main__':
    main()
