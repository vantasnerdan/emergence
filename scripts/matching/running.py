"""G3. MSbar running: beta to four loops, decoupling to three loops at mu = m_h(m_h). a = alpha_s/pi, da/dln mu^2 = -a^2 sum b_i a^i."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.integrate import quad
z3,z4=1.2020569031595942,np.pi**4/90; z2=np.pi**2/6; ln2=np.log(2)
def beta(n): return np.array([(11-2*n/3)/4,(102-38*n/3)/16,(2857/2-5033*n/18+325*n*n/54)/64,(149753/6+3564*z3-(1078361/162+6508/27*z3)*n+(50065/162+6472/81*z3)*n*n+1093/729*n**3)/256])
def run(a,m0,m1,n,loops=4):
    b=beta(n)[:loops]; s=solve_ivp(lambda t,y:-y*y*np.polyval(b[::-1],y),(np.log(m0**2),np.log(m1**2)),[a],method="DOP853",rtol=1e-12,atol=1e-14); return s.y[0,-1]
def down(a,nl,mu_over_m=1.,loops=4):
    """alpha^(nl) from alpha^(nl+1) at mu, MSbar mass m(mu) (Chetyrkin, Kniehl, Steinhauser hep-ph/9708255, eq. 20). l = ln mu^2/m(mu)^2."""
    l=2*np.log(mu_over_m); c1=-l/6; c2=11/72-11*l/24+l*l/36
    c3=564731/124416-82043/27648*z3-955*l/576+53*l*l/576-l**3/216+nl*(-2633/31104+67*l/576-l*l/36)
    return a*(1+sum(c*a**(i+1) for i,c in enumerate([c1,c2,c3][:loops-1])))
def lam(a,mu,n,loops=4):
    """Lambda_MSbar, exact definition: ln(mu^2/L^2) = int, constant fixed by the b1 convention ln(b0)."""
    b=beta(n)[:loops]; b0=b[0]; c=np.r_[b[1:]/b0,np.zeros(4-loops)]        # 1/(x^2 P) - 1/x^2 + c1/x, with the poles cancelled by hand
    f=lambda x:(c[0]*(c[0]+c[1]*x+c[2]*x*x)-c[1]-c[2]*x)/(1+c[0]*x+c[1]*x*x+c[2]*x**3)
    return mu*np.exp(-(1/a+c[0]*np.log(b0*a)-quad(f,0,a,epsrel=1e-12)[0])/(2*b0)) if loops>1 else mu*np.exp(-1/(2*b0*a))
def model(as_mz=.1180,mb=4.18,mc=1.273,loops=4,kb=1.,kc=1.):
    """kb, kc: matching scale over mass; the mass is run to the matching scale at one loop order lower."""
    gm=lambda n:np.array([1,(202/3-20*n/9)/16,(1249+(-2216/27-160*z3/3)*n-140*n*n/81)/64])
    def mrun(m,a0,m0,m1,n):
        g=gm(n)[:max(loops-1,1)]; b=beta(n)[:loops]; s=solve_ivp(lambda t,y:[-y[0]**2*np.polyval(b[::-1],y[0]),-y[1]*y[0]*np.polyval(g[::-1],y[0])],(np.log(m0**2),np.log(m1**2)),[a0,m],method="DOP853",rtol=1e-12,atol=1e-14); return s.y[1,-1]
    a5=as_mz/np.pi; ab=run(a5,91.1876,kb*mb,5,loops); m=mrun(mb,run(a5,91.1876,mb,5,loops),mb,kb*mb,5); a4=down(ab,4,kb*mb/m,loops)
    ac=run(a4,kb*mb,kc*mc,4,loops); m=mrun(mc,run(a4,kb*mb,mc,4,loops),mc,kc*mc,4); a3=down(ac,3,kc*mc/m,loops)
    return dict(as4_2=np.pi*run(a4,kb*mb,2.,4,loops),as3_2=np.pi*run(a3,kc*mc,2.,3,loops),L3=1e3*lam(a3,kc*mc,3,loops),L4=1e3*lam(a4,kb*mb,4,loops),L5=1e3*lam(a5,91.1876,5,loops))
