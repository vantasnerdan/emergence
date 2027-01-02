# Exact SU(2) weights for the spin-projected rotor coupled to shape (SymPy, rational arithmetic).
import sympy as sp
from sympy.physics.quantum.spin import JzKet, Rotation
from sympy.physics.quantum.cg import CG
def spin_mats(j):
    d=int(2*j+1); m=[j-k for k in range(d)]
    Jp=sp.zeros(d,d)
    for a in range(d):
        for b in range(d):
            if m[a]==m[b]+1: Jp[a,b]=sp.sqrt(j*(j+1)-m[b]*(m[b]+1))
    Jm=Jp.T; Jx=(Jp+Jm)/2; Jy=(Jp-Jm)/(2*sp.I); Jz=sp.diag(*m)
    return [Jx,Jy,Jz]
def T(j):
    I=spin_mats(j); d=int(2*j+1); s=j*(j+1)
    return [[(I[a]*I[b]+I[b]*I[a])/2 - (sp.eye(d)*s/3 if a==b else sp.zeros(d,d)) for b in range(3)] for a in range(3)]
for j in (sp.Rational(1,2), sp.Rational(3,2), sp.Rational(5,2)):
    Tj=T(j); d=int(2*j+1)
    TT=sum((Tj[a][b]*Tj[a][b] for a in range(3) for b in range(3)), sp.zeros(d,d))
    TT=TT.applyfunc(sp.simplify)
    s=j*(j+1); formula=sp.Rational(2,3)*s**2-s/2
    print("I =",j," T:T =",TT[0,0],"scalar:",TT==TT[0,0]*sp.eye(d)," formula 2s^2/3 - s/2 =",formula," classical 2s^2/3 =",sp.Rational(2,3)*s**2, " ratio =", sp.nsimplify(TT[0,0]/(sp.Rational(2,3)*s**2)))
# Clifford structure at I = 3/2: (e:T)^2 = (3/2)(e:e) for any symmetric traceless e
j=sp.Rational(3,2); Tj=T(j)
e=sp.symbols('e11 e22 e12 e13 e23', real=True)
E=sp.Matrix([[e[0],e[2],e[3]],[e[2],e[1],e[4]],[e[3],e[4],-e[0]-e[1]]])
M=sum((E[a,b]*Tj[a][b] for a in range(3) for b in range(3)), sp.zeros(4,4))
ee=sum(E[a,b]**2 for a in range(3) for b in range(3))
print("I=3/2: (e:T)^2 - (3/2)(e:e) =", (M*M-sp.Rational(3,2)*ee*sp.eye(4)).applyfunc(sp.expand)==sp.zeros(4,4))
# Transition weights: <I'=1/2,i3;J'=1/2,m'| D^1_{a b} |I=3/2,i3;J=3/2,m>, squared, via Wigner-Eckart on SU(2)xSU(2)
def w(i3,a,m,b,mp):
    I,Ip=sp.Rational(3,2),sp.Rational(1,2)
    return sp.Rational(2*I+1,2*Ip+1)*CG(I,i3,1,a,Ip,i3+a).doit()**2*CG(I,m,1,b,Ip,mp).doit()**2
h=sp.Rational(1,2)
print("P268 check |<1/2|D_00|3/2>|^2 =", w(h,0,h,0,h), " (sqrt2/3)^2 =", sp.Rational(2,9))
for i3 in (sp.Rational(3,2),h,-h,-sp.Rational(3,2)):
    tot=sum(w(i3,0,m,b,m+b) for m in (h,) for b in (-1,0,1) if abs(m+b)<=h)
    print("I_n =",i3," sum over spherical component b and final spin of |D_{n b}|^2 (initial m=1/2) =",tot)
for m in (sp.Rational(3,2),h,-h,-sp.Rational(3,2)):
    print("  initial J_z =",m," bright (I_n=1/2) weight =", sum(w(h,0,m,b,m+b) for b in (-1,0,1) if abs(m+b)<=h))
# Rotor recoupling weights for the pion tail (section 3): w_RK = (2R+1)(2K+1) {I 1 R; l I K}^2
from sympy.physics.wigner import wigner_6j
def recoupling(I, l, K):
    out = []
    for R in (I - 1, I, I + 1):
        if R < 0:
            continue
        try:
            v = (2*R + 1)*(2*K + 1)*wigner_6j(I, 1, R, l, I, K)**2
        except ValueError:
            v = 0
        out.append(sp.nsimplify(v))
    return out
th = sp.Rational(3, 2)
expected = {(h, 1, 0): [sp.Rational(1, 3), sp.Rational(2, 3)], (h, 1, 2): [0, 0],
            (th, 1, 0): [sp.Rational(1, 6), sp.Rational(1, 3), sp.Rational(1, 2)],
            (th, 1, 2): [sp.Rational(5, 12), sp.Rational(8, 15), sp.Rational(1, 20)],
            (th, 3, 2): [0, sp.Rational(1, 5), sp.Rational(4, 5)]}
for key, val in expected.items():
    got = recoupling(*key)
    print("recoupling I, l, K =", key, got, "ok" if got == val else "MISMATCH")
    assert got == val
