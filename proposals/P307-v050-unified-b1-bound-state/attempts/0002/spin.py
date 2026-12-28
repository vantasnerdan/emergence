"""Exact two-flavor reduction of the SU(6) symmetric three-quark multiplet."""
import os
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from functools import lru_cache
from itertools import product

import sympy as sp

I, sq = sp.I, sp.sqrt
eps = sp.LeviCivita
axes = range(3)
z = 2
occ = [t for t in product(range(4),repeat=4) if sum(t)==3]
n = len(occ)
Id = sp.eye(n)
zero = sp.zeros(n)
s = [sp.Matrix([[0,1],[1,0]]),sp.Matrix([[0,-I],[I,0]]),sp.diag(1,-1)]


def op(tau,sigma):
    """Second quantization, sites (u up,u down,d up,d down)."""
    m = sp.kronecker_product(tau,sigma)
    out = sp.zeros(n)
    for j,t in enumerate(occ):
        for b,a in product(range(4),repeat=2):
            if t[b] and m[a,b]:
                f = list(t)
                f[b] -= 1
                f[a] += 1
                out[occ.index(tuple(f)),j] += m[a,b]*sq(t[b]*f[a])
    return out


T = [op(p,sp.eye(2)) for p in s]
S = [op(sp.eye(2),p) for p in s]
G = [[op(s[a],s[i]) for a in axes] for i in axes]
D = (sum((p*p for p in S),zero)-3*Id)/12
N = Id-D
J = [sp.Matrix(3,3,lambda i,j:-I*eps(l,i,j)) for l in axes]
Q = (Id+T[z])/2
Q2 = (5*Id+T[z])/6
M = [S[i]/6+G[i][z]/2 for i in axes]
color = sum((S[i]*G[i][z] for i in axes),zero)-3*T[z]
pair = (Q*Q-Q2)/2
pair_spin = (sum((m*m for m in M),zero)-3*Q2)/2
p = (sq(2)*Id[:,occ.index((2,0,0,1))]-Id[:,occ.index((1,1,1,0))])/sq(3)
neutron = (T[0]-I*T[1])*p/2


def cloud(u):
    result = []
    strength = []
    for P in (N,D):
        a = [[P*G[i][b]*u for b in axes] for i in axes]
        v = sum(b.dot(b,hermitian=True) for row in a for b in row)/3
        strength.append(v)
        result.append([[b/sq(v) for b in row] for row in a])
    return strength,result


def dot(a,b):
    return a.dot(b,hermitian=True)


def core(a,b,X):
    return sum(dot(a[i][j],X*b[i][j]) for i,j in product(axes,repeat=2))/3


def pion(a,b,X,qq=Id):
    return sum(X[j,k]*dot(a[i][j],qq*b[i][k])
               for i,j,k in product(axes,repeat=3) if X[j,k])/3


def longitudinal(a,b):
    # < n_i n_j n_k n_z > gives the following three contractions.
    return (3*core(a,b,G[z][z]) + sum(
        dot(a[i][j],G[i][z]*b[z][j])+dot(a[z][j],G[i][z]*b[i][j])
        for i,j in product(axes,repeat=2)))/15



def tensor(a,b,op):
    # Average n_i n_j n_k n_l on the sphere. op's indices needn't be symmetrized.
    trace = sum((op[i][i] for i in axes),zero)
    return (3*core(a,b,trace)+sum(
        dot(a[i][k],(op[i][j]+op[j][i])*b[j][k])
        for i,j,k in product(axes,repeat=3)))/15


def vertex(u,a,order):
    def struck(i,j):
        return int(j==z)*S[i]+order*I*sum((eps(j,z,k)*G[i][k] for k in axes),zero)
    return sum(dot(a[i][j],struck(i,j)*u) for i,j in product(axes,repeat=2))/3


def magnetic(a,b):
    # n' = e_i, n = e_j. Average over the six ordered perpendicular pairs.
    return I*sum(J[z][r,s]*eps(l,i,j)*dot(a[i][r],M[l]*b[j][s])
                 for i,j,l,r,s in product(axes,repeat=5)
                 if J[z][r,s] and eps(l,i,j))/6


def exact():
    v,a = cloud(p)
    w,b = cloud(neutron)
    assert v == w
    def matrix(fn,mirror=False):
        return [[fn(b[i],b[j])-fn(a[i],a[j]) if mirror else fn(a[i],a[j])
                 for j in (0,1)] for i in (0,1)]
    def total(X):
        return lambda u,v:core(u,v,X)
    pairs = (sum((m*m for m in S),zero)-9*Id)/2
    def dyad(fn):
        A = [[fn(i,j,int(i==j)) for j in axes] for i in axes]
        return lambda a,b:tensor(a,b,A)
    out = dict(vertex2=v,tau3=[core(u,u,T[z]) for u in a],
               pi3=[pion(u,u,J[z]) for u in a],
               offdiag=[dot(u[z][z],p)/3 for u in a],
               vertex_in=[vertex(p,u,1) for u in a],
               vertex_out=[vertex(p,u,-1) for u in a],
               spin=matrix(total(pairs)),
               oge_tau_spin=matrix(total(color)),
               oge_spec_spin=matrix(total(T[z]*pairs-color)),
               em_pair=matrix(total(pair),True),
               em_spin=matrix(total(pair_spin),True),
               axial=matrix(total(G[z][z])),
               longitudinal=matrix(longitudinal),
               longitudinal_spin=matrix(dyad(lambda i,j,d:(S[i]*S[j]-3*d*Id)/2)),
               longitudinal_oge_tau_spin=matrix(dyad(
                   lambda i,j,d:S[i]*G[j][z]-d*T[z])),
               longitudinal_oge_spec_spin=matrix(dyad(
                   lambda i,j,d:T[z]*(S[i]*S[j]-3*d*Id)/2-S[i]*G[j][z]+d*T[z])),
               longitudinal_em_spin=matrix(dyad(
                   lambda i,j,d:(M[i]*M[j]-d*Q2)/2),True),
               charge_cross=matrix(lambda u,v:pion(u,v,J[z],Q),True),
               magnetic_cross=matrix(magnetic,True))
    out['vertex_spec'] = [sq(k)-x for k,x in zip(v,out['vertex_in'])]
    # Excited parent. Average over the four Delta++ spin projections.
    # The reduced operators are isoscalars after summing pion flavors.
    weights=[]
    parallels=[]
    spin_parallel=dyad(lambda i,j,d:(S[i]*S[j]-3*d*Id)/2)
    for i in range(4):
        parent=Id[:,occ.index((3-i,i,0,0))]
        assert D*parent==parent
        vd,channels=cloud(parent)
        weights.append(vd)
        parallels.append([spin_parallel(u,u) for u in channels])
    assert all(vd==weights[0] for vd in weights)
    assert all(t==parallels[0] for t in parallels)
    out['delta_vertex2']=[sum(x)/4 for x in zip(*weights)]
    out['delta_longitudinal_spin']=[sum(x)/4 for x in zip(*parallels)]
    assert 16*out['delta_vertex2'][0]==4*out['vertex2'][1]
    assert sum(out['delta_vertex2'])==11
    assert out['delta_longitudinal_spin']==[-1,sp.Rational(13,5)]
    return out


def convert(x):
    if isinstance(x,list):
        return [convert(y) for y in x]
    return float(x)


def exact_checks(out):
    v,a = cloud(p)
    _,b = cloud(neutron)
    assert D*D==D and D==(sum((t*t for t in T),zero)-3*Id)/12
    delta=(Id[:,occ.index((2,0,0,1))]+sq(2)*Id[:,occ.index((1,1,1,0))])/sq(3)
    assert D*delta==delta and N*p==p
    for u in (p,delta):
        assert dot(u,T[z]*u)==1 and dot(u,color*u)==2
    for prefix in ('','longitudinal_'):
        assert sp.Matrix(out[prefix+'em_spin'])==-sp.Matrix(out[prefix+'oge_tau_spin'])/6
        assert (sp.Matrix(out[prefix+'oge_spec_spin'])+sp.Matrix(out[prefix+'oge_tau_spin'])
                ==sp.diag(*out['tau3'])*sp.Matrix(out[prefix+'spin']))
    assert T[z]*p==p and T[z]*neutron==-neutron
    assert v == [sp.Rational(25,3),sp.Rational(32,3)]
    assert sum(v)==sum(dot(p,G[i][j]**2*p) for i,j in product(axes,repeat=2))/3
    assert dot(p,color*p)==2 and dot(p,G[z][z]*p)==sp.Rational(5,3)
    assert dot(neutron,pair_spin*neutron)-dot(p,pair_spin*p)==-sp.Rational(1,3)
    assert out["tau3"]==[-sp.Rational(1,3),sp.Rational(5,3)]
    plus = (T[0]+I*T[1])/2
    jp = J[0]+I*J[1]
    assert plus*neutron==p
    weak,charged = [],[]
    for k,(u,w) in enumerate(zip(a,b)):
        assert out['vertex_spec'][k]+out['vertex_out'][k]==sq(v[k])*out['tau3'][k]
        assert vertex(neutron,w,1)==-out['vertex_in'][k]
        assert vertex(neutron,w,-1)==-out['vertex_out'][k]
        assert core(w,w,T[z])==-out['tau3'][k]
        # Local Ward identities in every angular harmonic, not just means.
        for i,j in product(axes,repeat=2):
            def act(P,R,q):
                return P*q[i][j]+sum((R[j,r]*q[i][r] for r in axes),sp.zeros(n,1))
            assert act(plus,jp,w)==u[i][j]
            assert act(Q,J[z],u)==u[i][j]
            assert act(Q,J[z],w)==sp.zeros(n,1)
        weak.append(core(u,w,plus)+pion(u,w,jp))
        charged.append(pion(u,u,J[z]**2))
        assert charged[-1]==pion(w,w,J[z]**2)
        assert weak[-1]==core(u,u,Id)==core(w,w,Id)==1
        assert core(u,w,plus)!=1
    assert core(a[0],a[1],Id)==0 and core(a[0],b[1],plus)+pion(a[0],b[1],jp)==0
    # Contract arbitrary real amplitudes including the vertex-off point.
    c,x,y=sp.symbols('c x y',real=True)
    norm=c*c+x*x+y*y
    amp=c*c*dot(p,plus*neutron)+weak[0]*x*x+weak[1]*y*y
    assert (amp-norm).expand()==0
    bare = dot(p,G[z][z]*p)
    axial=c*c*bare+sum(i*j*out['axial'][r][t]
                       for r,i in enumerate((x,y)) for t,j in enumerate((x,y)))
    assert (axial/norm).subs({x:0,y:0})==bare
    return dict(charged_probabilities=convert(charged),weak=convert(weak),
                weak_without_pions=convert([core(u,w,plus) for u,w in zip(a,b)]),
                vertex_off_axial=float(bare),pion_mass_mirror_difference=0)


def direct_checks(out):
    """Independent ordered tensor product on 4^3 basis states."""
    import numpy as np
    from itertools import permutations
    pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    def at(i,m):
        a=[np.eye(4)]*3
        a[i]=m
        return np.kron(np.kron(*a[:2]),a[2])
    ta=np.array([[at(i,np.kron(u,np.eye(2))) for u in pauli] for i in axes])
    sig=np.array([[at(i,np.kron(np.eye(2),u)) for u in pauli] for i in axes])
    # Proton with two u and one d, one down spin. Symmetrize only the
    # flavor indices to obtain the Delta projector on this subspace.
    psi=np.zeros(64)
    delta=np.zeros((64,64))
    for j,bits in enumerate(product(range(2),repeat=6)):
        if sum(bits[::2])==sum(bits[1::2])==1:
            psi[j]=(2 if bits[::2]==bits[1::2] else -1)/np.sqrt(18)
        for perm in permutations(bits[::2]):
            q=sum((2*perm[i]+bits[2*i+1])*4**(2-i) for i in axes)
            delta[q,j]+=1/6
    q=ta[:,2]/2+np.eye(64)/6
    mu=sum(q[:,None]@sig)
    j3=pauli[1]
    qp=np.zeros((3,3),complex)
    qp[:2,:2]=j3
    err=[]
    def check(actual,expected):
        err.append(float(np.max(abs(np.array(actual)-np.asarray(expected)))))
    def clouds(u):
        v=sum(sig[:,:,None]@ta[:,None])@u
        r=v@delta
        wf=np.array([v-r,r])
        strengths=(abs(wf)**2).sum(axis=(1,2,3))/3
        check(strengths,out['vertex2'])
        return wf/np.sqrt(strengths[:,None,None,None])
    U=clouds(psi)
    V=clouds(sum(ta[:,0]-1j*ta[:,1])@psi/2)
    def direct(n,w):
        return np.einsum('i,biad->bad',n,w)
    def insert(left,m,right):
        return left.conj().reshape(2,-1)@(right@m.T).reshape(2,-1).T
    # Average a non-collinear pair over proper cube rotations. The two
    # factors and their vector product transform as a rank-three tensor.
    def kernels(a,b):
        op=1j*np.einsum('i,ijk->jk',np.cross(a,b),mu)
        def mirror(w):
            L=direct(a,w)
            R=qp@direct(b,w)
            return np.array([insert(L,sum(q),R),insert(L,op,R)])
        return mirror(V)-mirror(U)
    x=np.array([2.,-1.,3.])/np.sqrt(14)
    for y in (x,np.array([3.,1.,-2.])/np.sqrt(14),np.array([-2.,3.,6.])/7):
        matrices=[]
        for p1 in permutations(axes):
            for signs in product([-1,1],repeat=3):
                rot=np.eye(3)[list(p1)]*signs
                if np.linalg.det(rot)>0:
                    matrices.append(kernels(rot@x,rot@y))
        expected=[(x@y)*np.array(out['charge_cross']),
                  (1-(x@y)**2)*np.array(out['magnetic_cross'])]
        check(np.mean(matrices,axis=0),expected)
    # Integrate ordered, distinct quark pairs without total-operator identities.
    def projection(n):
        r=direct(n,U)
        l=direct(n,V)
        spins=np.einsum('i,kijh->kjh',n,sig)
        og=0
        em=0
        for i,j in ((0,1),(1,2),(0,2)):
            prod=spins[i]@spins[j]
            og=og+(ta[i,2]+ta[j,2])@prod
            em=em+q[i]@q[j]@prod
        return np.array([insert(r,n[2]*sum(spins@ta[:,2]),r),
                         insert(r,og,r),insert(l,em,l)-insert(r,em,r)])
    x,w=np.polynomial.legendre.leggauss(4)
    avg=sum(weight/16*projection([np.sqrt(1-c*c)*np.cos(t),np.sqrt(1-c*c)*np.sin(t),c])
            for t in np.arange(8)*np.pi/4 for c,weight in zip(x,w))
    check(avg,[out['longitudinal'],out['longitudinal_oge_tau_spin'],
               out['longitudinal_em_spin']])
    assert max(err)<2.e-13,err
    return max(err)


@lru_cache(None)
def evaluate():
    symbolic=exact()
    out={k:convert(v) for k,v in symbolic.items()}
    out['controls']=exact_checks(symbolic)
    out['controls']['ordered_basis_max_error']=direct_checks(out)
    return out


@lru_cache(None)
def flavor():
    """Resolve the proton's two pion channels by core and pair up counts."""
    v,a = cloud(p)
    counts = range(4)
    bit = range(2)
    project = [sp.diag(*[int(t[0]+t[1]==r) for t in occ]) for r in counts]
    number = [(3*Id+sgn*T[z])/2 for sgn in (-1,1)]
    spin = [[(S[i]+sgn*G[i][z])/2 for i in axes] for sgn in (-1,1)]
    def dyad(t,i,j):
        if t==1:
            return spin[1][i]*spin[0][j]
        f=t//2
        return (spin[f][i]*spin[f][j]-int(i==j)*number[f])/2
    tensors = [[[dyad(t,i,j) for j in axes] for i in axes] for t in axes]
    trace = [sum((B[i][i] for i in axes),zero) for B in tensors]
    def matrix(fn):
        return [[fn(left,right) for right in a] for left in a]
    def block(P,fn):
        aa = [[[P*x for x in row] for row in u] for u in a]
        return [[[fn(l,r,t) for r in aa] for l in aa] for t in axes]
    fl = [sp.diag(0,1),sp.diag(1,0)]
    def amplitude(out,inc):
        return [[op(fl[out]*s[b]*fl[inc],s[i])*p for b in axes] for i in axes]
    V = [[amplitude(out,inc) for inc in bit] for out in bit]
    prob,pairs,long,vertex = [],[],[],[]
    for r,P in enumerate(project):
        prob.append(matrix(lambda l,h:core(l,h,P)))
        fn=lambda l,h,t:core(l,h,trace[t])
        pairs.append(block(P,fn))
        fn=lambda l,h,t:tensor(l,h,tensors[t])
        long.append(block(P,fn))
        vertex.append([[[core(l,V[o][i],P) for l in a] for i in bit] for o in bit])
    # Reconstruct the one-body vertices, pair and spectator source insertions.
    assert sum(map(sp.Matrix,prob),sp.zeros(2))==sp.eye(2)
    ref=exact()
    for B in bit:
        for r in counts:
            assert sum(vertex[r][o][i][B] for o,i in product(bit,repeat=2))==sq(v[B])*prob[r][B][B]
            for o,i in product(bit,repeat=2):
                if r!=2+o-i:
                    assert vertex[r][o][i][B]==0
        for field,value in [('vertex_in',lambda o,i:2*i-1),
                            ('vertex_out',lambda o,i:2*o-1),
                            ('vertex_spec',lambda o,i:2-2*i)]:
            assert sum(value(o,i)*vertex[r][o][i][B]
                       for r,o,i in product(counts,bit,bit))==ref[field][B]
    for prefix,arr in [('',pairs),('longitudinal_',long)]:
        for field,value in [('spin',lambda r,t:1),
                            ('oge_tau_spin',lambda r,t:2*t-2),
                            ('oge_spec_spin',lambda r,t:2*(r-t)-1)]:
            assert sum((value(r,t)*sp.Matrix(arr[r][t])
                        for r,t in product(counts,axes)),sp.zeros(2))==sp.Matrix(ref[prefix+field])
    return dict(prob=convert(prob),spin=convert(pairs),long=convert(long),vertex=convert(vertex))
