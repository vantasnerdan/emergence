import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.interpolate import CubicSpline
from p34 import solve_1d_static_bvp
import sys,time
pi=np.pi
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import eigsh, LinearOperator
S=.4*np.arcsinh(np.sqrt(1e5-1));charge=1.5
sg=np.linspace(-S,S,802); ap=np.cosh(1.25*(sg[1:]+sg[:-1]))**.8/(sg[1]-sg[0])**2
lam=eigh_tridiagonal(ap[:-1]+ap[1:],-ap[1:-1],select='i',select_range=(0,0),eigvals_only=True)[0]
sx=np.linspace(0,S,4001);V=np.trapezoid(np.cosh(2.5*sx)**(-.8),sx)
unit=775.26/np.sqrt(lam); f=92.4/unit; m=139.57/unit;kap=f*f*V/2; C=4*pi*kap

def grad1(n):return sp.diags([-np.ones(n),np.ones(n)],[0,1],(n,n+1)).tocsr()
def pinv(A):return splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True}).solve
class Slab:
 def __init__(self,n,p,R):
  self.n=n; self.p=p; self.R=R; self.h=h=R/n; self.d=d=2*S/p
  self.r=r=np.linspace(0,R,n+1); self.s=s=np.linspace(-S,S,p+1); self.x=x=r[:-1]+h/2; self.z=z=s[:-1]+d/2
  self.a2=np.cosh(2.5*z)**.8
  self.ws=ws=np.ones(p+1);ws[[0,-1]]=.5
  # electrostatic cell-centred finite volumes: regular at r=0; Dirichlet at S, -S and R.
  dr=grad1(n-1);ds=grad1(p-1)
  ar=(dr.T@sp.diags(r[1:-1]**2)@dr).tolil();ar[-1,-1]+=2*R**2
  az=(ds.T@sp.diags(np.cosh(2.5*s[1:-1])**.8)@ds).tolil();az[0,0]+=200;az[-1,-1]+=200
  self.G=pinv(C*(d/h*sp.kron(ar,sp.eye(p))+h/d*sp.kron(sp.diags(x*x),az)))
  self.Rw=C*d/h*ws[None,:]; self.Sw=C*h/d*self.a2[None,:];self.Aw=.5*C/(h*d)*x[:,None]**2*self.a2[None,:];self.Pw=.5*C*h*d/r[1:-1,None]**2*ws[None,:];self.Fw=4*pi*f*f*m*m*h*r[1:-1]**2
  self.ni=(n-1)*(p-1);self.na=n*(p-1)
  self.length=2*self.ni+self.na+n-1
 def pack(self,P,A,F):return np.concatenate((P[1:-1,1:-1].real.ravel(),P[1:-1,1:-1].imag.ravel(),A[:,1:-1].ravel(),F[1:-1]))
 def unpack(self,y):
  n,p,t=self.n,self.p,self.ni; F=np.r_[pi,y[-(n-1):],0.]; P=np.ones((n+1,p+1),complex); P[1:-1,1:-1]=(y[:t]+1j*y[t:2*t]).reshape(n-1,p-1);P[:,-1]=np.exp(2j*F)
  A=np.zeros((n,p+1));A[:,1:-1]=y[2*t:2*t+self.na].reshape(n,p-1);A[:,-1]=2*np.diff(F)
  return P,A,F
 def start(self,F0,scale=1):
  F=F0(np.minimum(self.r*f/scale,7)); F[0]=pi;F[-1]=0
  H=np.r_[0,np.cumsum(1/self.a2)];H/=H[-1]
  P=1+np.outer(np.exp(2j*F)-1,H);A=np.outer(2*np.diff(F),H)
  return self.pack(P,A,F)
 def evaluate(self,y,report=False):
  P,A,F=self.unpack(y); T=np.exp(-1j*A); B=T*P[1:]; e=P[:-1].conj()*B; es=P[:,:-1].conj()*P[:,1:];vr=e.imag+A;vs=es.imag
  Q=(np.diff(vs,axis=0)-np.diff(vr,axis=1))/(2*pi);w=self.G((charge*Q).ravel()).reshape(Q.shape)
  er=B-P[:-1];ez=np.diff(P,axis=1);ea=np.diff(A,axis=1);u=abs(P[1:-1])**2-1
  energies=[np.sum(self.Rw*abs(er)**2),np.sum(self.Sw*abs(ez)**2),np.sum(self.Aw*ea**2),np.sum(self.Pw*u**2), np.sum(self.Fw*(1-np.cos(F[1:-1]))),.5*charge*np.sum(w*Q)]
  if report:
   b=np.diff(-F+.5*np.sin(2*F))/pi
   print('M,MeV,B,rms(hol,inst) fm, parts',np.sum(energies)/f,np.sum(energies)*unit,Q.sum(),np.sqrt([np.sum(b*self.x**2),np.sum(Q*self.x[:,None]**2)])*197.32698/unit,np.round(energies,7),'peak cell,angles',abs(Q).max(),abs(er).max(),abs(ez).max(),abs(ea).max(),'Qneg',-Q.clip(max=0).sum(),flush=True)
  wr=np.zeros_like(A);wz=np.zeros_like(vs);pot=w*(charge/(2*pi));wr[:,:-1]+=pot;wr[:,1:]-=pot;wz[1:]+=pot;wz[:-1]-=pot
  dp=np.zeros_like(P);da=wr*(1-e.real)-2*self.Rw*e.imag;da[:,1:]+=2*self.Aw*ea;da[:,:-1]-=2*self.Aw*ea
  dp[:-1]+=-2*self.Rw*er-1j*wr*B;dp[1:]+=T.conj()*(2*self.Rw*er+1j*wr*P[:-1]);dp[:,:-1]+=-2*self.Sw*ez-1j*wz*P[:,1:];dp[:,1:]+=2*self.Sw*ez+1j*wz*P[:,:-1]
  dp[1:-1]+=4*self.Pw*u*P[1:-1]
  df=2*(P[:,-1].conj()*dp[:,-1]).imag;df[1:]+=2*da[:,-1];df[:-1]-=2*da[:,-1];df[1:-1]+=self.Fw*np.sin(F[1:-1])
  return sum(energies),self.pack(dp,da,df)
 def pre(self,y):
  # Approximate second variation of YM by Gauss-Newton about the current connection.
  P,A,F=self.unpack(y); n,p,t=self.n,self.p,self.ni; N=self.length
  def sparse(i,j,v,nrow):return sp.csr_matrix((np.asarray(v).ravel(),(i.ravel(),j.ravel())),(nrow,N))
  ip=np.arange(P.size).reshape(P.shape);ia=np.arange(A.size).reshape(A.shape);k=np.arange(t);b=np.arange(n-1)+N-n+1
  dp=sparse(ip[1:-1,1:-1],k,np.ones(t),P.size)+sparse(ip[1:-1,1:-1],k+t,1j*np.ones(t),P.size)+sparse(ip[1:-1,-1],b,2j*P[1:-1,-1],P.size)
  da=sparse(ia[:,1:-1],np.arange(self.na)+2*t,np.ones(self.na),A.size)+sparse(ia[:-1,-1],b,2*np.ones(n-1),A.size)+sparse(ia[1:,-1],b,-2*np.ones(n-1),A.size)
  T=np.exp(-1j*A);dr=sp.diags(T.ravel())@dp[ip[1:].ravel()]-dp[ip[:-1].ravel()]-sp.diags((1j*T*P[1:]).ravel())@da
  def gram(X,w):return (X.conj().T@sp.diags(np.broadcast_to(w,(X.shape[0]//w.shape[1],w.shape[1])).ravel())@X).real
  H=2*(gram(dr,self.Rw)+gram(dp[ip[:,1:].ravel()]-dp[ip[:,:-1].ravel()],self.Sw)+gram(da[ia[:,1:].ravel()]-da[ia[:,:-1].ravel()],self.Aw))
  H+=sp.diags(np.r_[np.full(N-n+1,1e-7),self.Fw+.001]);self.metric=H;return pinv(H)
 def modes(self,y):
  pre=self.pre(y);N=self.length
  def Hv(v):
   delta=2e-5/np.linalg.norm(v);return (self.evaluate(y+delta*v)[1]-self.evaluate(y-delta*v)[1])/(2*delta)
  w,q=eigsh(LinearOperator((N,N),matvec=Hv,dtype=float),M=self.metric,Minv=LinearOperator((N,N),matvec=pre,dtype=float),k=3,which='SA',tol=1e-5,ncv=20,v0=np.random.default_rng(5).normal(size=N))
  print('static mingen eig/residual',w,[np.linalg.norm(Hv(v)-a*(self.metric@v)) for a,v in zip(w,q.T)],flush=True)
 def minimize(self,y,niter):
  val,g=self.evaluate(y,True);m=[]
  for i in range(niter):
   if i in [0,60,200]:pr=self.pre(y);m=[]
   q=g.copy();al=[]
   for a,b,c in reversed(m):
    l=a@q/c;al.append(l);q-=l*b
   p=pr(q)
   for (a,b,c),l in zip(m,reversed(al)):p+=a*(l-b@p/c)
   slope=g@p
   if i%50==0:print(i,val,max(abs(g)),slope,flush=True)
   if slope<1e-14:break
   fac=1.
   while fac>1e-10:
    dx=-p*fac;new,g1=self.evaluate(y+dx)
    if new<=val-.0001*slope*fac:break
    fac*=.5
   if fac<=1e-10:break
   dg=g1-g;v=dx@dg
   if v>1e-16:m=(m+[(dx,dg,v)])[-12:]
   y+=dx;val=new;g=g1
  print('end',i,val,np.max(abs(g)),slope,flush=True);self.evaluate(y,True);return y
if __name__=='__main__':
 n,p,R,it=map(int,sys.argv[1:5]);a=Slab(n,p,R);F,_,_=solve_1d_static_bvp();x=a.start(F,float(sys.argv[5]) if len(sys.argv)>5 else 1.)
 t=np.random.default_rng(4).normal(size=x.size);t/=np.linalg.norm(t);d=1e-5
 print('gradient',a.evaluate(x)[1]@t,(a.evaluate(x+d*t)[0]-a.evaluate(x-d*t)[0])/(2*d),flush=True)
 print('calibration',S,lam,V,f,kap,unit,flush=True)
 x=a.minimize(x,it);np.savez('slab%d_%d.npz'%(n,p),x=x);a.modes(x)
