"""Pure NumPy planar mechanics. Equations migrated from frozen p5_lab/rigid.Arm.
Nominal model is immutable. No engine, controller or parameter update is available here.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PlanarModel:
    lengths:tuple
    masses:tuple
    centers:tuple
    inertias:tuple
    damping:tuple
    g:float=9.81

    def __post_init__(self):
        groups=(self.lengths,self.masses,self.centers,self.inertias,self.damping)
        if not 1<=len(self.lengths)<=4 or any(len(x)!=len(self.lengths) for x in groups):
            raise ValueError("one to four planar joints")
        for field,x in zip(("lengths","masses","centers","inertias","damping"),groups):
            x=tuple(float(v) for v in x)
            if not np.isfinite(x).all() or any(v<0 for v in x):
                raise ValueError("invalid model coefficients")
            object.__setattr__(self,field,x)
        if min(*self.lengths,*self.masses,*self.inertias)<=0 or any(c>l for c,l in zip(self.centers,self.lengths)) or not np.isfinite(self.g) or self.g<=0:
            raise ValueError("nonphysical nominal model")

    @property
    def n(self):
        return len(self.lengths)

    @classmethod
    def nominal(cls,n,geometry=1.):
        if type(n) is not int or not 1<=n<=4 or not np.isfinite(geometry) or not .65<=geometry<=1.35:
            raise ValueError("nominal model range")
        l=np.array([.20,.16,.12,.10][:n])*geometry
        m=np.array([.24,.18,.12,.09][:n])
        return cls(tuple(l),tuple(m),tuple(l/2),tuple(m*l*l/12),tuple([.015,.012,.008,.006][:n]))

    def point(self,q,v,i,distance):
        theta=np.cumsum(q);omega=np.cumsum(v)
        l=np.array(self.lengths[:i+1]);l[-1]=distance
        e=np.column_stack((np.cos(theta[:i+1]),np.sin(theta[:i+1])))
        r=l[:,None]*e;t=np.column_stack((-r[:,1],r[:,0]))
        jac=np.zeros((2,self.n));jac[:,:i+1]=np.cumsum(t[::-1],axis=0)[::-1].T
        dv=np.zeros((2,self.n));dv[:,:i+1]=np.cumsum((-r*omega[:i+1,None])[::-1],axis=0)[::-1].T
        return r.sum(axis=0),jac,(-r*omega[:i+1,None]**2).sum(axis=0),dv

    def tip_jac(self,q):
        theta=np.cumsum(q)
        t=np.asarray(self.lengths)[:,None]*np.column_stack((-np.sin(theta),np.cos(theta)))
        return np.cumsum(t[::-1],axis=0)[::-1].T

    def terms(self,q,v):
        q=np.asarray(q);v=np.asarray(v)
        M=np.zeros((self.n,self.n));bias=np.zeros(self.n);grad=np.zeros(self.n);potential=0.
        for j,(m,c,I) in enumerate(zip(self.masses,self.centers,self.inertias)):
            pos,J,a0,dv=self.point(q,v,j,c);axis=np.arange(self.n)<=j
            M+=m*J.T@J+I*np.outer(axis,axis)
            gravity=m*self.g*J[1];bias+=m*J.T@a0+gravity
            grad+=m*dv.T@(J@v)-gravity;potential+=m*self.g*pos[1]
        return M,bias+np.asarray(self.damping)*v,grad,potential

    def payload_momentum(self,q,v):
        _,J,_,dv=self.point(q,v,self.n-1,self.lengths[-1])
        return J.T@(J@v),dv.T@(J@v)-self.g*J[1],J.T
