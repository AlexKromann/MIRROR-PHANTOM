"""Planar SI reference generalized to 1–4 serial links, no contact geometry.
Independent Cartesian Jacobian/momentum formulas and MuJoCo XML construction.
"""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

@dataclass(frozen=True)
class Arm:
    lengths: tuple
    masses: tuple
    centers: tuple
    inertias: tuple
    damping: tuple
    g: float = 9.81

    @property
    def n(self):
        return len(self.lengths)

    def point(self,q,v,i,distance):
        theta=np.cumsum(q); omega=np.cumsum(v)
        l=np.array(self.lengths[:i+1]); l[-1]=distance
        e=np.column_stack((np.cos(theta[:i+1]),np.sin(theta[:i+1])))
        r=l[:,None]*e
        t=np.column_stack((-r[:,1],r[:,0]))
        jac=np.zeros((2,self.n))
        jac[:,:i+1]=np.cumsum(t[::-1],axis=0)[::-1].T
        dv=np.zeros((2,self.n))
        dv[:,:i+1]=np.cumsum((-r*omega[:i+1,None])[::-1],axis=0)[::-1].T
        bias=(-r*omega[:i+1,None]**2).sum(axis=0)
        return r.sum(axis=0),jac,bias,dv

    def tip_jac(self,q):
        theta=np.cumsum(q)
        t=np.asarray(self.lengths)[:,None]*np.column_stack((-np.sin(theta),np.cos(theta)))
        return np.cumsum(t[::-1],axis=0)[::-1].T

    def terms(self,q,v):
        q=np.asarray(q);v=np.asarray(v)
        M=np.zeros((self.n,self.n));bias=np.zeros(self.n);grad=np.zeros(self.n);potential=0.
        for j,(m,l,I) in enumerate(zip(self.masses,self.centers,self.inertias)):
            pos,J,a0,dv=self.point(q,v,j,l)
            a=np.arange(self.n)<=j
            M+=m*J.T@J+I*np.outer(a,a)
            gravity=m*self.g*J[1]
            bias+=m*J.T@a0+gravity
            grad+=m*dv.T@(J@v)-gravity
            potential+=m*self.g*pos[1]
        return M,bias+np.asarray(self.damping)*v,grad,potential

    def inverse(self,q,v,a):
        M,b,_,_=self.terms(q,v)
        return M@a+b

    def payload_momentum(self,q,v):
        _,J,_,dv=self.point(q,v,self.n-1,self.lengths[-1])
        p=J.T@(J@v)
        grad=dv.T@(J@v)-self.g*J[1]
        return p,grad,J.T

    def payload_inverse(self,q,v,a):
        _,J,a0,_=self.point(q,v,self.n-1,self.lengths[-1])
        return J.T@(J@a+a0+[0,self.g])

def arm_for(n,geometry=1.,mass_scale=1.,damping_scale=1.,payload=0.,center_scale=1.,inertia_scale=1.):
    lengths=np.array([.20,.16,.12,.10][:n])*geometry
    masses=np.array([.24,.18,.12,.09][:n])*mass_scale
    centers=lengths/2*center_scale
    inertias=masses*lengths**2/12*inertia_scale
    if payload:
        m,c,j=masses[-1],centers[-1],inertias[-1]
        total=m+payload; center=(m*c+payload*lengths[-1])/total
        inertias[-1]=j+m*(c-center)**2+payload*(lengths[-1]-center)**2
        masses[-1]=total;centers[-1]=center
    damping=np.array([.015,.012,.008,.006][:n])*damping_scale
    return Arm(tuple(lengths),tuple(masses),tuple(centers),tuple(inertias),tuple(damping))

def model_for(arm,dt,rotor_inertia=0.):
    root=ET.Element("mujoco",model=f"phase5a_{arm.n}R")
    ET.SubElement(root,"compiler",angle="radian",inertiafromgeom="false")
    opt=ET.SubElement(root,"option",gravity=f"0 {-arm.g} 0",timestep=str(dt),integrator="RK4")
    ET.SubElement(opt,"flag",energy="enable")
    parent=ET.SubElement(root,"worldbody")
    for i,(l,m,c,I,b) in enumerate(zip(arm.lengths,arm.masses,arm.centers,arm.inertias,arm.damping)):
        parent=ET.SubElement(parent,"body",name=f"link{i}",pos=f"{0 if i==0 else arm.lengths[i-1]} 0 0")
        ET.SubElement(parent,"inertial",pos=f"{c} 0 0",mass=str(m),diaginertia=f"{.5*I} {.75*I} {I}")
        ET.SubElement(parent,"joint",name=f"joint{i}",type="hinge",axis="0 0 1",damping=str(b),armature=str(rotor_inertia),limited="false")
        ET.SubElement(parent,"geom",type="capsule",fromto=f"0 0 0 {l} 0 0",size=".012",contype="0",conaffinity="0")
        ET.SubElement(parent,"site",name=f"tip{i}",pos=f"{l} 0 0",size=".005")
    act=ET.SubElement(root,"actuator")
    for i in range(arm.n):
        ET.SubElement(act,"motor",name=f"drive{i}",joint=f"joint{i}",gear="1",ctrllimited="false",forcelimited="false")
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))

