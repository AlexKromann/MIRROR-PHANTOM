"""Conditional set-valued torque. All inputs are admitted packet measurements."""
from dataclasses import dataclass
import numpy as np
from src.p5h_lab.protocol import P
C=P['detection']

@dataclass(frozen=True)
class Box:
    lo:np.ndarray
    hi:np.ndarray
    def __post_init__(self):
        if self.lo.shape!=self.hi.shape or not np.isfinite(self.lo).all() or not np.isfinite(self.hi).all() or np.any(self.lo>self.hi):
            raise ValueError('invalid closed box')
    @property
    def mid(self):return (self.lo+self.hi)*.5
    @property
    def rad(self):return (self.hi-self.lo)*.5
    def intersect(self,other):
        lo=np.maximum(self.lo,other.lo);hi=np.minimum(self.hi,other.hi)
        return None if np.any(lo>hi) else Box(lo,hi)
    def expand(self,delta):return Box(self.lo-delta,self.hi+delta)
    def difference(self,other):return Box(self.lo-other.hi,self.hi-other.lo)
    def image(self,A,uncertainty=0.):
        c=A@self.mid;r=np.abs(A)@self.rad+uncertainty
        return Box(np.nextafter(c-r,-np.inf),np.nextafter(c+r,np.inf))
    def contains(self,x,eps=1e-10):
        return bool(np.all(x>=self.lo-eps) and np.all(x<=self.hi+eps))
    def norm_bounds(self):
        return float(np.max(np.maximum.reduce([self.lo,-self.hi,np.zeros_like(self.lo)]))),float(np.max(np.maximum(abs(self.lo),abs(self.hi))))
    def error_bounds(self,r):
        return self.difference(Box(np.asarray(r),np.asarray(r))).norm_bounds()
    def as_list(self):return [self.lo.tolist(),self.hi.tolist()]

def symmetric(radius,n=2):
    arr=np.broadcast_to(radius,(n,)).copy();return Box(-arr,arr)

def measurement_box(point):
    """Exact common-offset observation intersection for independent bounded per-device error.
    Skew is accounted for using a declared force slew limit.
    """
    eps=C['force_error_N']+C['clock_skew_s']*C['force_slew_N_s']
    if 'force' not in point or 'witness' not in point:return None
    a=np.asarray(point['force']);b=np.asarray(point['witness'])
    return Box(a-eps,a+eps).intersect(Box(b-eps,b+eps))

def jacobian_torque(arm,q,force):
    """Outer enclosure including raw encoder and clock bounds, known link lengths.
    Each sine/cosine component is 1-Lipschitz in cumulative angle.
    """
    raw_q=np.asarray(q);angle=C['angle_error_rad']+C['clock_skew_s']*C['joint_speed_rad_s']
    lengths=np.asarray(arm.lengths);coeff=np.cumsum((lengths*angle*np.arange(1,arm.n+1))[::-1])[::-1]
    force_abs=np.maximum(abs(force.lo),abs(force.hi))
    return force.image(arm.tip_jac(raw_q).T,coeff*np.sum(force_abs))

def protection_state(torque,r,Dmin=None,E=None):
    """Observable all-world certificate, and conservative exclusion from outer torque box.
    possible indicates the outer enclosure admits a premise world, not actual feasibility.
    """
    Dmin=C['Dmin_Nm'] if Dmin is None else Dmin;E=C['E_Nm'] if E is None else E
    low,high=torque.norm_bounds();err_low,err_high=torque.error_bounds(r)
    remainder=torque.intersect(Box(r-E,r+E))
    possible=remainder is not None and remainder.norm_bounds()[1]>=Dmin
    certain=low>=Dmin and err_high<=E
    return dict(low=low,high=high,error_low=err_low,error_high=err_high,certain=bool(certain),possible=bool(possible),
                budget=low-err_high-C['threshold_floor_Nm']-C['delta_Nm'])

class Anchor:
    """Conditional prior: supplied force-free interval during calibration window.
    Uses past points only and expands by declared bounded bias drift.
    No evidence from these measurements alone proves the force-free premise.
    """
    def __init__(self):
        self.bias=None;self.samples=0;self.failed=False;self.first=None;self.first_t=None
    def add(self,t,x):
        if x is None:return
        if self.first is None:self.first=x;self.first_t=t
        end=C['anchor_end_s']
        if t>end or self.failed:return
        allowed=x.expand(C['anchor_force_bound_N']+C['anchor_bias_drift_N_s']*(end-t))
        prior=symmetric(C['common_bias_N'])
        self.bias=prior.intersect(allowed) if self.bias is None else self.bias.intersect(allowed)
        self.samples+=1
        if self.bias is None:self.failed=True
    def bias_at(self,t):
        if self.bias is None or self.failed or t<C['anchor_end_s']:return None
        return self.bias.expand(C['anchor_bias_drift_N_s']*(t-C['anchor_end_s'])).intersect(symmetric(C['common_bias_N']))
    def change_at(self,t,x):
        if self.first is None or x is None:return None
        return x.difference(self.first).expand(C['anchor_bias_drift_N_s']*max(0.,t-self.first_t))

def force_for(x,tier,anchor,t):
    if x is None:return None
    if tier=='trusted':bias=symmetric(0.)
    elif tier=='common':bias=symmetric(C['common_bias_N'])
    elif tier=='anchored':
        bias=anchor.bias_at(t)
        if bias is None:return None
    else:raise ValueError(tier)
    f=x.difference(bias)
    return f.intersect(symmetric(C['force_component_prior_N']))


