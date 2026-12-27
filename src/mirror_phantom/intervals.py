"""Conservative interval arithmetic for IEEE binary64 stored inputs.
Linear operations are outward-rounded at each operation. Geometry has a separate declared allowance.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite,nextafter,inf

def down(x):
    if not isfinite(x):raise ValueError("nonfinite interval operation")
    return nextafter(x,-inf)
def up(x):
    if not isfinite(x):raise ValueError("nonfinite interval operation")
    return nextafter(x,inf)

@dataclass(frozen=True)
class Interval:
    lo:float
    hi:float
    def __post_init__(self):
        if not isfinite(self.lo) or not isfinite(self.hi) or self.lo>self.hi:raise ValueError("invalid interval")
    @classmethod
    def point(cls,x):return cls(float(x),float(x))
    def __add__(self,b):
        return Interval(down(self.lo+b.lo),up(self.hi+b.hi))
    def __sub__(self,b):
        return Interval(down(self.lo-b.hi),up(self.hi-b.lo))
    def __mul__(self,b):
        v=(self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi)
        return Interval(down(min(v)),up(max(v)))
    def intersect(self,b):
        lo=max(self.lo,b.lo);hi=min(self.hi,b.hi)
        return Interval(lo,hi) if lo<=hi else None
    def radius(self):return up(max(abs(self.lo),abs(self.hi)))
    def min_abs(self):return max(0.,self.lo,-self.hi)
    def as_list(self):return [self.lo,self.hi]

def symmetric(x):
    if not isfinite(x) or x<0:raise ValueError("invalid radius")
    return Interval(-x,x)
def enclosing_sum(items):
    result=Interval.point(0)
    for x in items:result=result+x
    return result

def exact_up(x:Fraction):
    v=float(x)
    if not isfinite(v):raise ValueError("unrepresentable support")
    return nextafter(v,inf) if Fraction.from_float(v)<x else v

def weighted_error_support(weights,direction,H,theta_center,theta_gen,bias_center,bias_gen,noise_radius,*,normalize=True):
    """Exact binary input arithmetic and outward rounded support for a product uncertainty model.
    If normalize is False, the shared-bias coefficient is sum(weights), not implicitly one.
    """
    F=lambda x:Fraction.from_float(float(x))
    a=[F(x) for x in weights];w=[F(x) for x in direction]
    if not a or any(x<0 for x in a) or sum(a)<=0:raise ValueError("nonnegative nonzero weights")
    total=sum(a)
    if normalize:a=[x/total for x in a]
    if len(H)!=len(a) or len(noise_radius)!=len(a):raise ValueError("time dimension")
    # shape validation before evaluation
    n=len(w);m=len(theta_center)
    if n==0 or m==0 or len(bias_center)!=n or len(theta_gen)!=m or len(bias_gen)!=n or any(len(x)!=n for x in noise_radius):
        raise ValueError("support dimension")
    if any(len(h)!=n or any(len(row)!=m for row in h) for h in H):
        raise ValueError("regressor dimension")
    if any(len(row)!=len(theta_gen[0]) for row in theta_gen) or any(len(row)!=len(bias_gen[0]) for row in bias_gen):
        raise ValueError("generator dimension")
    if any(F(x)<0 for row in noise_radius for x in row):raise ValueError("negative noise radius")
    def support(z,center,G):
        return sum(x*F(y) for x,y in zip(z,center))+sum(abs(sum(x*F(y) for x,y in zip(z,col))) for col in zip(*G))
    q=[sum(a[t]*w[j]*F(H[t][j][k]) for t in range(len(a)) for j in range(n)) for k in range(m)]
    total=sum(a);noise=sum(a[t]*abs(w[j])*F(noise_radius[t][j]) for t in range(len(a)) for j in range(n))
    return exact_up(support(q,theta_center,theta_gen)+support([total*x for x in w],bias_center,bias_gen)+noise)
