"""Bounded streaming PHANTOM and completed-prefix inputs for MIRROR."""
from collections import deque
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
import numpy as np
from .packets import Receiver,Config,REQUIRED,OPTIONAL,SECOND
from .reference import ReferenceContract,reference
from .model import PlanarModel

HOLD="HOLD"
def unavailable(status,reason):
    return dict(status=status,reason=reason,residual_Nm=None,alarm=None)

class MomentumObserver:
    def __init__(self,gain,threshold):
        if not isfinite(gain) or gain<=0 or not isfinite(threshold) or threshold<0:raise ValueError("observer parameters")
        self.gain=gain;self.threshold=threshold;self.reset()
    def reset(self):
        self.prev=None;self.residual=None
    def step(self,seq,t,p,u):
        p=np.asarray(p,float);u=np.asarray(u,float)
        if p.ndim!=1 or p.shape!=u.shape or not np.isfinite(p).all() or not np.isfinite(u).all():
            self.reset();return unavailable("unavailable","invalid_signal")
        last=self.prev;self.prev=(seq,t,p.copy(),u.copy())
        if last is None or seq!=last[0]+1 or t<=last[1]:
            self.residual=np.zeros_like(p);return unavailable("warmup","first_contiguous_point")
        dt=(t-last[1])/SECOND;b=self.gain*dt/2
        self.residual=((1-b)*self.residual+self.gain*(p-last[2]-dt*(u+last[3])/2))/(1+b)
        if not np.isfinite(self.residual).all():
            self.reset();return unavailable("unavailable","numerical_failure")
        return dict(status="ready",reason=None,residual_Nm=self.residual.tolist(),alarm=bool(np.max(abs(self.residual))>self.threshold))

class BoxObserver:
    def __init__(self,intervals,threshold):
        self.intervals=intervals;self.threshold=threshold;self.reset()
    def reset(self):
        self.history=deque(maxlen=self.intervals+1);self.integrals=deque(maxlen=self.intervals)
    def step(self,seq,t,p,u):
        p=np.asarray(p,float);u=np.asarray(u,float)
        if not np.isfinite(p).all() or not np.isfinite(u).all():
            self.reset();return unavailable("unavailable","invalid_signal")
        if self.history:
            k,z,_,prev=self.history[-1]
            if seq!=k+1 or t<=z:self.reset()
            else:self.integrals.append((t-z)/SECOND*(u+prev)/2)
        self.history.append((seq,t,p.copy(),u.copy()))
        if len(self.history)<self.intervals+1:return unavailable("warmup","window_incomplete")
        _,t0,p0,_=self.history[0];res=(p-p0-np.sum(self.integrals,axis=0))/((t-t0)/SECOND)
        if not np.isfinite(res).all():
            self.reset();return unavailable("unavailable","numerical_failure")
        return dict(status="ready",reason=None,residual_Nm=res.tolist(),alarm=bool(np.max(abs(res))>self.threshold),window_duration_ns=t-t0)

class Stream:
    """Stable arrival→admission→point→observer API, no truth or actuation input.
    The identification buffer is a bounded fixed-horizon collection of completed sample-index windows.
    """
    def __init__(self,session,model,clocks,config=Config(),contract=ReferenceContract()):
        if not isinstance(model,PlanarModel):raise ValueError("immutable research model required")
        if contract.threshold_Nm!=.02:raise ValueError("reference and immutable observer threshold must match")
        self.model=model;self.config=config;self.contract=contract;self.receiver=Receiver(session,clocks,model.n,config)
        self.observers={"gmo10":MomentumObserver(10,.02),"gmo15":MomentumObserver(15,.02),"box200":BoxObserver(40,.02),"torque_gmo10":MomentumObserver(10,.02)}
        self.hist=deque(maxlen=9);self.window=[];self.blocks=[];self.validation_blocks=deque(maxlen=8)
        self._proposal=None;self.peak_history=0;self.peak_window=0;self.validation_block_count=0
    def receive(self,packet):return self.receiver.receive(packet)
    def _reset(self):
        self.hist.clear();self.window.clear()
        for o in self.observers.values():o.reset()
    def _point(self,frame):
        # Reject nonincreasing or implausibly sparse time; don't fit across an invalid segment.
        if self.hist:
            prior=self.hist[-1]
            if frame.sequence!=prior.sequence+1 or not 0<frame.acquisition_ns-prior.acquisition_ns<=2*self.config.period_ns:
                self._reset()
        self.hist.append(frame);self.peak_history=max(self.peak_history,len(self.hist))
        if len(self.hist)<9:return None,"derivative_warmup"
        last=frame.acquisition_ns
        t=np.array([(p.acquisition_ns-last)/self.config.period_ns for p in self.hist])
        A=np.column_stack((np.ones(len(t)),t,t*t))
        if np.linalg.matrix_rank(A)<3 or np.linalg.cond(A)>1e5:
            self._reset();return None,"ill_conditioned_derivative"
        q,v,a=np.linalg.lstsq(A,np.array([p.values["q"] for p in self.hist]),rcond=None)[0]
        s,w,aw=np.linalg.lstsq(A,np.array([p.values["s"] for p in self.hist]),rcond=None)[0]
        v/=.005;w/=.005;a*=2/.005**2;aw*=2/.005**2
        M,b,grad,_=self.model.terms(q,v);mp,mg,B=self.model.payload_momentum(q,v)
        p=dict(frame=frame,ql=q,sl=s,v=v,w=w,aw=aw,momentum=M@v,grad=grad,mp=mp,mg=mg,B=B,fr=np.tanh(w/.05))
        if not all(np.isfinite(x).all() for k,x in p.items() if k!="frame"):
            self._reset();return None,"numerical_failure"
        return p,None

    def _block(self,p):
        self.window.append(p);self.peak_window=max(self.peak_window,len(self.window))
        if len(self.window)<41:return
        window=self.window;start=window[0]["frame"].acquisition_ns;end=p["frame"].acquisition_ns
        t=np.array([(x["frame"].acquisition_ns-start)/SECOND for x in window]);duration=t[-1]
        def avg(k):return np.trapezoid(np.array([x[k] for x in window]),x=t,axis=0)/duration
        def delta(k):return (window[-1][k]-window[0][k])/duration
        def opt(k):
            return np.trapezoid(np.array([x["frame"].values[k] for x in window]),x=t,axis=0)/duration if all(k in x["frame"].values for x in window) else None
        b=dict(sequence=p["frame"].sequence,start_ns=start,end_ns=end,b=delta("momentum")-avg("grad")+np.array(self.model.damping)*avg("v"),
               H=delta("mp")-avg("mg"),B=avg("B"),v=avg("v"),torque=opt("torque"),force=opt("force"),witness=opt("witness"))
        Bseries=np.array([x["B"] for x in window]);b["force_variation_radius"]=.8*duration*np.max(np.sum(abs(Bseries-b["B"]),axis=2),axis=0)
        if b["force"] is not None and b["witness"] is not None:
            b["product"]=np.trapezoid(np.array([x["B"]@x["frame"].values["force"] for x in window]),x=t,axis=0)/duration
            b["radius"]=.004*np.trapezoid(np.array([np.sum(abs(x["B"]),axis=1) for x in window]),x=t,axis=0)/duration
        cutoff=self.config.epoch_ns+1_500_000_000
        # Issue boundary is the closure of sequence 300, not an acquisition timestamp that a later frame may straddle.
        issue_sequence=1_500_000_000//self.config.period_ns
        if p["frame"].sequence<=issue_sequence and end<=cutoff:self.blocks.append(b)
        elif p["frame"].sequence>issue_sequence and start>=cutoff:
            self.validation_block_count+=1
            if len(self.validation_blocks)<8:self.validation_blocks.append(b)
        self.window=[window[-1]]

    def close(self):
        a=self.receiver.close();frame=a.frame
        base=dict(sequence=a.sequence,processing_ns=a.processing_ns,acquisition_ns=None,acquisition_uncertainty_ns=None,host_age_ns=None,joint_position_rad=None,admission=a.reason,rejected=dict(a.rejected),adaptation=HOLD)
        if frame is None:
            self._reset();obs={k:unavailable("unavailable",a.reason) for k in self.observers};return dict(base,observers=obs,reference=dict(state="unavailable",attribution="abstain",premise="unavailable",torque_interval_Nm=None,budget_lower_Nm=None))
        base.update(acquisition_ns=frame.acquisition_ns,acquisition_uncertainty_ns=frame.uncertainty_ns,host_age_ns=frame.processing_ns-frame.acquisition_ns,
                    latest_required_arrival_ns=frame.latest_required_arrival_ns,joint_position_rad=list(frame.values["q"]))
        try:p,reason=self._point(frame)
        except (ValueError,OverflowError,np.linalg.LinAlgError,FloatingPointError):
            self._reset();p=None;reason="numerical_failure"
        if p is None:
            obs={k:unavailable("warmup" if reason=="derivative_warmup" else "unavailable",reason) for k in self.observers}
        else:
            k=frame.sequence;t=frame.acquisition_ns;mom=p["momentum"];common=p["grad"]-np.asarray(self.model.damping)*p["v"]
            motor=2*np.asarray(frame.values["i"])-.006*p["aw"]-.025*p["w"]-.025*p["fr"]+common
            obs={name:o.step(k,t,mom,motor) for name,o in self.observers.items() if name!="torque_gmo10"}
            o=self.observers["torque_gmo10"]
            if "torque" in frame.values:obs["torque_gmo10"]=o.step(k,t,mom,np.asarray(frame.values["torque"])+common)
            else:o.reset();obs["torque_gmo10"]=unavailable("unavailable","optional_torque_missing")
            self._block(p)
        r=obs["gmo10"]["residual_Nm"];ref=reference(frame,self.model,r,self.config.max_skew_ns,self.contract)
        return dict(base,observers=obs,reference=ref)

    def shadow(self):
        """On-demand one frozen candidate at closed horizon; validation is separate and pending."""
        if self.receiver.sequence*self.config.period_ns<=1_500_000_000:
            return dict(status="pending_prefix",adaptation=HOLD)
        if self._proposal is None:
            from .shadow import propose
            self._proposal=propose(self.blocks,self.model.n)
        # Don't expose mutable internal state to caller.
        import copy
        return copy.deepcopy(self._proposal)

    def validate_shadow(self):
        from .shadow import validate
        p=self.shadow()
        return validate(p,list(self.validation_blocks),self.validation_block_count,self.blocks,self.model.n)

    def capacities(self):
        return dict(packet_slots=self.receiver.peak_slots,derivative_frames=self.peak_history,window_points=self.peak_window,
                    integration_points=max(len(self.observers["box200"].history),0),prefix_blocks=len(self.blocks),
                    validation_blocks=len(self.validation_blocks))

