"""One session, arrival-ordered packets and immutable sequence deadlines.
Time is integer ns in the declared host/device domains, never plant truth.
"""
from dataclasses import dataclass
from collections import Counter
from math import isfinite
from types import MappingProxyType

SECOND=1_000_000_000
REQUIRED=("q","s","i","V","T")
OPTIONAL=("force","witness","torque")
CHANNELS=REQUIRED+OPTIONAL

def integer(x):return type(x) is int
def rounded(n,d):
    q,r=divmod(n,d);return q+(2*r>=d)

@dataclass(frozen=True)
class Clock:
    domain:str
    calibration_id:str
    host_anchor_ns:int
    device_anchor_ns:int
    rate_ppb:int
    anchor_uncertainty_ns:int
    rate_uncertainty_ppb:int=0
    def __post_init__(self):
        fields=(self.host_anchor_ns,self.device_anchor_ns,self.rate_ppb,self.anchor_uncertainty_ns,self.rate_uncertainty_ppb)
        if not all(integer(x) for x in fields) or self.rate_ppb<=-SECOND or min(self.anchor_uncertainty_ns,self.rate_uncertainty_ppb)<0:
            raise ValueError("invalid calibration")
    def estimate(self,device):
        if not integer(device):raise ValueError("device time must be integer")
        numerator=(device-self.device_anchor_ns)*SECOND;denominator=SECOND+self.rate_ppb
        elapsed=rounded(numerator,denominator)
        # Enclose the fractional-nanosecond inverse mapping, including its nearest-integer representation.
        rounding=int(numerator%denominator!=0)
        error=self.anchor_uncertainty_ns+(abs(elapsed)*self.rate_uncertainty_ppb+SECOND-1)//SECOND+rounding
        return self.host_anchor_ns+elapsed,error

@dataclass(frozen=True)
class Config:
    period_ns:int=5_000_000
    deadline_offset_ns:int=12_000_000
    max_age_ns:int=18_000_000
    max_skew_ns:int=181_000
    lookahead:int=8
    epoch_ns:int=0
    def __post_init__(self):
        if not all(integer(x) for x in (self.period_ns,self.deadline_offset_ns,self.max_age_ns,self.max_skew_ns,self.lookahead,self.epoch_ns)):
            raise ValueError("integer time/configuration required")
        if self.period_ns!=5_000_000 or min(self.deadline_offset_ns,self.max_age_ns,self.max_skew_ns,self.lookahead,self.epoch_ns)<0 or self.lookahead>64:
            raise ValueError("unsupported configuration")

@dataclass(frozen=True)
class Packet:
    session:str
    channel:str
    sequence:int
    calibration_id:str
    device_ns:int
    arrival_ns:int
    values:tuple
    def __post_init__(self):
        # Store a copy so callers cannot mutate admitted packets.
        if isinstance(self.values,(tuple,list)):object.__setattr__(self,"values",tuple(self.values))

@dataclass(frozen=True)
class Frame:
    sequence:int
    acquisition_ns:int
    processing_ns:int
    uncertainty_ns:int
    values:object
    latest_required_arrival_ns:int

@dataclass(frozen=True)
class Admission:
    sequence:int
    processing_ns:int
    reason:str
    frame:Frame|None
    rejected:object

class Receiver:
    """Bounded per-channel slots. A late packet can never change a closed frame."""
    def __init__(self,session,channels,n,config=Config()):
        if not isinstance(session,str) or not session or type(n) is not int or not 1<=n<=4 or not set(REQUIRED)<=set(channels)<=set(CHANNELS):
            raise ValueError("invalid receiver contract")
        if any(not isinstance(v,Clock) or v.domain!=k for k,v in channels.items()):
            raise ValueError("calibration-domain mismatch")
        self.session=session;self.clocks=MappingProxyType(dict(channels));self.n=n;self.config=config
        self.sequence=0;self.host_ns=-1;self.pending={};self.counters=Counter();self.peak_slots=0
    @property
    def deadline_ns(self):
        return self.config.epoch_ns+self.sequence*self.config.period_ns+self.config.deadline_offset_ns
    @property
    def pending_slots(self):
        return sum(len(v) for v in self.pending.values())
    def _record(self,reason):
        self.counters[reason]+=1;return reason
    def receive(self,p):
        if not isinstance(p,Packet) or not integer(p.arrival_ns) or p.arrival_ns<0:
            return self._record("malformed")
        if p.arrival_ns<self.host_ns:return self._record("host_time_reversal")
        # Caller must close prior deadlines before presenting a future arrival.
        if p.arrival_ns>self.deadline_ns:return self._record("close_required")
        self.host_ns=p.arrival_ns
        if p.session!=self.session:return self._record("wrong_session")
        if not isinstance(p.channel,str) or p.channel not in self.clocks:return self._record("unknown_channel")
        if not integer(p.sequence) or not integer(p.device_ns):return self._record("malformed")
        if p.sequence<self.sequence:return self._record("after_cutoff")
        if p.sequence>self.sequence+self.config.lookahead:return self._record("outside_buffer")
        if p.calibration_id!=self.clocks[p.channel].calibration_id:return self._record("invalid_calibration")
        shape=2 if p.channel in ("force","witness") else self.n
        # A finite computational envelope prevents extreme integer/float inputs from overflowing downstream fits.
        if not isinstance(p.values,tuple) or len(p.values)!=shape or not all(type(x) in (int,float) and -1e6<=x<=1e6 and isfinite(x) for x in p.values):
            return self._record("malformed")
        slot=self.pending.setdefault(p.sequence,{})
        if p.channel in slot:
            previous=slot[p.channel]
            if previous is not None and (previous.device_ns,previous.calibration_id,previous.values)==(p.device_ns,p.calibration_id,p.values):
                return self._record("duplicate")
            slot[p.channel]=None
            return self._record("conflict")
        slot[p.channel]=p
        self.peak_slots=max(self.peak_slots,self.pending_slots)
        return self._record("buffered")

    def close(self):
        deadline=self.deadline_ns
        if self.host_ns>deadline:raise ValueError("cannot backdate processing")
        self.host_ns=deadline;k=self.sequence;self.sequence+=1
        slot=self.pending.pop(k,{})
        values={};times={};arrivals={};rejected={}
        for ch in CHANNELS:
            if ch not in slot:rejected[ch]="absent";continue
            p=slot[ch]
            if p is None:rejected[ch]="conflict";continue
            center,unc=self.clocks[ch].estimate(p.device_ns)
            if center+unc>min(p.arrival_ns,deadline):
                rejected[ch]="future_or_uncertain";continue
            if deadline-(center-unc)>self.config.max_age_ns:
                rejected[ch]="stale";continue
            values[ch]=p.values;times[ch]=(center,unc);arrivals[ch]=p.arrival_ns
        reason="ready"
        if not all(ch in values for ch in REQUIRED):reason="missing_or_invalid"
        else:
            center,unc=times["q"]
            for ch in REQUIRED[1:]+OPTIONAL:
                if ch not in values:continue
                t,e=times[ch]
                if abs(t-center)+e+unc>self.config.max_skew_ns:
                    rejected[ch]="skew";values.pop(ch)
                    if ch in REQUIRED:reason="required_skew"
        frame=None
        if reason=="ready":
            frame=Frame(k,center,deadline,unc,MappingProxyType(values),max(arrivals[ch] for ch in REQUIRED))
        self._record(reason)
        return Admission(k,deadline,reason,frame,MappingProxyType(rejected))
