"""Deterministic, synthetic measurement stream for private offline qualification.
This is a constructed sensor signal, not a calibrated plant or physical dataset.
"""
from math import sin,cos
from .packets import Packet,Clock,CHANNELS
from .model import PlanarModel
from .stream import Stream

def scenario(n=2,session="synthetic"):
    model=PlanarModel.nominal(n);clocks={ch:Clock(ch,ch+"-cal",0,0,0,1000) for ch in CHANNELS}
    return Stream(session,model,clocks),clocks

def packets(sequence,n=2,session="synthetic"):
    t=sequence*.005;acq=sequence*5_000_000
    measurements={
        "q":tuple(.08*sin(2*t+.2*j)-1. if j==0 else .08*sin(t+.2*j) for j in range(n)),
        "s":tuple(.08*sin(2*t+.2*j)-1. if j==0 else .08*sin(t+.2*j) for j in range(n)),
        "i":tuple(.02*cos(t+j) for j in range(n)),
        "V":tuple(.12*sin(t+j) for j in range(n)),
        "T":tuple(25. for j in range(n)),
        "force":(.02*sin(t),0.),"witness":(.02*sin(t),0.),
        "torque":tuple(.04*cos(t+j) for j in range(n))
    }
    return [Packet(session,k,sequence,k+"-cal",acq,acq+9_000_000+j*10_000,tuple(v)) for j,(k,v) in enumerate(measurements.items())]

def run(count=320,n=2):
    stream,_=scenario(n);records=[]
    for k in range(count):
        for packet in packets(k,n):stream.receive(packet)
        records.append(stream.close())
    return stream,records

