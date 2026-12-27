from dataclasses import replace
from fractions import Fraction
import math
import numpy as np
import pytest
from src.mirror_phantom.packets import Packet,Clock,Receiver,Config,CHANNELS
from src.mirror_phantom.synthetic import scenario,packets
from src.mirror_phantom.intervals import Interval,weighted_error_support
from src.mirror_phantom.shadow import dual_lower,support
from src.mirror_phantom.stream import MomentumObserver

def feed(stream,k,modify=None):
    data=packets(k,stream.model.n)
    if modify:data=modify(data)
    for p in sorted(data,key=lambda x:x.arrival_ns):stream.receive(p)
    return stream.close()

def test_prefix_optional_loss_and_reentry():
    base,_=scenario();fault,_=scenario()
    a=[];b=[]
    for k in range(90):
        a.append(feed(base,k))
        b.append(feed(fault,k,lambda data:[x for x in data if x.channel!="torque"] if k==61 else data))
    assert a[:61]==b[:61]
    for x,y in zip(a,b):
        for name in ("gmo10","gmo15","box200"):assert x["observers"][name]==y["observers"][name]
    assert b[61]["observers"]["torque_gmo10"]["status"]=="unavailable"
    assert b[62]["observers"]["torque_gmo10"]["status"]=="warmup"
    assert b[63]["observers"]["torque_gmo10"]["status"]=="ready"

def test_required_reset_and_no_zero_alarm():
    s,_=scenario()
    rows=[feed(s,k,lambda data:[x for x in data if x.channel!="s"] if k==55 else data) for k in range(110)]
    assert rows[55]["admission"]=="missing_or_invalid"
    for row in rows[55:65]:
        assert row["observers"]["gmo10"]["alarm"] is None
    assert rows[65]["observers"]["gmo10"]["status"]=="ready"
    assert rows[104]["observers"]["box200"]["status"]=="ready"
    assert all(row["observers"]["box200"]["alarm"] is None for row in rows[55:104])

def test_receiver_conflict_duplicate_deadline_and_flood():
    s,_=scenario();r=s.receiver
    base=packets(0);first=base[0]
    assert r.receive(first)=="buffered"
    assert r.receive(first)=="duplicate"
    for p in base[1:]:assert r.receive(p)=="buffered"
    conflict=replace(base[-1],arrival_ns=r.deadline_ns,values=(4.,4.))
    assert r.receive(conflict)=="conflict"
    assert r.receive(replace(conflict,arrival_ns=r.deadline_ns+1))=="close_required"
    a=r.close();assert a.reason=="ready" and "torque" not in a.frame.values
    assert r.receive(replace(first,arrival_ns=r.host_ns+1))=="after_cutoff"
    for k in range(1000):
        p=replace(first,sequence=999999+k,arrival_ns=r.host_ns)
        assert r.receive(p)=="outside_buffer"
    assert r.pending_slots==0
    for p in packets(1):r.receive(replace(p,arrival_ns=max(p.arrival_ns,r.host_ns)))
    req=replace(packets(1)[0],arrival_ns=r.deadline_ns,values=(.2,.3))
    assert r.receive(req)=="conflict"
    assert r.close().reason=="missing_or_invalid"

def test_invalid_clock_skew_stale_unknown_and_nonfinite():
    s,_=scenario();r=s.receiver
    a=packets(0)
    assert r.receive(replace(a[0],calibration_id="old"))=="invalid_calibration"
    assert r.receive(replace(a[0],channel="unknown"))=="unknown_channel"
    assert r.receive(replace(a[0],values=(float("nan"),1.)))=="malformed"
    assert r.receive(replace(a[0],values=(10**1000,1.)))=="malformed"
    assert r.receive(replace(a[0],values=(1.,)))=="malformed"
    assert r.receive(replace(a[0],session="other"))=="wrong_session"
    assert r.receive(replace(a[0],arrival_ns=a[0].arrival_ns-1))=="host_time_reversal"
    for p in a:
        if p.channel=="force":p=replace(p,device_ns=p.device_ns+400_000)
        if p.channel=="witness":p=replace(p,device_ns=p.device_ns-90_000_000)
        r.receive(p)
    f=r.close();assert f.reason=="ready" and f.rejected["force"]=="skew" and f.rejected["witness"]=="stale"

def test_huge_epoch_and_observer_analytic():
    g=MomentumObserver(10,.02);epoch=10**18
    assert g.step(0,epoch,[0.],[0.])["status"]=="warmup"
    value=g.step(1,epoch+5_000_000,[.005],[0.])["residual_Nm"][0]
    assert value==pytest.approx(.05/1.025,abs=1e-15)
    assert g.step(2,epoch+5_000_000,[.01],[0.])["status"]=="warmup"
    assert g.step(3,epoch+10_000_000,[float("inf")],[0.])["status"]=="unavailable"

def test_interval_arithmetic_and_weight_normalization():
    rng=np.random.default_rng(6001);F=Fraction.from_float
    for _ in range(1000):
        l,h=sorted(rng.normal(size=2));a,b=sorted(rng.normal(size=2))
        p=Interval(l,h);q=Interval(a,b)
        for result,exact in [(p+q,[F(l)+F(a),F(h)+F(b)]),(p-q,[F(l)-F(b),F(h)-F(a)]),(p*q,[F(x)*F(y) for x in (l,h) for y in (a,b)])]:
            assert F(result.lo)<=min(exact) and F(result.hi)>=max(exact)
    args=([.5,.500000001],[1.],[[[0.]],[[0.]]],[0.],[[0.]],[0.],[[1.]],[[0.],[0.]])
    assert weighted_error_support(*args)==1.
    assert F(weighted_error_support(*args,normalize=False))>=sum(F(x) for x in args[0])
    with pytest.raises(ValueError):weighted_error_support([-1.,2.],*args[1:])

def test_exact_dual_support_and_infeasibility():
    L=dual_lower([[1.]],[-.2],[(-1.,1.)],[-1.],[1.])
    assert Fraction.from_float(L)<=Fraction.from_float(.2)
    ans=support([[1.]],[-.2],[(-1.,1.)],[-1.]);assert ans["status"]=="qualified_conditional" and ans["lower"]<=.2
    ans=support([[1.]],[-2.],[(-1.,1.)],[-1.]);assert ans["status"]=="inconsistent"

def test_shadow_issuance_independent_of_later_availability():
    a,_=scenario();b,_=scenario()
    for k in range(301):
        feed(a,k);feed(b,k)
    p=a.shadow();assert p["status"]=="issued_shadow" and p["validation"]=="pending"
    assert a.validate_shadow()["status"]=="pending"
    for k in range(301,450):feed(b,k,lambda data:[x for x in data if x.channel!="torque"])
    assert b.shadow()==p
    assert b.validate_shadow()["status"]=="unavailable" and b.shadow()["adaptation"]=="HOLD"

def test_shadow_closed_sequence_cutoff_straddle():
    early,_=scenario();late,_=scenario()
    def shifted(data):
        return [replace(p,device_ns=p.device_ns-5_000_000) for p in data if not (p.sequence==12 and p.channel=="s")]
    for k in range(301):
        feed(early,k,shifted);feed(late,k,shifted)
    p=early.shadow();assert p["status"]=="issued_shadow"
    for k in range(301,305):
        feed(early,k,shifted);feed(late,k,shifted)
    assert early.shadow()==late.shadow()==p
    assert len(early.blocks)==len(late.blocks)==p["prefix_blocks"]
