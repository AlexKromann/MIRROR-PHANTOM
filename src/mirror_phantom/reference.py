"""Independent-reference torque enclosure; no attribution from a motor residual alone."""
from dataclasses import dataclass
from math import isfinite
from .intervals import Interval,symmetric,enclosing_sum,up,down

@dataclass(frozen=True)
class ReferenceContract:
    force_error_N:float=.004
    force_slew_N_s:float=15.
    bias_slew_N_s:float=.015
    angle_error_rad:float=.0004
    joint_speed_rad_s:float=3.
    common_bias_N:float=.20
    force_prior_N:float=.60
    jacobian_float_allowance_m:float=1e-12
    threshold_Nm:float=.02
    Dmin_Nm:float=.06
    E_Nm:float=.015
    margin_Nm:float=.001
    def __post_init__(self):
        vals=tuple(self.__dict__.values())
        if not all(isfinite(v) and v>=0 for v in vals) or self.margin_Nm<=0:
            raise ValueError("invalid declared reference contract")

def reference(frame,model,r,skew_ns,contract=ReferenceContract()):
    """Intervals assume stated bounded force, bias, speed, clock and geometry errors.
    The Jacobian allowance covers only declared numerical error; physical calibration unverified.
    """
    v=frame.values
    if "force" not in v or "witness" not in v:
        return dict(state="unavailable",attribution="abstain",torque_interval_Nm=None,premise="unavailable",budget_lower_Nm=None)
    try:
        c=contract;dt=Interval.point(skew_ns)*Interval.point(1e-9)
        eps=(Interval.point(c.force_error_N)+dt*(Interval.point(c.force_slew_N_s)+Interval.point(c.bias_slew_N_s))).hi
        f=[]
        for x,y in zip(v["force"],v["witness"]):
            a=(Interval.point(x)+symmetric(eps)).intersect(Interval.point(y)+symmetric(eps))
            if a is None:return dict(state="inconsistent",attribution="abstain",torque_interval_Nm=None,premise="unavailable",budget_lower_Nm=None)
            f.append((a-symmetric(c.common_bias_N)).intersect(symmetric(c.force_prior_N)))
        if any(x is None for x in f):
            return dict(state="inconsistent",attribution="abstain",torque_interval_Nm=None,premise="unavailable",budget_lower_Nm=None)
        angle=(Interval.point(c.angle_error_rad)+dt*Interval.point(c.joint_speed_rad_s)).hi
        J=model.tip_jac(v["q"]).T
        boxes=[]
        for j,row in enumerate(J):
            # Each Jacobian component varies with the cumulative angle and known link lengths.
            geom=enclosing_sum(Interval.point(l)*Interval.point(angle)*Interval.point(k+1)
                               for k,l in enumerate(model.lengths) if k>=j).hi
            jac_error=(Interval.point(geom)+Interval.point(c.jacobian_float_allowance_m)).hi
            boxes.append(enclosing_sum((Interval.point(a)+symmetric(jac_error))*b for a,b in zip(row,f)))
        low=max(x.min_abs() for x in boxes);high=max(x.radius() for x in boxes)
        attribution="external_required" if low>c.threshold_Nm else "below_threshold" if high<=c.threshold_Nm else "abstain"
        premise="unavailable";budget=None;error=None
        if r is not None:
            error=max((x-Interval.point(y)).radius() for x,y in zip(boxes,r))
            possible=[x.intersect(Interval.point(y)+symmetric(c.E_Nm)) for x,y in zip(boxes,r)]
            if low>=c.Dmin_Nm and error<=c.E_Nm:premise="certain_conditional"
            elif any(x is None for x in possible) or max(x.radius() for x in possible)<c.Dmin_Nm:premise="excluded_by_outer_box"
            else:premise="possible_in_outer_box"
            budget=(Interval.point(low)-Interval.point(error)-Interval.point(c.threshold_Nm)-Interval.point(c.margin_Nm)).lo
        return dict(state="available_conditional",attribution=attribution,torque_interval_Nm=[x.as_list() for x in boxes],
                    amplitude_bounds_Nm=[low,high],error_upper_Nm=error,premise=premise,budget_lower_Nm=budget)
    except (ValueError,OverflowError):
        return dict(state="numerical_failure",attribution="abstain",torque_interval_Nm=None,premise="unavailable",budget_lower_Nm=None)
