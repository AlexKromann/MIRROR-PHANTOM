"""Host-visible packets, clock calibration, and deadline-bound pairing."""

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


SECOND = 1_000_000_000
Vector = tuple[float, float, float]


class Channel(StrEnum):
    ENCODER = "encoder"
    TORQUE = "torque"


UNITS = {Channel.ENCODER: "rad", Channel.TORQUE: "N m"}


def divide_rounded(numerator: int, denominator: int) -> int:
    whole, remainder = divmod(numerator, denominator)
    return whole + (2 * remainder >= denominator)


@dataclass(frozen=True, slots=True)
class Packet:
    session: str
    channel: Channel
    sequence: int
    clock_domain: str
    calibration_id: str
    device_time_ns: int
    unit: str
    value: Vector
    quality: str = "valid"


@dataclass(frozen=True, slots=True)
class Arrival:
    packet: Packet
    host_time_ns: int


@dataclass(frozen=True, slots=True)
class TimeEstimate:
    center_ns: int
    uncertainty_ns: int

    @property
    def earliest(self) -> int:
        return self.center_ns - self.uncertainty_ns

    @property
    def latest(self) -> int:
        return self.center_ns + self.uncertainty_ns


@dataclass(frozen=True, slots=True)
class ClockCalibration:
    """Declared affine clock mapping with a growing time-error bound."""

    domain: str
    calibration_id: str
    host_anchor_ns: int
    device_anchor_ns: int
    rate_ppb: int
    anchor_uncertainty_ns: int
    rate_uncertainty_ppb: int = 0

    def __post_init__(self):
        if self.rate_ppb <= -SECOND or min(self.anchor_uncertainty_ns, self.rate_uncertainty_ppb) < 0:
            raise ValueError("invalid clock rate or uncertainty")

    def estimate(self, device_time_ns: int) -> TimeEstimate:
        elapsed = divide_rounded(
            (device_time_ns - self.device_anchor_ns) * SECOND, SECOND + self.rate_ppb
        )
        growth = (abs(elapsed) * self.rate_uncertainty_ppb + SECOND - 1) // SECOND
        return TimeEstimate(self.host_anchor_ns + elapsed, self.anchor_uncertainty_ns + growth)


@dataclass(frozen=True, slots=True)
class TimedMeasurement:
    arrival: Arrival
    acquisition_estimate: TimeEstimate


@dataclass(frozen=True, slots=True)
class Pair:
    encoder: TimedMeasurement
    torque: TimedMeasurement

    @property
    def effective_time(self) -> TimeEstimate:
        return self.encoder.acquisition_estimate


@dataclass(frozen=True, slots=True)
class Decision:
    session: str
    sequence: int
    processing_time_ns: int
    reason: str
    pair: Pair | None = None


class Receiver:
    """One fixed session. Each cycle closes once at its consumer processing time."""

    def __init__(self, session: str, calibrations: dict[Channel, ClockCalibration],
                 max_age_ns: int, max_skew_ns: int, lookahead: int = 8):
        if set(calibrations) != set(Channel) or min(max_age_ns, max_skew_ns, lookahead) < 0:
            raise ValueError("invalid receiver configuration")
        self.session = session
        self.calibrations = calibrations.copy()
        self.max_age_ns = max_age_ns
        self.max_skew_ns = max_skew_ns
        self.lookahead = lookahead
        self.next_sequence = 0
        self.host_time_ns = -1
        self.counters: Counter[str] = Counter()
        self._pending: dict[int, dict[Channel, Arrival]] = {}
        self._conflicts: set[int] = set()

    def _advance(self, now_ns: int) -> None:
        if now_ns < self.host_time_ns:
            raise ValueError("host processing time cannot go backwards")
        self.host_time_ns = now_ns

    def receive(self, arrival: Arrival) -> None:
        self._advance(arrival.host_time_ns)
        packet = arrival.packet
        if packet.session != self.session:
            self.counters["wrong_session"] += 1
        elif packet.channel not in self.calibrations:
            self.counters["unknown_channel"] += 1
        elif packet.sequence < self.next_sequence:
            self.counters["after_cutoff"] += 1
        elif packet.sequence > self.next_sequence + self.lookahead:
            self.counters["outside_buffer"] += 1
        else:
            slot = self._pending.setdefault(packet.sequence, {})
            first = slot.get(packet.channel)
            if first is None:
                slot[packet.channel] = arrival
            elif first.packet == packet:
                self.counters["duplicate"] += 1
            else:
                self._conflicts.add(packet.sequence)
                self.counters["conflicting_duplicate"] += 1

    def _validate(self, arrival: Arrival, now_ns: int) -> TimedMeasurement | str:
        packet = arrival.packet
        calibration = self.calibrations[packet.channel]
        if packet.clock_domain != calibration.domain or packet.calibration_id != calibration.calibration_id:
            return "clock_calibration"
        if packet.quality != "valid":
            return "sensor_quality"
        if packet.unit != UNITS[packet.channel] or len(packet.value) != 3 or not all(map(isfinite, packet.value)):
            return "measurement_schema"
        time = calibration.estimate(packet.device_time_ns)
        if time.latest > arrival.host_time_ns:
            return "acquisition_not_bounded_by_arrival"
        if now_ns - time.earliest > self.max_age_ns:
            return "stale"
        return TimedMeasurement(arrival, time)

    def _pair(self, slot: dict[Channel, Arrival], now_ns: int) -> Pair | str:
        if slot.keys() != self.calibrations.keys():
            return "missing_at_cutoff"
        encoder = self._validate(slot[Channel.ENCODER], now_ns)
        if isinstance(encoder, str):
            return encoder
        torque = self._validate(slot[Channel.TORQUE], now_ns)
        if isinstance(torque, str):
            return torque
        a, b = encoder.acquisition_estimate, torque.acquisition_estimate
        if abs(a.center_ns - b.center_ns) + a.uncertainty_ns + b.uncertainty_ns > self.max_skew_ns:
            return "pair_skew"
        return Pair(encoder, torque)

    def process(self, sequence: int, now_ns: int) -> Decision:
        if sequence != self.next_sequence:
            raise ValueError("consumer must close cycles exactly once in sequence order")
        self._advance(now_ns)
        self.next_sequence += 1
        slot = self._pending.pop(sequence, {})
        if sequence in self._conflicts:
            self._conflicts.remove(sequence)
            return Decision(self.session, sequence, now_ns, "conflicting_duplicate")
        result = self._pair(slot, now_ns)
        if isinstance(result, str):
            return Decision(self.session, sequence, now_ns, result)
        return Decision(self.session, sequence, now_ns, "ready", result)
