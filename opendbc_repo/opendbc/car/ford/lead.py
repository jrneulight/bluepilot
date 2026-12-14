# ---- plain-English guide ----
# Synthetic radar lead controller for Ford TRON alpha longitudinal. Instead of sending ACCDATA (0x186),
# openpilot places a synthetic target ahead of the truck so Ford's own camera ACC computes the requested
# acceleration. Uses a 2-term physics inverse (headway error + range rate + inverse time-to-collision) with
# a bounded anti-windup integral trim on Ford's actual ACCDATA (0x186) command, plus a 1-accumulator lost-lead
# watch that cancels cruise if Ford stops following openpilot's deceleration request.
# ---------------------------------
from typing import NamedTuple
import numpy as np

from opendbc.car import DT_CTRL

# Set-speed controller approximation and downward ramp when v_ego > v_cruise
SET_SPEED_KP = 0.6            # proportional speed-error gain ((m/s^2) / (m/s))
SET_SPEED_LIMIT = 2.0         # clamp on set-speed accel approximation (m/s^2)
SET_SPEED_RAMP_DECEL = 0.1562  # camera's downward internal set-speed ramp when v_ego > v_cruise (m/s^2)

# Headway and analytic inverse of Ford ACC's following law (range error + range rate + inverse TTC)
GAP = 6.0  # standstill headway offset (m)
TIME_GAP = {1: 0.8, 2: 1.2, 3: 1.6, 4: 2.1}  # time headway by ACC distance-bar setting (s)
FOLLOW_GAP_GAIN = 1.1    # headway-error acceleration gain (m/s^2)
FOLLOW_RATE_GAIN = 0.20  # range-rate acceleration gain (1/s)
FOLLOW_TTC_GAIN = 4.5    # inverse time-to-collision gain (m/s), divided by max(range, 5 m)
TRIM_KI = 0.7            # closed-loop integral trim gain on (accel - ford_accel) (1/s)
TRIM_LIMIT = 2.0         # saturation clamp on integral trim (m/s^2)
TRIM_LEAK = 1.5          # leak rate when parked or saturated against stale trim (1/s)

RANGE_RATE_STEP = 0.05       # max closing range-rate change per 100 Hz frame (m/s)
RANGE_RATE_OPEN_STEP = 0.025  # max opening range-rate change per 100 Hz frame (m/s)
BIRTH_HOLD = 0.4             # hold time where a newly born lead keeps its birth range rate (s)
MAX_LEAD_DECEL = 6.0         # max downward deceleration of synthetic lead ground speed (m/s^2)
BIRTH_SPEED = 8.0            # minimum lead ground speed at birth so IPMA protects the track (m/s)
DISENGAGED_BIRTH_SPEED = 3.5  # minimum ego speed for a disengaged opening birth (m/s)
PARK_MARGIN = 0.2            # extra accel margin above set-speed term when parking lead (m/s^2)
PARK_HOLD_MARGIN = 4.0       # extra distance margin when checking whether a parked lead holds (m)
PARK_HOLD_MAX_OPENING = 0.5  # max opening rate for a parked lead to count as held (m/s)
PARK_MAX_CLOSING = 1.0       # drop a closing lead when disengaged if closing faster than this (m/s)
LOW_SPEED = 2.0              # kinematic stop/launch path below this speed (m/s)
PULL_AWAY_CAP_SPEED = 6.0    # keep pull-away opening cap below this speed when accelerating (m/s)
STOP_FLARE_SPEED = 9.9       # IPMA low-speed stop-flare / hold-check speed threshold (m/s)
PULL_AWAY_SPEED = 2.0        # max opening speed cap during standstill pull-away (m/s)
PULL_AWAY_ACCEL = 1.5        # accel at which pull-away opening cap reaches full scale (m/s^2)
STOP_RANGE, FAR_RANGE = 3.0, 100.0  # inner stop boundary and outer range boundary (m)
STOP_TIME = 1.0              # time-to-boundary clamp horizon (s)

# Ford safety mode bounds (raw CAN limits converted to physical units)
MIN_RANGE, MAX_RANGE = 2.0, 120.0        # allowed synthetic lead range (m)
MIN_RANGE_RATE, MAX_RANGE_RATE = -14.5, 5.0  # allowed synthetic lead range rate (m/s)
MAX_AZIMUTH = 0.32                       # curved-path azimuth clamp (rad), inside safety's +/-0.35 rad
AZIMUTH_MIN_SPEED = 1.5                  # speed floor for curvature = yaw_rate / v_ego (m/s)
MAX_AZIMUTH_RATE = 0.25                  # slew limit on target azimuth to stay inside IPMA tracker gate (rad/s)
ARC_RANGE_RATE = 4.0                     # inward range pull-in rate on tight bends so azimuth stays <= MAX_AZIMUTH (m/s)

LOST_LEAD_MARGIN = 0.3                   # ford_accel excess above requested accel that counts as mismatch (m/s^2)
LOST_LEAD_TIME = 1.0                     # accumulated mismatch time required to cancel cruise (s)
LOST_LEAD_ARMING_FRAMES = round(2.5 / DT_CTRL)  # arm lost-lead watch after 2.5 s of continuous lead


class Lead(NamedTuple):
  range: float                # distance ahead of front radar (m)
  range_rate: float           # relative speed: negative closing, positive opening (m/s)
  age: float = BIRTH_HOLD     # time since birth (s)
  v_ground: float = 0.0       # synthetic target ground speed = v_ego + range_rate (m/s)
  trim: float = 0.0           # closed-loop integral accel trim learned from ACCDATA (m/s^2)


def set_speed_accel(v_ego: float, v_cruise: float) -> float:
  # rough proportional approximation of Ford's set-speed controller (m/s^2)
  return float(np.clip(-SET_SPEED_KP * (v_ego - v_cruise), -SET_SPEED_LIMIT, SET_SPEED_LIMIT))


def ramp_set_speed(v_ramp: float | None, v_ego: float, v_cruise: float, engaged: bool, override: bool = False) -> float:
  # track IPMA's 0.1562 m/s^2 downward ramp when engaged above set speed; reset otherwise (m/s)
  if not engaged or override or v_ramp is None or v_ego <= v_cruise:
    return v_ego
  return max(v_cruise, v_ramp - SET_SPEED_RAMP_DECEL * DT_CTRL)


def gap_range(v_lead: float, gap: int) -> float:
  # nominal Ford ACC target headway distance for the selected gap bar (m)
  return GAP + TIME_GAP[gap] * v_lead


def lead_holds(lead: Lead | None, v_ego: float, gap: int) -> bool:
  # true when a parked lead has finished its birth hold and sits close enough to hold below BIRTH_SPEED
  return (lead is not None and gap in TIME_GAP and lead.age >= BIRTH_HOLD - 1e-9 and
          lead.range_rate <= PARK_HOLD_MAX_OPENING and
          lead.range <= gap_range(v_ego + lead.range_rate, gap) + PARK_HOLD_MARGIN)


def follow_rate(accel: float, v_ego: float, rng: float, gap: int, trim: float = 0.0) -> float:
  # invert Ford's headway + inverse-TTC following law directly into desired range_rate (m/s)
  r_gap = gap_range(v_ego, gap)  # target headway at current speed (m)
  a_gap = FOLLOW_GAP_GAIN * float(np.clip((rng - r_gap) / r_gap, -1.0, 1.0))  # range-error accel term (m/s^2)
  wanted = (accel + trim - a_gap) / (FOLLOW_RATE_GAIN + FOLLOW_TTC_GAIN / max(rng, 5.0))  # desired range_rate (m/s)
  # keep target moving forward (v_ground >= 0) and inside [STOP_RANGE, FAR_RANGE] over STOP_TIME
  return float(np.clip(wanted, -min(v_ego, max(0.0, (rng - STOP_RANGE) / STOP_TIME)), max(0.0, (FAR_RANGE - rng) / STOP_TIME)))


# ---- plain-English guide ----
# Step the synthetic radar lead by one 100 Hz cycle. Handles initial birth (including disengaged opening birth
# from 3.5..8.0 m/s), birth hold, parked holding while disengaged, kinematic launch/stop below 2.0 m/s, and
# analytic following inversion with bounded anti-windup integral trim on Ford's ACCDATA (0x186) accel above 2.0 m/s.
# ---------------------------------
def lead_request(accel: float, v_ego: float, v_cruise: float, last: Lead | None, gap: int = 3,
                 override: bool = False, engaged: bool = True, ford_accel: float | None = None) -> Lead | None:
  if not engaged:  # disengaged: hold a neutral parked lead at current speed
    accel, v_cruise = 0.0, v_ego
  set_speed = set_speed_accel(v_ego, v_cruise)  # Ford's set-speed accel ceiling (m/s^2)
  park = accel >= set_speed  # true when openpilot wants at least as much accel as set-speed control gives
  if park:  # park the lead slightly ahead so set-speed control governs unimpeded
    accel = set_speed + PARK_MARGIN
  if last is None:  # no active lead yet: try to birth a new track
    if v_ego < BIRTH_SPEED:  # too slow for a zero-range-rate birth:
      if engaged or v_ego < DISENGAGED_BIRTH_SPEED:  # cannot birth while engaged or below 3.5 m/s
        return None
      # disengaged 3.5..8.0 m/s: birth pulling away so target ground speed reaches BIRTH_SPEED (8.0 m/s)
      birth_rr = min(BIRTH_SPEED - v_ego, MAX_RANGE_RATE)
      birth_travel = birth_rr * BIRTH_HOLD + 0.5 * birth_rr * birth_rr / (RANGE_RATE_OPEN_STEP / DT_CTRL)
      rng = max(GAP, gap_range(v_ego, gap) - birth_travel)
      return _clip(rng, birth_rr, 0.0, v_ego)
    # at or above BIRTH_SPEED: birth at zero range_rate shifted by initial accel request (m)
    r_gap = gap_range(v_ego, gap)
    rng = float(np.clip(r_gap * (1.0 + float(np.clip(accel / FOLLOW_GAP_GAIN, -0.5, 0.5))), GAP, FAR_RANGE))
    return _clip(rng, 0.0, 0.0, v_ego)

  if not engaged and last.range_rate < -PARK_MAX_CLOSING:  # disengaged with a fast-closing lead: drop immediately
    return None
  age = last.age + DT_CTRL  # advance track age (s)
  rng = last.range + last.range_rate * DT_CTRL  # integrate target range by previous range_rate (m)
  trim = last.trim if engaged else 0.0  # clear learned trim whenever disengaged
  if age < BIRTH_HOLD - 1e-9:  # inside initial 0.4 s birth hold: keep birth range_rate steady
    return _clip(rng, last.range_rate, age, v_ego, trim)

  # pull-away opening speed cap scaled with accel command (prevents standstill/low-speed surge)
  ahead = min(PULL_AWAY_SPEED * float(np.clip(accel / PULL_AWAY_ACCEL, 0.0, 1.0)), max(0.0, (FAR_RANGE - rng) / STOP_TIME))
  if not engaged:  # disengaged: park lead smoothly at or ahead of target gap
    if v_ego >= BIRTH_SPEED:
      target = max(follow_rate(accel, v_ego, rng, gap), 0.0)
    else:
      target = max(gap_range(v_ego, gap) - rng, 0.0) / STOP_TIME if v_ego > 0.0 else 0.0
    target = max(target, last.v_ground - MAX_LEAD_DECEL * DT_CTRL - v_ego)
  elif override:  # driver pressing gas pedal: hold relative speed and gently decay stale trim
    target = 0.0
    trim *= 1.0 - TRIM_LEAK * DT_CTRL
  elif v_ego < LOW_SPEED:  # standstill / launch below 2.0 m/s: integrate kinematic target speed and decay trim
    v_ground = min(max(last.v_ground + accel * DT_CTRL, 0.0, v_ego - max(0.0, (rng - STOP_RANGE) / STOP_TIME)), v_ego + ahead)
    target = max(v_ground - v_ego, 0.0) if park else v_ground - v_ego
    trim *= 1.0 - TRIM_LEAK * DT_CTRL
  else:  # unified analytic following controller with bounded anti-windup trim on ford_accel (2.0 m/s to highway)
    raw = follow_rate(accel, v_ego, rng, gap, trim)  # desired range_rate from physics inverse + trim (m/s)
    cap_active = v_ego < PULL_AWAY_CAP_SPEED and accel > 0.0  # cap opening rate below 6 m/s while pulling away
    if cap_active:
      raw = min(raw, ahead)
    target = max(max(raw, 0.0) if park else raw, last.v_ground - MAX_LEAD_DECEL * DT_CTRL - v_ego)
    # check whether output is slew- or clamp-saturated so anti-windup never winds the integrator
    hi_lim = min(MAX_RANGE_RATE, max(0.0, (FAR_RANGE - rng) / STOP_TIME), ahead if cap_active else MAX_RANGE_RATE)
    lo_lim = max(MIN_RANGE_RATE, -v_ego, -max(0.0, (rng - STOP_RANGE) / STOP_TIME))
    sat_hi = target > last.range_rate + RANGE_RATE_OPEN_STEP or raw >= hi_lim - 1e-3
    sat_lo = target < last.range_rate - RANGE_RATE_STEP or raw <= lo_lim + 1e-3 or (not park and target > raw)
    if park:  # parked: shed stale trim gently toward zero
      trim *= 1.0 - TRIM_LEAK * DT_CTRL
    elif ford_accel is not None:  # compare command vs Ford's ACCDATA accel, checking saturation direction first
      err = accel - ford_accel
      if sat_hi and err >= 0.0:  # opening-saturated while asking for more accel: leak stale trim toward zero
        trim *= 1.0 - TRIM_LEAK * DT_CTRL
      elif sat_lo and err <= 0.0:  # closing-saturated while asking for more braking: shed negative trim, keep positive overshoot trim
        if trim < 0.0:
          trim *= 1.0 - TRIM_LEAK * DT_CTRL
      else:  # unsaturated or unwinding out of saturation: integrate tracking error cleanly
        trim = float(np.clip(trim + TRIM_KI * err * DT_CTRL, -TRIM_LIMIT, TRIM_LIMIT))
    elif sat_hi or (sat_lo and trim < 0.0):  # no ford_accel sample available: still shed stale opposite trim
      trim *= 1.0 - TRIM_LEAK * DT_CTRL

  # apply asymmetric slew rate limit: 5.0 m/s^2 closing, 2.5 m/s^2 opening (matches IPMA tracker gate)
  step_down = RANGE_RATE_OPEN_STEP if not engaged else RANGE_RATE_STEP
  range_rate = float(np.clip(target, last.range_rate - step_down, last.range_rate + RANGE_RATE_OPEN_STEP))
  if not engaged:  # disengaged leads never close on the truck
    range_rate = max(range_rate, 0.0)
  return _clip(rng, range_rate, age, v_ego, trim)


def _clip(rng: float, range_rate: float, age: float, v_ego: float, trim: float = 0.0) -> Lead:
  # clamp synthetic lead inside Ford safety mode bounds and update ground speed (m/s)
  range_rate = float(np.clip(range_rate, max(MIN_RANGE_RATE, -v_ego), MAX_RANGE_RATE))
  return Lead(float(np.clip(rng, MIN_RANGE, MAX_RANGE)), range_rate, age, v_ego + range_rate, trim)


def arc_range(rng: float, v_ego: float, yaw_rate: float, orient: int = -1) -> float:
  # pull lead range inward on tight bends so its curved-path azimuth stays inside MAX_AZIMUTH (m)
  half_curvature = 0.5 * abs(orient * yaw_rate) / max(v_ego, AZIMUTH_MIN_SPEED)
  if half_curvature * rng <= MAX_AZIMUTH:
    return rng
  return max(MAX_AZIMUTH / half_curvature, rng - ARC_RANGE_RATE * DT_CTRL, MIN_RANGE)


def lead_azimuth(rng: float, v_ego: float, yaw_rate: float, orient: int = -1, last: float | None = None) -> float:
  # place target along the truck's curved path using platform radar sign (-1 F-150, +1 Maverick, 0 straight) (rad)
  azimuth = float(np.clip(-orient * 0.5 * yaw_rate / max(v_ego, AZIMUTH_MIN_SPEED) * rng, -MAX_AZIMUTH, MAX_AZIMUTH))
  if last is not None:  # slew-limit azimuth so rapid steering changes stay inside IPMA's association gate (rad/s)
    step = MAX_AZIMUTH_RATE * DT_CTRL
    azimuth = float(np.clip(azimuth, last - step, last + step))
  return azimuth


# ---- plain-English guide ----
# Single-accumulator safety monitor: once openpilot has sent a synthetic lead continuously for 2.5 s, watch
# Ford's actual ACCDATA (0x186) accel against openpilot's command. Accumulate mismatch time (+1x normal, +2x
# when Ford accelerates >0.5 m/s^2 against a braking request, -2x leaky decay when tracking) and signal lost
# longitudinal control at 1.0 s (0.5 s for fast opposite acceleration).
# ---------------------------------
class LostLead:
  def __init__(self):
    self.lead_frames = 0   # consecutive 100 Hz frames with a synthetic lead sent
    self.mismatch_s = 0.0  # leaky accumulated mismatch duration (s)

  def update(self, lead_sent: bool, accel: float, ford_accel: float, v_ego: float, v_cruise: float,
             override: bool = False) -> bool:
    self.lead_frames = self.lead_frames + 1 if lead_sent else 0
    armed = lead_sent and not override and self.lead_frames >= LOST_LEAD_ARMING_FRAMES
    # allow IPMA's normal low-speed stop flare without false-tripping while still catching acceleration against braking
    if v_ego < LOW_SPEED:
      ford_min = 0.9
    elif v_ego < STOP_FLARE_SPEED:
      ford_min = -0.1 if accel < -0.5 else 0.9
    else:
      ford_min = min(-1.3, set_speed_accel(v_ego, v_cruise) - LOST_LEAD_MARGIN)

    fast = armed and accel < 0.0 and ford_accel > (0.5 if v_ego >= LOW_SPEED else 0.9)  # accelerating against braking
    above = armed and ford_accel > accel + LOST_LEAD_MARGIN and ford_accel > ford_min   # weaker braking than asked
    if fast:
      self.mismatch_s += 2.0 * DT_CTRL  # 0.5 s fast trip
    elif above:
      self.mismatch_s += DT_CTRL        # 1.0 s standard trip
    else:
      self.mismatch_s = max(0.0, self.mismatch_s - 2.0 * DT_CTRL)  # leaky recovery
    return self.mismatch_s >= LOST_LEAD_TIME
