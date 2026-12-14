import unittest

from opendbc.car import DT_CTRL
from opendbc.car.ford.lead import (
  BIRTH_HOLD, BIRTH_SPEED, DISENGAGED_BIRTH_SPEED, FAR_RANGE, LOST_LEAD_ARMING_FRAMES, LOST_LEAD_TIME,
  MAX_AZIMUTH, MAX_AZIMUTH_RATE, PARK_HOLD_MARGIN, PARK_MAX_CLOSING, PULL_AWAY_SPEED, RANGE_RATE_OPEN_STEP,
  RANGE_RATE_STEP, SET_SPEED_RAMP_DECEL, TIME_GAP, TRIM_LIMIT,
  Lead, LostLead, arc_range, gap_range, lead_azimuth, lead_holds, lead_request, ramp_set_speed, set_speed_accel,
)


def request(accel: float, v_ego: float, v_cruise: float, last: Lead | None, gap: int = 3,
            override: bool = False, engaged: bool = True, ford_accel: float | None = None) -> Lead:
  lead = lead_request(accel, v_ego, v_cruise, last, gap, override, engaged, ford_accel)
  assert lead is not None
  return lead


def first_lost(spells, accel=-1.5, v_ego=20.0, v_cruise=25.0):
  lost_lead, frame = LostLead(), 0
  for lead_sent, ford_accel, frames, *override in spells:
    for _ in range(frames):
      if lost_lead.update(lead_sent, accel, ford_accel, v_ego, v_cruise, *override):
        return frame
      frame += 1
  return None


class TestFordLead(unittest.TestCase):
  def test_birth_and_parked_hold(self):
    for v_ego in (1.5, 5.0, BIRTH_SPEED - 0.01):
      self.assertIsNone(lead_request(-1.0, v_ego, 20.0, None))
    lead = request(-1.0, BIRTH_SPEED, 20.0, None)
    self.assertEqual((0.0, BIRTH_SPEED), (lead.range_rate, lead.v_ground))

    # Disengaged opening birth works from 3.5 m/s and holds below BIRTH_SPEED once settled
    self.assertIsNone(lead_request(0.0, DISENGAGED_BIRTH_SPEED - 0.1, 10.0, None, engaged=False))
    lead = None
    for _ in range(round(2.0 / DT_CTRL)):
      lead = request(0.0, 5.0, 5.0, lead, gap=3, engaged=False)
    self.assertTrue(lead_holds(lead, 5.0, 3))
    self.assertGreaterEqual(lead.range_rate, 0.0)
    self.assertLessEqual(lead.range, gap_range(5.0, 3) + PARK_HOLD_MARGIN)

    # Disengaged fast-closing lead drops immediately
    closing = Lead(30.0, -(PARK_MAX_CLOSING + 0.1), BIRTH_HOLD, 18.0)
    self.assertIsNone(lead_request(0.0, 20.0, 20.0, closing, engaged=False))

  def test_all_gaps_and_anti_windup_trim(self):
    # Trim integrates tracking error when Ford brakes weaker than requested, stays clamped within +-TRIM_LIMIT,
    # and leaks stale opposite-direction trim when slewing from braking to acceleration
    for gap in TIME_GAP:
      lead = request(-1.5, 20.0, 30.0, None, gap=gap)
      for _ in range(round(2.0 / DT_CTRL)):
        lead = request(-1.5, 20.0, 30.0, lead, gap=gap, ford_accel=-0.8)
      self.assertLess(lead.trim, -0.3)
      self.assertGreaterEqual(lead.trim, -TRIM_LIMIT)
      self.assertLess(lead.range_rate, -1.0)

      # Switching to +0.5 while slew-limited leaks negative trim smoothly toward 0
      prev_trim = lead.trim
      for _ in range(25):
        lead = request(0.5, 20.0, 30.0, lead, gap=gap, ford_accel=-1.0)
      self.assertGreater(lead.trim, prev_trim)

    # Pull-away opening cap below 6 m/s prevents surge while accelerating from low speed
    lead = Lead(12.0, 0.0, BIRTH_HOLD, 3.0, trim=1.5)
    for _ in range(round(1.0 / DT_CTRL)):
      lead = request(1.2, 3.0, 20.0, lead, gap=3, ford_accel=0.4)
    self.assertLessEqual(lead.range_rate, PULL_AWAY_SPEED * (1.2 / 1.5) + 1e-6)

  def test_slew_limits_and_parked(self):
    lead = Lead(35.0, 0.0, BIRTH_HOLD, 20.0)
    nxt = request(-3.0, 20.0, 30.0, lead)
    self.assertAlmostEqual(nxt.range_rate, -RANGE_RATE_STEP, places=6)
    nxt_open = request(1.5, 20.0, 30.0, lead)
    self.assertAlmostEqual(nxt_open.range_rate, RANGE_RATE_OPEN_STEP, places=6)
    # Parked lead never closes and stays inside FAR_RANGE
    for _ in range(round(5.0 / DT_CTRL)):
      lead = request(1.5, 20.0, 20.0, lead, gap=3)
    self.assertGreaterEqual(lead.range_rate, 0.0)
    self.assertLessEqual(lead.range, FAR_RANGE + 0.01)

  def test_ramp_arc_and_azimuth(self):
    self.assertAlmostEqual(ramp_set_speed(25.0, 25.0, 20.0, True), 25.0 - SET_SPEED_RAMP_DECEL * DT_CTRL)
    self.assertEqual(ramp_set_speed(25.0, 25.0, 20.0, False), 25.0)
    self.assertAlmostEqual(set_speed_accel(20.0, 20.0), 0.0)
    # Tight bend pulls range inward and rate-limits azimuth inside +-MAX_AZIMUTH
    self.assertLess(arc_range(50.0, 10.0, 0.25, -1), 50.0)
    az0 = lead_azimuth(40.0, 15.0, 0.0, -1)
    az1 = lead_azimuth(40.0, 15.0, 0.5, -1, last=az0)
    self.assertAlmostEqual(az1, MAX_AZIMUTH_RATE * DT_CTRL, places=6)
    self.assertLessEqual(abs(lead_azimuth(80.0, 5.0, 1.0, 1)), MAX_AZIMUTH)

  def test_lost_lead_single_accumulator(self):
    # Healthy braking never trips; missing braking trips in 1.0 s; accelerating against braking trips in 0.5 s
    self.assertIsNone(first_lost([(True, -1.5, LOST_LEAD_ARMING_FRAMES + 300)]))
    slow = first_lost([(True, -1.5, LOST_LEAD_ARMING_FRAMES), (True, -0.5, 200)])
    self.assertEqual(slow, LOST_LEAD_ARMING_FRAMES + round(LOST_LEAD_TIME / DT_CTRL) - 1)
    fast = first_lost([(True, -1.5, LOST_LEAD_ARMING_FRAMES), (True, 1.0, 200)])
    self.assertEqual(fast, LOST_LEAD_ARMING_FRAMES + round(0.5 * LOST_LEAD_TIME / DT_CTRL) - 1)
    # Low-speed stop flare (-0.8 vs -1.5 at 3 m/s) does not false-trip
    self.assertIsNone(first_lost([(True, -0.8, LOST_LEAD_ARMING_FRAMES + 200)], accel=-1.5, v_ego=3.0, v_cruise=15.0))
