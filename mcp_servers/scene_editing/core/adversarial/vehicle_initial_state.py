"""Preserve the recorded body-centre velocity when starting a reference bicycle.

Recorded position and heading need not imply zero rear-axle lateral velocity.
Carry that bounded measured residual into the initial state and relax it smoothly
across one native sample interval. This is a reference reconstruction assumption,
not a calibrated tyre model or physical execution certificate.
"""
import math
import numpy as np
from vehicle_trajectory import sample_xy


def initial_state(times, xy, yaw, size, boundary, acceptance):
    centre = sample_xy(times, xy, [boundary])[0]
    angle = float(np.interp(boundary, times, np.unwrap(yaw)))
    forward = np.array([math.cos(angle), math.sin(angle)])
    wheelbase = .6 * float(size[0])
    before = max(float(times[0]), boundary - .1)
    if before >= boundary:
        # At scene start, measure rear-axle midpoint motion across the first native
        # interval so curved zero-slip arcs do not suffer chord-angle lateral slip errors.
        span = float(times[1] - times[0])
        dyaw = float(np.arctan2(np.sin(yaw[1] - yaw[0]), np.cos(yaw[1] - yaw[0])))
        yaw_rate = dyaw / span
        r0 = np.asarray(xy[0], dtype=float) - (wheelbase / 2) * np.array([math.cos(yaw[0]), math.sin(yaw[0])])
        r1 = np.asarray(xy[1], dtype=float) - (wheelbase / 2) * np.array([math.cos(yaw[1]), math.sin(yaw[1])])
        rear_velocity = (r1 - r0) / span
        mid_angle = float(yaw[0]) + 0.5 * dyaw
        mid_forward = np.array([math.cos(mid_angle), math.sin(mid_angle)])
        mid_left = np.array([-math.sin(mid_angle), math.cos(mid_angle)])
        raw_speed = float(rear_velocity @ mid_forward)
        sinc_inv = (0.5 * dyaw) / math.sin(0.5 * dyaw) if 1e-4 < abs(dyaw) < 1.5 else 1.0
        speed = raw_speed * sinc_inv
        slip = float(rear_velocity @ mid_left)
    else:
        if len(times) >= 4:
            from scipy.interpolate import CubicSpline
            unwrapped = np.unwrap(yaw)
            velocity = np.asarray(CubicSpline(times, xy, axis=0).derivative()(boundary), dtype=float)
            yaw_rate = float(CubicSpline(times, unwrapped).derivative()(boundary))
        else:
            velocity = (centre - sample_xy(times, xy, [before])[0]) / (boundary - before)
            before_angle = float(np.interp(before, times, np.unwrap(yaw)))
            yaw_rate = (angle - before_angle) / (boundary - before)
        left = np.array([-math.sin(angle), math.cos(angle)])
        speed = float(velocity @ forward)
        slip = float(velocity @ left) - wheelbase / 2 * yaw_rate
    if speed < -acceptance['attack_reverse_tolerance_mps']:
        raise ValueError('unsupported_initial_state: recorded motion is reversing')
    if abs(slip) > acceptance['attack_lateral_slip_mps']:
        raise ValueError('unsupported_initial_state: recorded rear-axle lateral slip exceeds policy')
    steering = math.atan(wheelbase * yaw_rate / max(speed, .1))
    if abs(steering) > min(.55, acceptance['attack_steering_rad']):
        raise ValueError('unsupported_initial_state: recorded steering exceeds generator range')
    return dict(rear_xy=centre-wheelbase/2*forward, yaw=angle, speed=max(0., speed),
                steering=steering, lateral_speed_mps=slip, boundary_s=float(boundary),
                relaxation_s=float(np.median(np.diff(times))))


def initial_lateral_velocity(state, time):
    phase = float(np.clip((time-state['boundary_s'])/state['relaxation_s'], 0., 1.))
    smooth = phase**3 * (10. + phase * (-15. + 6. * phase))
    return state['lateral_speed_mps'] * (1. - smooth)
