"""GPS dropout mask generation for simulated trips."""

import random


def generate_dropout_flags(trip_length, gps_dropout_prob, dropout_duration=1):
    """
    Build per-timestep GPS dropout indicators.

    - dropout_duration <= 1: i.i.d. Bernoulli with probability gps_dropout_prob each step.
    - dropout_duration > 1: fixed-length outage bursts; p_drop is burst-start probability when eligible.
    """
    flags = [False] * trip_length
    if gps_dropout_prob <= 0.0 or trip_length == 0:
        return flags

    if dropout_duration <= 1:
        for t in range(trip_length):
            flags[t] = random.random() < gps_dropout_prob
        return flags

    t = 0
    cooldown = 0
    while t < trip_length:
        if cooldown > 0:
            cooldown -= 1
            t += 1
            continue
        if random.random() < gps_dropout_prob:
            end = min(trip_length, t + dropout_duration)
            for k in range(t, end):
                flags[k] = True
            t = end
            cooldown = 1
        else:
            t += 1
    return flags
