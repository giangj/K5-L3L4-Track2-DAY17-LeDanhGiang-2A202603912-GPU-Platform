"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queue backlog, arrival rate trend, and cold-start lead time."""
    cap = max(1e-6, obs.capacity)
    current = obs.ready + obs.starting
    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    prev_run = mem.get("prev_run", obs.running)

    if prev_t is None:
        inst_rate = float(obs.running + obs.waiting)
        rate_ema = inst_rate
        slope = 0.0
    else:
        dt = max(1.0, obs.t - prev_t)
        saturated = (obs.waiting > 0 and prev_w > 0)
        avg_served = obs.ready * cap if saturated else max(float(obs.running), 0.5 * (obs.running + prev_run))
        inst_rate = max(0.0, avg_served + (obs.waiting - prev_w) / dt)
        if obs.waiting == 0:
            inst_rate = max(inst_rate, float(obs.running))
        prev_ema = mem.get("rate_ema", inst_rate)
        alpha = 0.7 if inst_rate >= prev_ema else 0.35
        rate_ema = alpha * inst_rate + (1.0 - alpha) * prev_ema
        slope = max(0.0, (rate_ema - prev_ema) / dt)

    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting
    mem["prev_run"] = obs.running
    mem["rate_ema"] = rate_ema

    # Project arrivals over half a cold-start horizon (capped) plus queue drain pressure.
    lead_s = min(obs.cold_s * 0.5, 15.0)
    lam_proj = rate_ema + slope * lead_s
    drain_horizon = max(float(DECIDE_EVERY), min(10.0, obs.cold_s * 0.5))
    drain_rate = obs.waiting / drain_horizon
    headroom = 1.0 if (obs.waiting > 0 or rate_ema > obs.ready * cap * 0.85) else 0.0
    raw_desired = max(MIN_WORKERS, min(MAX_WORKERS, math.ceil((lam_proj + drain_rate) / cap + 0.1 * headroom)))

    # Prevent premature scale-down while queue is non-empty or within cooldown window.
    window = max(15.0, min(35.0, obs.cold_s))
    recs = mem.setdefault("recs", [])
    recs.append((obs.t, raw_desired))
    mem["recs"] = recs = [(t, d) for t, d in recs if obs.t - t <= window]

    desired = raw_desired
    if desired < current:
        desired = max(desired, max(d for _, d in recs))
        if obs.waiting > 0:
            desired = max(desired, current)
    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
