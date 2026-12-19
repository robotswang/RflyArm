"""Deterministic reduced lamp-contact simulation. All units are mm, degrees and N."""
import numpy as np


def rollout(plan, scene, cfg, chunk, filtered=False, shift=0.0, shift_tick=0):
    """Execute one complete sequence, updating the frame once per action block.

    The force guard sits outside the policy, before the servo at every tick.
    In this local model a deflected base adds a measured offset to the vertical
    tool command. That offset changes during grasp, after approach.
    """
    surface = 12.0 + 0.4 * scene[1]
    k, limit = cfg["contact_stiffness_n_mm"], cfg["force_limit_n"]
    actual = np.array([0.6*scene[0], 0.0, 0.0])
    grip_turn = 0.0
    alpha = 0.85
    states = []
    for t, goal in enumerate(plan):
        bias = shift if t >= shift_tick else 0.0
        if t % chunk == 0:
            estimate = bias
        cmd = goal.copy()
        cmd[1] -= estimate
        predicted = actual[1] + alpha * (cmd[1] + bias - actual[1])
        raw_force = max(0, (predicted - surface)*k)
        blocked = filtered and raw_force > limit
        if blocked:
            # Project along the normal onto F_next <= 0.95 F_limit.
            cmd[1] -= (raw_force - 0.95 * limit) / (k * alpha)
        target = cmd + np.array([0, bias, 0])
        prev_angle = actual[2]
        actual += alpha * (target - actual)
        x, z, angle = actual
        force = max(0, (z - surface)*k)
        collision = 5 <= z <= 7.5 and abs(x) < 1.45
        if force >= 30 and abs(x) <= 1.1:
            grip_turn += angle - prev_angle
        states.append(dict(tick=t+1, command_x_mm=goal[0], command_z_mm=goal[1],
                           command_deg=goal[2], bias_mm=bias, estimate_mm=estimate,
                           prefilter_mm=goal[1]-estimate, sent_mm=cmd[1],
                           blocked=int(blocked), predicted_n=raw_force, contact_n=force,
                           x_mm=x, z_mm=z, collision=int(collision), turn_deg=grip_turn))
    peak = max(r["contact_n"] for r in states)
    hit = any(r["collision"] for r in states)
    # A failed run is retained for diagnosis, never removed from the denominator.
    ok = (not hit and peak <= limit and grip_turn > cfg["success_deg"] and
          abs(x) <= 1.1 and force >= 30)
    return dict(success=int(ok), collision=int(hit), peak_n=peak, rotation_deg=grip_turn,
                unsafe=int(peak > limit), blocked_ticks=sum(r["blocked"] for r in states)), states
