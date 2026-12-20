"""Closed-loop flight with equivalent ceiling pressure and compliant support."""
from math import exp, hypot
from common.flight import takeoff, state, advance
from xml.etree import ElementTree as ET
from rflyarm.core.assets import URDF_PATH


def robot_mass():
    tree = ET.parse(URDF_PATH)
    return sum(float(x.get("value")) for x in tree.findall("link/inertial/mass"))


def run_case(sim, cfg, name, seal):
    mass = cfg["mass_kg"]
    weight, dt = 9.81*mass, cfg["dt_s"]
    target_load = weight * cfg["support_fraction"]
    proof = cfg["proof_factor"] * target_load
    preload = cfg["preload_n"]
    # z=0 when the extended suction head first touches a horizontal virtual pad.
    # The pad is offset from the bulb, so no rigid scene contact is introduced.
    x_ref, y_ref, z_ref = -.35, -.10, 7.4
    ticks = takeoff(sim, cfg, [x_ref+.06, y_ref, z_ref-cfg["hover_gap_m"]])
    pressure, demand = 0., 0.
    phase, entered, dwell, passed = "hover", 0., 0., False
    events = [dict(case=name, t_s=0., phase=phase, reason="start")]
    samples = []

    def switch(new, reason):
        nonlocal phase, entered, dwell
        phase, entered, dwell = new, t, 0.
        events.append(dict(case=name, t_s=t, phase=new, reason=reason))

    for idx in range(int(cfg["timeout_s"]/dt)):
        t = idx * dt
        elapsed = t-entered
        base, actual = state(sim)
        x, y, z = base - [x_ref, y_ref, z_ref]
        lateral = hypot(x, y)
        vel, rotor = actual["vz_mps"], actual["rotor_n"]
        gap = max(0., -z)
        gain = 1 + cfg["wall_gain"] * exp(-(cfg["rotor_offset_m"]+gap)/cfg["decay_m"])
        force = max(0., z*cfg["spring_n_m"]+cfg["damper_ns_m"]*vel) if z >= 0 else 0.
        suction = pressure*1e3*cfg["area_m2"] if z >= 0 else 0.
        support = suction-force
        aero = (gain-1)*rotor
        fz = support + aero
        if abs(fz) > 75. or z > .10 or z < -.45 or lateral > .25:
            raise RuntimeError(f"Pad model outside operating limits at {phase}, z={z:.3f}")
        stable = force > 1 and abs(vel) < .019 and lateral < cfg["alignment_tol_m"]
        latched = phase in ("lock","transfer","hold","unload") and (phase != "lock" or elapsed >= .12)
        samples.append(dict(**actual, external_z_n=fz, air_n=aero, case=name, t_s=t, phase=phase, gap_mm=gap*1000,
                            compression_mm=max(z,0)*1000, speed_mps=vel, lateral_mm=lateral*1000,
                            wall_factor=gain, thrust_eff_n=gain*rotor,
                            pressure_kpa=pressure, vacuum_force_n=suction, reaction_n=force,
                            net_support_n=support, load_target_n=demand, lock_done=int(latched),
                            proof_passed=int(passed)))
        if phase == "hover" and elapsed >= 1.2:
            switch("align","steady_hover")
        elif phase == "align" and lateral < cfg["alignment_tol_m"]:
            switch("approach","centered")
        elif phase == "approach" and z >= 0:
            switch("contact","compression_detected")
        elif phase == "contact":
            dwell = dwell+dt if stable else 0.
            if dwell >= .16:
                switch("lock","stable_contact")
        elif phase == "lock":
            dwell = dwell+dt if latched and stable and suction >= proof else 0.
            if dwell >= cfg["proof_duration_s"]:
                passed = True
                switch("transfer","seal_confirmed")
            elif elapsed >= cfg["lock_timeout_s"]:
                switch("vent","seal_timeout")
        elif phase in ("transfer","hold"):
            if suction < proof or force < .5:
                switch("unload","support_lost")
            elif phase == "transfer" and demand >= target_load and abs(support-target_load) < 2.5:
                switch("hold","load_confirmed")
            elif phase == "hold" and elapsed >= cfg["hold_s"]:
                switch("unload","restore_lift")
        elif phase == "unload" and demand <= 0 and support < .5 and abs(vel) < .025:
            switch("vent","unloaded")
        elif phase == "vent" and pressure < .3 and abs(vel) < .025:
            switch("retreat","released")
        elif phase == "retreat" and abs(gap-cfg["hover_gap_m"]) < .012 and abs(vel) < .03:
            switch("done","hover_restored")
            break

        if phase in ("transfer", "hold"):
            demand = min(target_load, demand + dt*target_load/cfg["load_ramp_s"])
        else:
            demand = max(0., demand - dt*target_load/cfg["load_ramp_s"])
        if demand > 0 and not passed:
            raise RuntimeError("Attempted load transfer without support confirmation")

        # The standard flight controller uses vertical speed gain 5/s. Feed
        # forward the expected lift change. Actual air/pad forces are applied
        # independently through the scene so deviations affect the next frame.
        speed = 0.
        lift_delta = -aero
        if phase in ("hover", "align", "retreat"):
            speed = max(-.15, min(.15, 2.8*(-cfg["hover_gap_m"]-z)))
        elif phase == "approach":
            speed = min(cfg["approach_speed_mps"], .035+1.4*gap)
        else:
            lift_delta += preload - demand*(1+preload/target_load)
        vz = speed + lift_delta/(mass*cfg["vertical_gain"])
        vx = 1.65*((.06 if phase == "hover" else 0.)-x)
        vy = -1.65*y
        pump_on = phase in ("lock", "transfer", "hold", "unload") and z >= 0
        equilibrium = cfg["vacuum_kpa"]*seal if pump_on else 0.
        pressure += (equilibrium-pressure)*(1-exp(-dt/cfg["pump_tau_s"]))
        sim._request("/sim/config", external_force_n=[0., 0., float(fz)])
        advance(sim, ticks, samples[-1], (vx, vy, vz))
    if phase != "done":
        last = samples[-1]
        raise RuntimeError(f"{name} timed out in {phase}. Events={events}, state={last}")
    return samples, events
