"""One synchronous physics, render and ROS schedule for all flight scenarios."""

from __future__ import annotations

from simulation.config import RENDER_INTERVAL


def run_loop(
    app, sim, scene, *, dt, vehicle, ros, cameras, markers, rotors, lidar=None, lidar_tf=None,
    stop_requested=None, manager=None,
):
    """Issue commands before each physics step, then publish the resulting state."""

    step = 0
    while app.is_running() and not (stop_requested and stop_requested()):
        if ros is not None:
            ros.process_commands()
            if manager is not None and not manager.advance_requested():
                continue
            ros.process_task_commands()
            ros.update_arm_trajectory(dt)
        vehicle.update(dt)
        scene.write_data_to_sim()
        rotors.advance(vehicle.dynamics.last_applied, dt)
        sim.step(render=False)
        scene.update(dt)
        step += 1
        render_due = step % RENDER_INTERVAL == 0
        if render_due:
            cameras.sync_for_render()
            markers.update_ceiling(scene)
            markers.update_arm(vehicle)
            # Fabric does not advance between rendering and publication. Reuse
            # this render's measured body pose for the lidar mount and TF.
            pose = rotors.sync_to_usd()
            if lidar is not None:
                lidar.sync_to_usd(pose)
            sim.render()
            if lidar is not None:
                lidar.ensure_render_update()
        if manager is not None:
            manager.publish(dt)
        elif ros is not None:
            ros.publish_states(sim_time_ns=round(step * dt * 1_000_000_000), dt=dt)
        if lidar_tf is not None and render_due:
            lidar_tf.publish(pose)
