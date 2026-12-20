"""Fly piecewise-polynomial plans in the standard Isaac Sim scene via ROS 2."""
import numpy as np
from geometry_msgs.msg import TwistStamped
from planning import esdf


def xyz(v):
    return np.array([v.x,v.y,v.z])


def launch(sim, cfg, start, goal):
    # Locate the goal before moving the robot. Axes are parallel, so the
    # translation cancels for velocities, errors and Euclidean distances.
    sim.reset(seed=cfg["seed"])
    socket=next(item["position_m"] for item in sim.data["/ground_truth/objects"]["objects"]
                if item["id"]=="ceiling_socket")
    origin=np.asarray(socket)-[0.,0.,cfg["below_socket_m"]]-goal
    cfg.update(socket_map_m=socket,origin_map_m=origin.tolist())
    sim.reset(seed=cfg["seed"],initial_pose=[*(start+origin).tolist(),0.,0.,0.,1.])
    sim.publish("/task/command",{"action":"takeoff"})
    sim.step(1)
    if not sim.data["/task/states"]["takeoff_enabled"]:
        raise RuntimeError("Takeoff not acknowledged")
    return origin


def follow(sim, cfg, origin, trace, boxes, phase, rows):
    """Velocity feedforward with position and velocity feedback, then settle."""
    dt=sim.status["dt"]
    steps=cfg["control_steps"]
    t=trace[:,0]-trace[0,0]
    xyz_ref=trace[:,1:4]
    vel_ref=np.gradient(xyz_ref,t,axis=0,edge_order=2)
    vel_ref[[0,-1]]=0.
    room=np.array(cfg["room_m"])

    def interp(array, clock):
        return np.array([np.interp(clock,t,x) for x in array.T])

    def state():
        pose=sim.data["/drone/pose"]
        return pose.header.stamp,xyz(pose.pose.position)-origin,xyz(sim.data["/drone/velocity"].twist.linear)

    tick=0
    while tick*dt < t[-1]+cfg["settle_timeout_s"]:
        stamp,p,v=state()
        clock=tick*dt
        ref=interp(xyz_ref,clock)
        target=interp(vel_ref,clock)
        ff=interp(vel_ref,clock+cfg["lead_s"]+0.5*steps*dt)
        cmd=ff+cfg["position_gain"]*(ref-p)+cfg["velocity_damping"]*(target-v)
        cmd*=min(1.,cfg["speed_mps"]/max(np.linalg.norm(cmd),1e-9))
        msg=TwistStamped()
        msg.header.frame_id="map"
        msg.header.stamp=stamp
        msg.twist.linear.x,msg.twist.linear.y,msg.twist.linear.z=cmd.tolist()
        sim.publish("/drone/cmd_vel",msg)
        sim.step(steps)
        tick+=steps
        _,measured,velocity=state()
        desired=interp(xyz_ref,tick*dt)
        error=np.linalg.norm(desired-measured)
        clearance=esdf(measured,boxes,room)[0]-cfg["radius_m"]
        speed=np.linalg.norm(velocity)
        q=sim.data["/drone/pose"].pose.orientation
        tilt=np.degrees(np.arccos(np.clip(1-2*(q.x*q.x+q.y*q.y),-1.,1.)))
        rotor=sim.data["/drone/rotor_states"]
        lift=sum(rotor["thrust_n"])
        if not np.all(np.isfinite([error,clearance,speed,lift,tilt])):
            raise RuntimeError("Invalid measured flight state")
        if sim.data["/task/states"]["angular_limit_latched"]:
            raise RuntimeError("ROS flight envelope exceeded")
        vectors={f"{key}_{axis}":value for key,vec in (
            ("before_m",p),("cmd_mps",cmd),("ref_m",desired),
            ("actual_m",measured),("actual_map_m",measured+origin),("vel_mps",velocity))
                 for axis,value in zip("xyz",vec)}
        rows.append(dict(phase=phase,episode=sim.status["episode_id"],step=sim.status["step"],
                         t_s=(sim.status["step"]-1)*dt,phase_time_s=tick*dt,
                         error_m=error,clearance_m=clearance,speed_mps=speed,
                         tilt_deg=tilt,thrust_n=lift,saturated=int(any(rotor["saturated"])),**vectors))
        if (tick*dt>=t[-1] and error<cfg["target_tolerance_m"]
                and speed<cfg["target_speed_mps"]):
            return measured
    raise RuntimeError(f"Could not settle at {phase}: error={error:.3f} m, speed={speed:.3f} m/s")
