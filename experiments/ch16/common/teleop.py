"""Keyboard/feedback master and a three-axis ROS 2 slave in the standard scene."""
import numpy as np
from sensor_msgs.msg import JointState
from simulation.robot.arm_kinematics import EndEffectorPose, FlightArmKinematics
from simulation.robot.spec import ACTIVE_JOINT_NAMES


# The grasp target in Chapter 7 is 1 mm beyond the approach datum.
DATUM_M = .563 - .001
WINDUP_RAD = .95
ROLL_RAD = 1.57


def mapped(cfg, master):
    """A bounded three-axis velocity map with a rescaled neutral zone."""
    u = np.clip(master,-1.,1.)
    d = cfg["dead_zone"]
    return np.asarray(cfg["max_rate"])*np.sign(u)*np.maximum(0.,np.abs(u)-d)/(1-d)


def predict_step(cfg, state, reference):
    """Approximate the unreceived motion for display only."""
    q,v = state
    dt = cfg["dt_s"]
    v = reference+(v-reference)*np.exp(-dt/cfg["prediction_response_s"])
    nxt = q+dt*v
    if abs(nxt[0])>cfg["contact_band_mm"] or nxt[1]<cfg["min_press_mm"]:
        nxt[2] = q[2]
    nxt = np.clip(nxt, [-45.,-32.,0.], [45.,3.,35.5])
    return nxt,(nxt-q)/dt


class Slave:
    """Anchored approach, grasp and one wrist stroke. No simulated local plant."""
    def __init__(self, sim, cfg):
        self.sim, self.cfg = sim, cfg
        if not (0 < cfg["dt_s"] <= .1 and 0 <= cfg["dead_zone"] < 1 and
                cfg["duration_s"] >= 3 and cfg["manual_timeout_s"] > 0 and
                min(cfg["max_rate"]) > 0 and cfg["min_press_mm"] > 0 and
                cfg["contact_band_mm"] > 0 and 0 < cfg["success_deg"] < 35.5 and
                cfg["contact_n"] > 0):
            raise ValueError("Check timing, mapping and contact parameters")
        if "/joint_command" not in sim.pubs:
            pub = sim.node.create_publisher(JointState, "/joint_command", 10)
            sim.pubs["/joint_command"] = pub
            sim._wait(lambda: pub.get_subscription_count() == 1, 8, "one joint command subscriber")
        status = sim.reset(seed=cfg["seed"],initial_pose=[*cfg["base_m"],0.,0.,0.,1.])
        self.steps = round(cfg["dt_s"]/status["dt"])
        if self.steps < 1 or abs(self.steps*status["dt"]-cfg["dt_s"])>1e-8:
            raise ValueError("dt_s must be a positive integer multiple of the simulation step")
        self.ik = FlightArmKinematics(position_tolerance_m=1e-5, pitch_tolerance_rad=1e-4)
        self.ik.set_pitch_offset(sim.data["/arm/ee_pos"].data[3]-self.ik.forward_raw(self.joints()).pitch)
        self.seed = np.array([0.,.5056,.3285,.8896,ROLL_RAD])
        self.ref = np.array(cfg["start"],dtype=float)
        self.close = False
        self.hold = None
        self.contact_frames = 0
        self.twist_start = None
        # Keep the fingers below the bulb until the wrist has reached its roll.
        clearance = self.ref.copy()
        clearance[1] = -50.
        self.send(self.solve(clearance),1.)
        for _ in range(4):
            sim.step(round(.4/status["dt"]))
        self.send(self.solve(self.ref),1.)
        sim.step(round(.4/status["dt"]))
        self.q,self.force = self.observe()
        if np.linalg.norm(self.q[:2]-self.ref[:2]) > 5.:
            raise RuntimeError(f"Initial TCP failed to settle: {self.q} vs {self.ref}")

    def joints(self):
        js = self.sim.data["/joint_states"]
        return np.array([js.position[js.name.index(name)] for name in ACTIVE_JOINT_NAMES])

    def solve(self, reference):
        x,z,turn = reference
        # Match the calibrated windup -> grasp stroke, including fixed roll.
        goal = EndEffectorPose(.001*x, .2, DATUM_M+.001*z, WINDUP_RAD+np.deg2rad(turn), ROLL_RAD)
        self.seed = self.ik.solve_continuous(goal,self.seed)
        return self.seed

    def send(self, joints, grip):
        msg = JointState()
        msg.name = [*ACTIVE_JOINT_NAMES, "gripper"]
        msg.position = [*joints.tolist(),float(grip)]
        self.sim.publish("/joint_command",msg)

    def observe(self):
        task = self.sim.data["/task/states"]
        if not task["platform_locked"]:
            raise RuntimeError("Teleoperation requires the fixed base")
        xyz = self.sim.data["/arm/ee_pos"].data
        q = np.array([1000.*xyz[0],1000.*(xyz[2]-DATUM_M),180.-float(task["progress_deg"])])
        force = sum(h["normal_force_n"] for h in self.sim.data["/contact/states"]["contacts"]
                    if any("gripper" in a.lower() for a in h["actors"])
                    and any(a.endswith("/target_bulb/Bulb") for a in h["actors"]))
        if not np.isfinite([*q,force]).all():
            raise RuntimeError("Non-finite feedback")
        return q,force

    def tick(self, cmd, active, fixture=None):
        cfg,sim = self.cfg,self.sim
        q = self.q
        dt = cfg["dt_s"]
        limited = False
        before = self.ref.copy()
        if active:
            self.hold = None
            # Suppress reference wind-up when the contact prevents progress.
            proposal = self.ref + dt*cmd
            proposal[:2] = np.clip(proposal[:2],q[:2]-5.,q[:2]+5.)
            proposal = np.clip(proposal,[-45.,-32.,0.],[45.,3.,35.5])
            if fixture:
                proposal,limited = fixture(cfg,q,proposal)
            if abs(q[0]) <= cfg["contact_band_mm"] and q[1] >= cfg["min_press_mm"]:
                self.close = True
            if q[1] < -2. or abs(q[0]) > 6.:
                self.close = False
            loaded = self.close and self.force >= cfg["contact_n"]
            self.contact_frames = self.contact_frames+1 if loaded else 0
            if self.contact_frames < 3:
                proposal[2] = self.ref[2]
            else:
                # Limit the pitch rate to the standard arm trajectory speed.
                max_turn = np.rad2deg(.65)*dt
                proposal[2] = np.clip(proposal[2],before[2]-max_turn,before[2]+max_turn)
                if self.twist_start is None and proposal[2]>before[2]:
                    self.twist_start = q[2]
            self.ref = proposal
            grip = -1. if self.close else 1.
            # Interpolate pitch changes in TCP space. Jointwise speed clipping
            # on large jumps would move the TCP laterally during the stroke.
            count = min(5,self.steps) if abs(before[2]-self.ref[2])>1e-8 else 1
            for i in range(1,count+1):
                end = self.steps*i//count
                target = self.solve(before+(self.ref-before)*(end/self.steps))
                self.send(target,grip)
                status = sim.step(end-self.steps*(i-1)//count)
        else:
            # Brake locally, bypassing the delayed command queue. The physics
            # keeps running so settling during the stop is still measurable.
            if self.hold is None:
                js = sim.data["/joint_states"]
                grip = np.clip(js.position[js.name.index("gripper")],-1.,1.)
                self.hold = (np.clip(self.joints(),self.ik.lower_limits,self.ik.upper_limits), grip)
            target,grip = self.hold
            self.ref = np.clip([*q[:2],np.rad2deg(self.ik.forward(target).pitch-WINDUP_RAD)],
                               [-45.,-32.,0.],[45.,3.,35.5])
            self.contact_frames = 0
            self.send(target,grip)
            status = sim.step(self.steps)
        self.q,self.force = self.observe()
        x,z,angle = self.q
        progress = angle-self.twist_start if self.twist_start is not None else 0.
        feedback = dict(episode=status["episode_id"],step=status["step"],
                        pitch_rad=self.ik.forward(target).pitch, twist_deg=progress,
                        target_x_mm=self.ref[0],target_z_mm=self.ref[1],wrist_rad=target[-1],
                        grip_cmd=grip, x_mm=x,z_mm=z,angle_deg=angle,force_n=self.force,
                        success=int(abs(x)<=cfg["contact_band_mm"] and z>=cfg["min_press_mm"]
                                    and self.force>=cfg["contact_n"] and progress>=cfg["success_deg"]))
        return (self.q,(self.q-q)/dt),limited,feedback


def manual_display(cfg, title, step):
    """step(k, master_vector, event) returns the state that may be displayed."""
    import tkinter as tk
    from tkinter import font
    from rflyarm.experiment import chinese_font

    win = tk.Tk()
    family = chinese_font(font.families(win), font.nametofont("TkDefaultFont").actual("family"))
    win.title(title)
    win.resizable(False,False)
    canvas = tk.Canvas(win,width=816,height=490,bg="#f5f9fb",highlightthickness=0)
    canvas.pack()
    keys = set()
    events = []
    timer = None
    def finish():
        if timer is not None:
            win.after_cancel(timer)
        win.destroy()
    win.protocol("WM_DELETE_WINDOW",finish)
    controls = {"space":"stop","r":"reset","m":"manual","g":"request","Return":"confirm"}
    labels = {"manual":"手动","shared":"共享","pending":"等待确认","halted":"急停锁存","idle":"待授权"}
    def key(event):
        k = event.keysym
        if k=="Escape":
            finish()
            return
        if k not in keys and k in controls:
            events.append(controls[k])
        keys.add(k)
    def loss(_):
        keys.clear()
        events[:] = ["stop"]
    win.bind("<KeyPress>",key)
    win.bind("<KeyRelease>",lambda e: keys.discard(e.keysym))
    win.bind("<FocusOut>",loss)
    canvas.focus_set()
    def write(x,y,s,size=12,color="#264459"):
        canvas.create_text(x,y,text=s,font=(family,size),fill=color,anchor="w")
    def tick(k):
        nonlocal timer
        canvas.delete("all")
        action = np.array([int(a in keys)-int(b in keys)
                           for a,b in [("d","a"),("w","s"),("e","q")]],float)
        event = "stop" if "stop" in events else (events[0] if events else "")
        events.clear()
        show,mode = step(k,action,event)
        x,z,theta = show
        write(24,25,title,15)
        write(24,58,f"仿真时间 {k*cfg['dt_s']:.2f} s     {labels[mode]}     X {x:+.2f} mm    Z {z:+.2f} mm    旋拧 {theta:.1f}°")
        if "width_mm" in cfg:
            z0 = -cfg["max_depth_mm"]*7
            w = cfg["width_mm"]*7
            w2 = w+32*7*cfg["slope"]
            canvas.create_polygon(408-w,z0+136,408+w,z0+136,408+w,136,408+w2,360,
                                  408-w2,360,408-w,136,fill="#d4f2ea")
        canvas.create_line(70,136,746,136,fill="#708fa1",dash=(3,4))
        canvas.create_line(408,82,408,365,fill="#328c73",dash=(3,4))
        canvas.create_rectangle(388,105,428,133,fill="#264459")
        canvas.create_rectangle(408-7*cfg["contact_band_mm"],133,408+7*cfg["contact_band_mm"],139,fill="#199572")
        cx,cy = 408+7*x,136-7*z
        color = "#ba3d28" if mode=="halted" else "#086c80"
        canvas.create_oval(cx-10,cy-10,cx+10,cy+10,fill=color,outline="white")
        canvas.create_line(cx,cy,cx+24*np.cos(np.deg2rad(theta)),cy-24*np.sin(np.deg2rad(theta)),fill=color,width=3)
        write(22,380,f"目标  |X| ≤ {cfg['contact_band_mm']} mm，Z ≥ {cfg['min_press_mm']} mm，旋拧 ≥ {cfg['success_deg']}°")
        write(22,410,"A/D 左右　W/S 压入或退出　E/Q 正反旋拧　空格 急停　R 解锁后按 M 手动接管")
        write(22,442,"G 请求共享　Enter 确认　M 切回手动　Esc 结束并保存" if "width_mm" in cfg else "Esc 结束并保存。显示采用所选的延迟或预测模式。")
        if (k+1)*cfg["dt_s"] >= cfg["manual_timeout_s"]:
            timer = win.after(300,finish)
        else:
            timer = win.after(round(1000*cfg["dt_s"]),lambda: tick(k+1))
    tick(0)
    win.mainloop()
