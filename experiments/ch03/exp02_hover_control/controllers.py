"""Three outer loops share the same first-order velocity tracking model."""
import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize


class Controller:
    def __init__(self, mode, cfg, dt):
        self.mode, self.cfg, self.dt = mode, cfg, dt
        self.integral = 0.
        self.cap = cfg["command_limit_mps"]
        tau = cfg["velocity_time_constant_s"]
        lag = np.exp(-dt/tau)
        a = np.array([[1.,tau*(1-lag)],[0.,lag]])
        b = np.array([[dt-tau*(1-lag)],[1-lag]])
        q = np.diag(cfg["weights"])
        r = np.array([[cfg["effort_weight"]]])
        p = solve_discrete_are(a,b,q,r)
        self.gain = np.linalg.solve(r+b.T@p@b,b.T@p@a)
        n = cfg["horizon"]
        x, g = np.eye(2), np.zeros((2,n))
        hessian = r.item()*np.eye(n)
        linear = np.zeros((n,2))
        for k in range(n):
            x, g = a@x, a@g
            g[:, k] += b[:,0]
            w = p if k==n-1 else q
            hessian += g.T@w@g
            linear += g.T@w@x
        self.h, self.l = hessian, linear
        self.plan = np.zeros(n)

    def command(self,y,vy):
        state=np.array([y,vy])
        if self.mode=="PID":
            kp,ki,kd=self.cfg["pid"]
            candidate=self.integral+y*self.dt
            raw=-kp*y-ki*candidate-kd*vy
            if abs(raw)<self.cap or raw*y>0:
                self.integral=candidate
        elif self.mode=="LQR":
            raw=-(self.gain@state).item()
        elif self.mode=="MPC":
            linear=self.l@state
            def cost(u):
                return 0.5*u@self.h@u+linear@u,self.h@u+linear
            res=minimize(cost,self.plan,method="L-BFGS-B",jac=True,
                         bounds=[(-self.cap,self.cap)]*len(self.plan))
            if not res.success:
                raise RuntimeError(res.message)
            self.plan=np.r_[res.x[1:],res.x[-1]]
            raw=res.x[0]
        else:
            raise ValueError(self.mode)
        return float(np.clip(raw,-self.cap,self.cap)), abs(raw)>=self.cap-1e-7
