"""3-D RRT and certified polynomial corridors for an axis-aligned teaching room."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import comb


def esdf(p, boxes, extent):
    """Signed point clearance. Exact in free space, negative inside obstacles."""
    xyz=np.atleast_2d(p)
    q=np.abs(xyz[:,None,:]-boxes[:,0])-boxes[:,1]
    to_box=np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(np.max(q,axis=-1),0)
    to_wall=np.minimum(xyz,extent-xyz).min(axis=1)
    return np.minimum(to_wall,to_box.min(axis=1))


def corridor(a,b,boxes,cfg):
    # Distance to a closed set is 1-Lipschitz. Subtract half the sample spacing
    # to certify the full segment, including the gaps between samples.
    length=np.linalg.norm(b-a)
    n=max(1,int(np.ceil(length/cfg["resolution_m"])))
    d=esdf(np.linspace(a,b,n+1),boxes,np.array(cfg["room_m"]))
    return float(d.min()-length/(2*n)-cfg["radius_m"])


def rrt(a,b,boxes,cfg,seed):
    rng=np.random.default_rng(seed)
    extent=np.array(cfg["room_m"])
    margin=cfg["corridor_margin_m"]
    if min(esdf([a,b],boxes,extent))<=cfg["radius_m"]+margin:
        raise ValueError("Start or goal outside free space")
    tree=np.empty((cfg["max_nodes"]+1,3))
    parents=[-1]
    tree[0]=a
    for _ in range(cfg["max_nodes"]):
        x=b if rng.random()<.18 else rng.uniform(0.,extent)
        count=len(parents)
        i=np.argmin(np.linalg.norm(tree[:count]-x,axis=1))
        diff=x-tree[i]
        distance=np.linalg.norm(diff)
        if distance<1.e-9:
            continue
        node=tree[i]+diff*min(1.,cfg["edge_m"]/distance)
        if corridor(tree[i],node,boxes,cfg)<margin:
            continue
        tree[count]=node
        parents.append(i)
        if corridor(node,b,boxes,cfg)<margin:
            continue
        path=[] if np.linalg.norm(node-b)<1.e-8 else [b]
        k=count
        while k!=-1:
            path.append(tree[k].copy())
            k=parents[k]
        path.reverse()
        # Shortcut only if the entire edge still has a certified tube.
        reduced=[path[0]]
        k=0
        while k<len(path)-1:
            k=next(j for j in range(len(path)-1,k,-1)
                   if corridor(reduced[-1],path[j],boxes,cfg)>=margin)
            reduced.append(path[k])
        return np.array(reduced),len(parents)
    raise RuntimeError("RRT exhausted its sample budget")


def split_at(path,fraction):
    lengths=np.linalg.norm(np.diff(path,axis=0),axis=1)
    s=np.r_[0.,np.cumsum(lengths)]
    point=np.array([np.interp(fraction*s[-1],s,xyz) for xyz in path.T])
    return (np.vstack([path[s<fraction*s[-1]-1.e-8],point]),
            np.vstack([point,path[s>fraction*s[-1]+1.e-8]]))


def basis(n,u):
    k=np.arange(n+1)
    return comb(n,k)*(1-u[:,None])**(n-k)*u[:,None]**k


def optimize(knots,boxes,cfg):
    """C2 quintic Bezier spline. Velocities shared, knot acceleration zero."""
    pairs=list(zip(knots[:-1],knots[1:]))
    radii=np.array([corridor(a,b,boxes,cfg) for a,b in pairs])
    if np.any(radii<=0):
        raise ValueError("Nonpositive tube radius")
    dt=np.maximum(.5,np.linalg.norm(np.diff(knots,axis=0),axis=1)/cfg["speed_mps"])
    n=len(knots)-2

    def controls(v):
        velocity=np.vstack([np.zeros(3),v.reshape(n,3),np.zeros(3)])
        left,right=knots[:-1],knots[1:]
        first=velocity[:-1]*dt[:,None]/5
        last=velocity[1:]*dt[:,None]/5
        return np.stack([left,left+first,left+2*first,right-2*last,right-last,right],axis=1)

    def jerk(v):
        p=controls(v)
        # Three-point Gaussian rule integrates squared quadratic jerk exactly.
        u,w=np.polynomial.legendre.leggauss(3)
        vals=basis(2,(1+u)/2)@(60*np.diff(p,n=3,axis=1))
        return (vals*np.sqrt(w[None,:,None]/2)/dt[:,None,None]**2.5).ravel()

    v=np.zeros(3*n)
    if n:
        # Keep each control point inside its segment's convex capsule. The
        # entire curve stays in the hull. Adjacent capsules meet at a waypoint.
        limits=(5/(2*np.sqrt(3)))*radii/dt
        limits=np.repeat(np.minimum(limits[1:],limits[:-1]),3)
        offset=jerk(v)
        mat=np.column_stack([jerk(e)-offset for e in np.eye(3*n)])
        fit=lsq_linear(mat,-offset,bounds=(-limits,limits))
        if not fit.success:
            raise RuntimeError(fit.message)
        v=fit.x
    p=controls(v)
    vel=5*np.diff(p,axis=1)/dt[:,None,None]
    acc=4*np.diff(vel,axis=1)/dt[:,None,None]
    # A common time stretch preserves C2 continuity. Derivative hulls bound
    # speed and acceleration throughout, not only at the report samples.
    amax=min(cfg["accel_mps2"],9.81*np.sin(np.deg2rad(cfg["tilt_deg"])),
             cfg["thrust_n"]/cfg["mass_kg"]-9.81)
    if amax<=0:
        raise ValueError("No hover or acceleration reserve")
    stretch=max(1.,np.linalg.norm(vel,axis=2).max()/cfg["speed_mps"],
                np.sqrt(np.linalg.norm(acc,axis=2).max()/amax))
    return p,dt*stretch,radii


def sample(plan,boxes,cfg,start=0.):
    p,durations,radii=plan
    trace=[]
    for j,(q,d,radius) in enumerate(zip(p,durations,radii)):
        u=np.linspace(0.,1.,1+int(np.ceil(d/cfg["sample_s"])))
        if j:
            u=u[1:]
        xyz=basis(5,u)@q
        velocity=basis(4,u)@(5*np.diff(q,axis=0))/d
        accel=basis(3,u)@(20*np.diff(q,n=2,axis=0))/d**2
        lift=accel+[0.,0.,9.81]
        force=cfg["mass_kg"]*np.linalg.norm(lift,axis=1)
        tilt=np.rad2deg(np.arctan2(np.linalg.norm(lift[:,:2],axis=1),lift[:,2]))
        free=esdf(xyz,boxes,np.array(cfg["room_m"]))-cfg["radius_m"]
        block=np.column_stack([start+u*d,xyz,np.linalg.norm(velocity,axis=1),
                               np.linalg.norm(accel,axis=1),force,tilt,free,
                               np.full_like(u,radius)])
        trace.extend(block)
        start+=d
    return np.array(trace)
