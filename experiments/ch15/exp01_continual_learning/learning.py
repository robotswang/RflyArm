"""Continual contact-force regression on three sequential, labeled tasks."""
import numpy as np

NAMES = {"grasp":"抓取", "press":"按压", "bulb":"换灯"}
METHODS = {"plain":"顺序学习", "regularize":"重要性正则", "replay":"经验回放", "heads":"独立模块"}


def batch(task, count, seed, cfg):
    """Features: known task ID, normalized load, size and compliance."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(-1, 1, size=(count,3))
    task_id = np.eye(len(NAMES))[list(NAMES).index(task)]
    x = np.column_stack([np.ones(count), np.tile(task_id,(count,1)), z])
    bias,*weights = cfg["teacher_n"][task]
    optimum = bias + z @ np.asarray(weights)
    if not np.all(optimum > 0):
        raise ValueError("Teacher forces must be positive")
    label = optimum + rng.normal(0,cfg["label_noise_n"],count)
    tracking = 1 + rng.uniform(-.035,.035,count)
    return x,label,optimum,tracking


def learn(method, order, train, test, cfg):
    """Online diagonal consolidation, bounded exemplar memory, or routed heads."""
    rng = np.random.default_rng(cfg["seed"]+500)
    d = train[order[0]][0].shape[1]
    theta = np.zeros(d)
    importance = np.zeros(d)
    heads, memory = {}, []
    stats, trials = [], []
    for stage,task in enumerate(order,1):
        x,y,*_ = train[task]
        if method=="heads":
            theta = np.zeros(d)
        if method=="replay":
            subset = rng.choice(len(y),cfg["memory_per_task"],replace=False)
            memory.append((x[subset],y[subset]))
        penalty = cfg["regularization"]*importance if method=="regularize" else np.zeros(d)
        old = theta.copy()
        for _ in range(cfg["updates"]):
            delta = x.T @ (x@theta-y)/len(y)
            if method=="replay":
                for xx,yy in memory[:-1]:
                    delta += xx.T @ (xx@theta-yy)/len(yy)
                delta /= stage
            theta -= cfg["learning_rate"]*(delta + penalty*(theta-old))
        if not np.isfinite(theta).all():
            raise ValueError("Diverged; reduce learning rate or regularization")
        importance += np.mean(x*x,axis=0)
        if method=="heads":
            heads[task]=theta.copy()
        stats.append(dict(method=method,stage=stage,task=task,parameters=d*(stage if method=="heads" else 1),
                          memory_samples=sum(len(yy) for _,yy in memory),
                          **{f"w{i}":v for i,v in enumerate(theta)}))
        for evaluated in order[:stage]:
            xx,_,required,tracking = test[evaluated]
            command=np.clip(xx@heads.get(evaluated,theta),0,cfg["force_cap_n"])
            measured=command*tracking
            for i,(target,u,actual) in enumerate(zip(required,command,measured)):
                relative=(actual-target)/target
                trials.append(dict(method=method,stage=stage,new_task=task,task=evaluated,
                                   sample=i,target_n=target,command_n=u,feedback_n=actual,
                                   relative_error=relative,success=int(abs(relative)<=cfg["tolerance"])))
    return stats,trials


def evaluate(cfg):
    order=cfg["order"]
    if len(order)!=len(NAMES) or set(order)!=set(NAMES):
        raise ValueError("Require each task exactly once")
    if not (0<cfg["memory_per_task"]<=cfg["train_count"] and cfg["test_count"]>0 and cfg["updates"]>0
            and 0<cfg["tolerance"]<1 and cfg["learning_rate"]>0 and cfg["regularization"]>=0
            and cfg["force_cap_n"]>0 and cfg["label_noise_n"]>=0):
        raise ValueError("Invalid optimization, sample or contact configuration")
    # Fixed task-specific splits even if the presentation order changes.
    streams = np.random.SeedSequence(cfg["seed"]).spawn(2*len(NAMES))
    train={t:batch(t,cfg["train_count"],streams[2*i],cfg) for i,t in enumerate(NAMES)}
    test={t:batch(t,cfg["test_count"],streams[2*i+1],cfg) for i,t in enumerate(NAMES)}
    raw,weights,summary,mats=[],[],[],{}
    for method in METHODS:
        params,rows=learn(method,order,train,test,cfg)
        raw.extend(rows)
        weights.extend(params)
        acc=np.full((len(order),len(order)),np.nan)
        for stage in range(1,len(order)+1):
            for j,task in enumerate(order[:stage]):
                acc[stage-1,j]=np.mean([r["success"] for r in rows if r["stage"]==stage and r["task"]==task])
        mats[method]=acc
        prev_best=np.nanmax(acc[:-1,:-1],axis=0)
        acquired={(r["task"],r["sample"]) for r in rows if r["stage"]<len(order)
                  and r["task"]==r["new_task"] and r["success"]}
        retained=sum((r["task"],r["sample"]) in acquired for r in rows
                     if r["stage"]==len(order) and r["success"])
        summary.append(dict(method=method,acquisition=np.diag(acc).mean(),final_new=acc[-1,-1],
                            old_retention=retained/len(acquired) if acquired else None,
                            final_old=acc[-1,:-1].mean(),forgetting=(prev_best-acc[-1,:-1]).mean(),
                            parameters=params[-1]["parameters"],memory_samples=params[-1]["memory_samples"]))
    return raw,weights,summary,mats
