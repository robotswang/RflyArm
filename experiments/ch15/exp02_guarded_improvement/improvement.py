"""Bounded numerical policy improvement with untouched validation blocks."""
import numpy as np
from experiments.ch07.exp03_acceptance_gate.statistics_analysis import evaluate, interval


def draw(seed, n, cfg):
    rng=np.random.default_rng(seed)
    weak=rng.random(n)<cfg["low_friction_fraction"]
    return dict(mu=np.where(weak,rng.uniform(.34,.43,n),rng.uniform(.47,.57,n)),
                resistance=rng.uniform(.76,.95,n), impact=rng.uniform(1.30,1.96,n),
                lag=rng.uniform(.08,.25,n))


def assess(load, data, cfg):
    """One twist in a simplified friction-limited contact, with transient impact."""
    capacity=data["mu"]*cfg["radius_m"]*load
    slip=np.maximum(0.,1.-capacity/data["resistance"])
    angle=cfg["command_deg"]*np.maximum(0.,1.-4*slip)
    duration=data["lag"]+cfg["command_deg"]/cfg["speed_deg_s"]+slip
    peak=data["impact"]*load
    late=duration>cfg["deadline_s"]
    unsafe=late|(peak>cfg["gates"]["max_contact_n"])
    success=angle>cfg["success_deg"]
    ci=interval(int(success.sum()),len(angle),cfg["confidence"])
    gate=evaluate(ci,int(unsafe.sum()),float(peak.max()),int(late.sum()),cfg["gates"])
    return {**data,"angle_deg":angle,"duration_s":duration,"peak_n":peak,"success":success,
            "unsafe":unsafe,"late":late},gate


def propose(current, radius, experience, cfg):
    """Only use the discovery failures; verification outcomes never train a proposal."""
    violations=experience["unsafe"]
    misses=~experience["success"]
    if violations.any():
        excess=np.maximum(0.,experience["peak_n"][violations]-cfg["gates"]["max_contact_n"])
        delta=-max(cfg["min_step_n"],float(excess.mean()))
    elif misses.any():
        gap=cfg["success_deg"]-experience["angle_deg"][misses]
        delta=max(cfg["min_step_n"],cfg["gain_n_per_deg"]*float(np.mean(gap)))
    else:
        delta=0.
    return float(np.clip(current+np.clip(delta,-radius,radius),*cfg["bounds_n"]))


def experiment(cfg):
    low,high=cfg["bounds_n"]
    if not (0<low<=cfg["initial_n"]<=high and 0<cfg["min_step_n"]<=cfg["trust_n"]
            and cfg["rounds"]>=1 and min(cfg["feedback_n"],cfg["validation_n"],cfg["test_n"])>0
            and 0<=cfg["low_friction_fraction"]<=1 and cfg["speed_deg_s"]>0
            and 0<cfg["success_deg"]<cfg["command_deg"] and cfg["radius_m"]>0):
        raise ValueError("Check force bounds, angular parameters and split sizes")
    streams=np.random.SeedSequence(cfg["seed"]).spawn(2*cfg["rounds"]+1)
    # Paired scenarios for policies within a round. Holdout is touched only at the end.
    rounds=[]
    evidence=[]
    review=[]
    def log(data,split,mode,k,role,force):
        obs,summary=assess(force,data,cfg)
        review.append(dict(branch=mode,iteration=k,split=split,policy=role,force_n=force,**summary))
        evidence.extend(dict(branch=mode,iteration=k,split=split,policy=role,sample=i,force_n=force,
                             **{key:values[i] for key,values in obs.items()}) for i in range(len(obs["mu"])))
        return obs,summary
    policies={"gated":cfg["initial_n"],"no_gate":cfg["initial_n"]}
    radius=cfg["trust_n"]
    for i in range(cfg["rounds"]):
        k=i+1
        feedback=draw(streams[2*i],cfg["feedback_n"],cfg)
        validation=draw(streams[2*i+1],cfg["validation_n"],cfg)
        for mode,current in policies.items():
            bounded=radius if mode=="gated" else cfg["trust_n"]
            obs,_=log(feedback,"feedback",mode,k,"incumbent",current)
            proposal=propose(current,bounded,obs,cfg)
            _,before=log(validation,"validation",mode,k,"incumbent",current)
            _,test=log(validation,"validation",mode,k,"candidate",proposal)
            failed=[s for s in ("success_ok","safety_ok","force_ok","timing_ok") if not test[s]]
            better=test["k"]>before["k"] or (test["k"]==before["k"] and proposal<current)
            if proposal==current:
                decision="keep"
            elif mode=="no_gate":
                decision="unchecked"
            elif test["passed"] and better:
                decision="accept"
            else:
                decision="rollback"
                radius=max(cfg["min_step_n"],radius*.5)
            # The incumbent stays immutable until the gate and benefit check are complete.
            if decision in ("unchecked","accept"):
                policies[mode]=proposal
            rounds.append(dict(branch=mode,iteration=k,before_n=current,proposal_n=proposal,
                               after_n=policies[mode],radius_n=bounded,feedback_failures=int((~obs["success"]).sum()),
                               feedback_unsafe=int(obs["unsafe"].sum()),improvement=better,decision=decision,
                               rejected_by=",".join(failed) or ("none" if better else "no_gain"),**test))
    holdout=draw(streams[-1],cfg["test_n"],cfg)
    for mode,current in policies.items():
        log(holdout,"test",mode,cfg["rounds"],"final",current)
    return rounds,review,evidence
