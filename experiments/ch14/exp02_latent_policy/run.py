from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from experiments.ch07.common.ros_session import Session, bootstrap as load_ros
if __name__ == "__main__":
    load_ros(__file__)
from common.twist import Twist
from common.lab import save_csv, report, plt, load_config

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from common.dynamics import Ensemble, collect, objective, options


def learn_policy(model, cfg, rng):
    """Distill a short-horizon planner into a latent feedback policy."""
    states = model.states.reshape(-1,3)
    states = states[model.decode(states)[:,2] <= cfg["target_deg"]+cfg["tolerance_deg"]]
    n, m, h = cfg["imagined_starts"], cfg["choices_per_start"], cfg["imagination_horizon"]
    z = states[rng.integers(len(states),size=n)]
    # Sample slowly changing control sequences; compare only simulated returns.
    actions = rng.random((n,m,1,2)) + .07*rng.standard_normal((n,m,h,2))
    actions = np.clip(actions,0.,1.)
    actions[:,0] = 0.
    sequences = actions.reshape(-1,h,2)
    forecasts = model.imagine(np.repeat(z,m,axis=0),sequences)
    costs = objective(forecasts,sequences,cfg).reshape(n,m)
    best = costs.argmin(axis=1)
    targets = actions[np.arange(n),best,0]
    policy = ExtraTreesRegressor(n_estimators=24,min_samples_leaf=3,n_jobs=1,random_state=cfg["seed"])
    policy.fit(z,targets)
    examples = [dict(index=i,z0=s[0],z1=s[1],z2=s[2],grip=u[0],drive=u[1],
                     selected_cost=costs[i,best[i]],mean_cost=costs[i].mean())
                for i,(s,u) in enumerate(zip(z,targets))]
    return policy, examples


def calibrate(model, policy, cfg, rng):
    # Unseen nominal trajectories only. No threshold tuning on disturbed test outcomes.
    observations = collect(cfg,rng,12)
    z = model.encode(observations[:,:,:3].reshape(-1,3))
    values = model.variance(z,policy.predict(z))
    return float(np.quantile(values,cfg["quantile"])),values


def experiment(rig, model, policy, threshold, cfg):
    rows, summary = [], []
    h, hit = cfg["steps"], cfg["steps"]//3
    for pair in range(1, cfg["test_pairs"] + 1):
        for strategy in ("原策略", "方差门控"):
            x = rig.prepare(cfg["seed"] + pair)
            trial = []
            streak, takeover = 0, False
            for k in range(h):
                # Simulated load-cell bias. The physical contact measurement and
                # the constraint check remain independent of this injection.
                bias = cfg["load_shock_n"] if k >= hit else 0.
                obs = x.copy()
                obs[0] += bias
                z = model.encode(obs[None,:])
                proposed = policy.predict(z)
                variance = float(model.variance(z, proposed)[0])
                high = variance > threshold
                streak = streak+1 if high else 0
                if strategy == "方差门控" and streak >= cfg["max_uncertain_steps"]:
                    takeover = True
                u = proposed[0]
                if takeover:
                    applied, action = np.zeros(2), "request_takeover"
                elif strategy == "方差门控" and high:
                    applied, action = np.array([min(.25,u[0]), 0.]), "unload"
                else:
                    applied, action = u, "execute"
                before = x
                x, state = rig.advance(applied, release=takeover)
                trial.append(dict(pair=pair, condition="偏置" if k>=hit else "常规", strategy=strategy,
                                  step=k+1, t_s=(k+1)*cfg["dt_s"], before_n=before[0],
                                  bias_n=bias, observed_n=obs[0], observed_dps=obs[1],
                                  observed_deg=obs[2], variance=variance, limit=threshold, high=int(high),
                                  proposed_grip=u[0], proposed_drive=u[1], grip=applied[0],
                                  drive=applied[1], action=action, load_n=x[0], angle_deg=x[2],
                                  speed_dps=x[1], **state))
            rows.extend(trial)
            violations = sum(r["peak_n"]>cfg["force_limit_n"] for r in trial)
            summary.append(dict(pair=pair, strategy=strategy,
                                nominal_high=sum(r["high"] for r in trial[:hit]),
                                shifted_high=sum(r["high"] for r in trial[hit:]),
                                overrides=sum(r["action"]!="execute" for r in trial),
                                takeover=int(takeover), peak_n=max(r["peak_n"] for r in trial),
                                violations=violations, final_deg=x[2],
                                success=int(abs(x[2]-cfg["target_deg"])<=cfg["tolerance_deg"]
                                            and not violations and not takeover)))
    return rows, summary


def main():
    cfg = load_config(HERE)
    args = options(HERE,cfg)
    if not (0<cfg["quantile"]<1 and cfg["load_shock_n"]>0 and cfg["max_uncertain_steps"]>=1 and
            cfg["imagined_starts"]>=20 and cfg["choices_per_start"]>1 and 1<=cfg["imagination_horizon"]<=15):
        raise ValueError("Invalid uncertainty or imagination configuration")
    train, fit, calibration = [np.random.default_rng(s) for s in np.random.SeedSequence(cfg["seed"]).spawn(3)]
    model = Ensemble(cfg,train)
    policy,examples = learn_policy(model,cfg,fit)
    threshold,scores = calibrate(model,policy,cfg,calibration)
    cfg["variance_limit"]=threshold
    with Session(attach=args.attach, headless=args.headless, arm_position=cfg["base_m"]) as sim:
        rows,summary = experiment(Twist(sim,cfg), model, policy, threshold, cfg)
    out=HERE/"outputs"
    save_csv(out/"imagination.csv",examples)
    save_csv(out/"calibration.csv",[dict(sample=i,variance=v) for i,v in enumerate(scores)])
    save_csv(out/"policy.csv",rows)
    save_csv(out/"trials.csv",summary)
    model.save(out)
    fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout="constrained")
    a,b,c,d=axes.flat
    a.axhline(1.,ls="--",color="#526b87",label="校准门限")
    c.axhline(cfg["force_limit_n"],ls="--",color="firebrick",label="力上限")
    d.axhspan(cfg["target_deg"]-cfg["tolerance_deg"],cfg["target_deg"]+cfg["tolerance_deg"],
              color="#def2ed",label="终点目标区")
    table=[]
    for strategy,color in (("原策略","#d06828"),("方差门控","#086c80")):
        group = [r for r in summary if r["strategy"]==strategy]
        table.append([strategy, *[sum(r[key] for r in group) for key in (
            "nominal_high","shifted_high","overrides","violations","takeover","success")]])
        path = [r for r in rows if r["strategy"]==strategy and r["pair"]==1]
        t = [r["t_s"] for r in path]
        a.semilogy(t,[max(r["variance"]/max(threshold,1.e-16), 1.e-4) for r in path],
                   color=color,label=strategy)
        b.plot(t,[r["drive"] for r in path],color=color,label=strategy+"旋拧")
        b.plot(t,[r["grip"] for r in path],color=color,ls="--",label=strategy+"夹紧")
        c.plot(t,[r["load_n"] for r in path],color=color,label=strategy)
        c.plot(t,[r["observed_n"] for r in path],color=color,ls=":",label=strategy+"决策读数")
        d.plot(t,[r["angle_deg"] for r in path],color=color,label=strategy)
    for ax,label in zip(axes.flat,["集成方差 / 门限（对数轴）","执行动作","决策前读数与步末实测力 (N)","累计旋拧角 (°)"]):
        ax.axvline((cfg["steps"]//3+1)*cfg["dt_s"],ls=":",color="#697e90")
        ax.set(title=label,xlabel="步末仿真时间 (s)")
        ax.grid(True,axis="y")
        ax.legend(ncol=2,fontsize=9)
    fig.savefig(out/"uncertainty.png",dpi=150)
    plt.close(fig)
    report(out,title="实验 14.2　潜在想象学习与不确定性处理",headless=args.headless,config=cfg,
           metrics={"潜在维数":3,"集成成员":cfg["ensemble"],"想象轨迹":cfg["imagined_starts"]*cfg["choices_per_start"],
                    "校准方差门限":f"{threshold:.2e}"},
           note="用数值接触轨迹训练与校准，执行端为 Isaac Sim 的锚定夹持。只给策略端力读数加偏置，未施加物理冲击。接管请求在实验内锁存并张开夹爪，无真人参与。",
           analysis=f"每条轨迹先运行 {cfg['steps']//3} 步，再给决策端注入 {cfg['load_shock_n']} N 偏置。"
                    f"在 {cfg['test_pairs']} 对实测轨迹中，门控改写 {table[1][3]} 步。超力步数从 "
                    f"{table[0][4]} 变为 {table[1][4]}，仅按旋拧阶段实测采样峰值计数。"
                    "集成分歧能提示外推风险，成员共享偏差时仍会漏报，接管或实测超力均视作未通过。",
           figures=[("uncertainty.png","第一对轨迹。竖线标记受偏置影响的首次决策")],
           headers=["控制","常规高方差步","偏置高方差步","干预步","超力步","接管次数","通过次数"],rows=table)
    print(table)


if __name__=="__main__":
    main()
