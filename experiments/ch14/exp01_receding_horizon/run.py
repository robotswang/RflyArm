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
from common.dynamics import Ensemble, evaluate, objective, options


def plan(model, x, center, cfg, rng):
    """Cross-entropy search over the whole remaining task; deterministic elite carry-over."""
    n, h = cfg["candidates"], len(center)
    mean, std = center.copy(), np.full((h,2), .33)
    best = mean.copy()
    z = model.encode(x)
    for _ in range(cfg["iterations"]):
        samples = np.clip(rng.normal(mean, std, size=(n,h,2)), 0, 1)
        samples[0], samples[1] = best, mean
        paths = model.imagine(z, samples)
        cost = objective(paths, samples, cfg)
        elite = np.argsort(cost)[:max(2,n//8)]
        best, expected = samples[elite[0]], paths[elite[0]]
        mean = samples[elite].mean(axis=0)
        std = np.maximum(.07, samples[elite].std(axis=0))
    return best, expected


def execute(rig, model, cfg, pair, rng):
    h = cfg["steps"]
    summary, records = [], []
    for name in ("开环", "滚动"):
        current = rig.prepare(cfg["seed"]+pair)
        if name == "开环":
            prior = np.tile([.75, .75], (h, 1))
            initial_u, initial_path = plan(model, current, prior, cfg, rng)
        controls, forecast = initial_u, initial_path
        trial = []
        for k in range(h):
            if k and name == "滚动":
                controls, forecast = plan(model, current, controls, cfg, rng)
            u = controls[0]
            transmission = 1. if k < h//3 else cfg["traction_after_drop"]
            before = current
            current, state = rig.advance(u, transmission)
            trial.append(dict(pair=pair, mode=name, step=k+1, t_s=(k+1)*cfg["dt_s"],
                              observed_force_n=before[0], observed_angle_deg=before[2],
                              observed_dps=before[1], transmission=transmission,
                              grip=u[0], drive=u[1], applied_drive=u[1]*transmission,
                              load_n=current[0], speed_dps=current[1], angle_deg=current[2],
                              initial_pred_deg=initial_path[k,2], predicted_deg=forecast[0,2],
                              predicted_load_n=forecast[0,0], predicted_final_deg=forecast[-1,2],
                              predicted_success=evaluate(forecast,cfg),
                              force_violation=int(state["peak_n"]>cfg["force_limit_n"]), **state))
            controls, forecast = controls[1:], forecast[1:]
        records.extend(trial)
        error = abs(current[2]-cfg["target_deg"])
        violations = sum(r["force_violation"] for r in trial)
        summary.append(dict(pair=pair, mode=name, initial_success=evaluate(initial_path,cfg),
                            forecast_final_deg=initial_path[-1,2], actual_final_deg=current[2],
                            error_deg=error, peak_n=max(r["peak_n"] for r in trial),
                            violation_steps=violations,
                            success=int(error<=cfg["tolerance_deg"] and not violations)))
    return summary, records


def main():
    cfg = load_config(HERE)
    args = options(HERE,cfg)
    if not (cfg["candidates"]>=8 and cfg["iterations"]>0 and 0<cfg["traction_after_drop"]<=1):
        raise ValueError("Invalid sampling or traction")
    train, test = np.random.SeedSequence(cfg["seed"]).spawn(2)
    model = Ensemble(cfg,np.random.default_rng(train))
    summary, rows = [], []
    with Session(attach=args.attach, headless=args.headless, arm_position=cfg["base_m"]) as sim:
        rig = Twist(sim, cfg)
        for i, seed in enumerate(test.spawn(cfg["test_pairs"]),1):
            a,b = execute(rig,model,cfg,i,np.random.default_rng(seed))
            summary.extend(a)
            rows.extend(b)
    out = HERE/"outputs"
    save_csv(out/"steps.csv", rows)
    save_csv(out/"trials.csv",summary)
    model.save(out)
    fig, axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
    horizon = np.arange(1,cfg["steps"]+1)*cfg["dt_s"]
    a,b,c,d = axes.flat
    target = cfg["target_deg"]
    a.axhspan(target-cfg["tolerance_deg"],target+cfg["tolerance_deg"],color="#dff1e9",label="终点目标区")
    a.plot(horizon,[r["initial_pred_deg"] for r in rows[:cfg["steps"]]],ls="--",color="#808890",label="初始想象")
    b.axhline(cfg["force_limit_n"],ls=":",color="firebrick",label="上限")
    table = []
    for i,(mode,color) in enumerate([("开环","#d06828"),("滚动","#086c80")]):
        first = [r for r in rows if r["mode"]==mode and r["pair"]==1]
        group = [r for r in summary if r["mode"]==mode]
        a.plot(horizon,[r["angle_deg"] for r in first],color=color,label=mode)
        b.plot(horizon,[r["peak_n"] for r in first],color=color,label=mode)
        c.plot(horizon,[r["applied_drive"] for r in first],color=color,label=mode+"旋拧")
        c.plot(horizon,[r["grip"] for r in first],ls="--",color=color,label=mode+"夹紧")
        labels = np.arange(1,len(group)+1)
        d.bar(labels+(i-.5)*.34,[r["error_deg"] for r in group],.34,color=color,label=mode)
        table.append([mode, sum(r["initial_success"] for r in group),sum(r["success"] for r in group),
                      f'{np.mean([r["error_deg"] for r in group]):.2f}',sum(r["violation_steps"] for r in group)])
    for ax,title in zip([a,b,c],["累计旋拧角 (°)","每步采样峰值力 (N)","归一化动作"]):
        ax.axvline((cfg["steps"]//3)*cfg["dt_s"],ls=":",color="#6a7983")
        ax.set(title=title,xlabel="仿真时间 (s)")
    d.set(title="终点绝对误差 (°)",xticks=labels,xlabel="配对编号")
    for ax in axes.flat:
        ax.grid(True,axis="y")
        ax.legend(fontsize=9,ncol=2)
    fig.savefig(out/"planning.png",dpi=150)
    plt.close(fig)
    report(out,title="实验 14.1　世界模型驱动的滚动优化",config=cfg,headless=args.headless,
           metrics={"配对数":len(labels),"初始想象成功":table[0][1],"开环成功":table[0][2],"滚动成功":table[1][2]},
           note="模型由局部数值轨迹训练。执行端为 Isaac Sim 锚定夹持，ROS 2 回读灯泡角度与接触力。传动损失以指令衰减模拟，未改变物理摩擦。",
           analysis=f"执行到约三分之一时，传动系数降至 {cfg['traction_after_drop']:.2f}。两组复用初始计划、重置种子与指令衰减。"
                    f"开环和滚动的平均终点误差分别为 {table[0][3]}° 与 {table[1][3]}°。"
                    "每次只执行首步并重新观测，可以修正过去的偏差，但夹紧力和剩余时间仍限制可恢复范围。"
                    "初始想象成功根据整段预测统计，执行成功要求终点角度达标且旋拧阶段采样峰值未超力。",
           figures=[("planning.png","第一对的时序对照与各对终点误差，竖线为传动变化时刻")],
           headers=["策略","想象成功次数","执行成功次数","平均误差 (°)","超力步数"],rows=table)
    print(table)


if __name__ == "__main__":
    main()
