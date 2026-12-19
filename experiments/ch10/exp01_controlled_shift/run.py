from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from experiments.ch07.common.ros_session import bootstrap as load_ros
if __name__ == "__main__":
    load_ros(__file__)
from common.lab import save_csv, report, plt
from common.flight import flights

import numpy as np
from common.transfer import (FACTORS, STAGES, COLORS, options, scenes, lock_cases, fit,
                             evaluate, observe, summarize, rate_text)


def controlled(cfg):
    a = cfg["acceptance"]
    base = scenes(a["seed"],a["cases"],a["jitter_mm"])
    domain = []
    for k in FACTORS:
        for r in base:
            scene = dict(r)
            if k == "position":
                scene["x_mm"] += a["shift_x_mm"]
            elif k != "nominal":
                scene[k] = a[k]
            changed = {key for key in r if r[key]!=scene[key]}
            expected = {"x_mm"} if k=="position" else (set() if k=="nominal" else {k})
            if changed!=expected:
                raise ValueError(f"Expected one active change in {k}: {expected}")
            domain.append(dict(factor=k,**scene))
    return domain


def draw(out, groups):
    fig = plt.figure(figsize=(12.0,7.1), layout="constrained")
    grid = fig.add_gridspec(2,6,height_ratios=[1,2])
    for i,(k,group) in enumerate(groups.items()):
        ax = fig.add_subplot(grid[0,i])
        r=group[0]
        ax.imshow(observe(r)[0], cmap="gray", vmin=0,vmax=1)
        ax.axis("off")
        ax.set_title(FACTORS[k])
    scores = fig.add_subplot(grid[1,:3])
    err = fig.add_subplot(grid[1,3:])
    x=np.arange(len(groups))
    bottom=np.zeros_like(x,dtype=float)
    for stage,color in zip(STAGES,COLORS):
        pct=np.array([100*summarize(g)[0][stage]/len(g) for g in groups.values()])
        scores.bar(x,pct,bottom=bottom,label=stage,color=color,width=.75)
        bottom+=pct
    for key,delta,text,col in [("loc_mm",-.19,"定位误差","#1f7483"),("residual_mm",.19,"执行后偏差","#d37d32")]:
        means=[np.mean([r[key] for r in g]) for g in groups.values()]
        err.bar(x+delta,means,width=.36,label=text,color=col)
    for ax in (scores,err):
        ax.set_xticks(x,list(FACTORS.values()))
        ax.grid(axis="y")
    scores.set(ylabel="占比 (%)",ylim=(0,120),title="每个样本的首个未达标环节")
    scores.legend(ncol=4,loc="upper center",fontsize=9)
    err.set(ylabel="平均距离 (mm)",title="从图像定位到实际对准")
    err.legend()
    fig.savefig(out/"diagnosis.png",dpi=150)
    plt.close(fig)


def main():
    cfg, args = options(HERE)
    out=HERE/"outputs"
    cases=controlled(cfg)
    cfg["acceptance_sha256"]=lock_cases(out,cases)
    policy=fit(cfg,out,"fixed")
    groups={k:[] for k in FACTORS}
    for r in cases:
        groups[r["factor"]].append(evaluate(cfg,policy,r))
    save_csv(out/"trials.csv",[r for rows in groups.values() for r in rows])
    base=summarize(groups["nominal"])[1]
    table, summary=[],[]
    for k,rows in groups.items():
        counts, rate = summarize(rows)
        summary.append(dict(factor=k,n=len(rows),rate=rate,delta_pp=100*(rate-base),**counts))
        table.append([FACTORS[k],rate_text(rows),f"{100*(rate-base):+.1f}",*(counts[s] for s in STAGES[:3])])
    save_csv(out/"diagnosis.csv",summary)
    worst=min(summary[1:],key=lambda r:r["delta_pp"])
    contributors="、".join(s for s in STAGES[:3] if worst[s]==max(worst[q] for q in STAGES[:3]))
    reason = f"失败最集中的环节为{contributors}。" if worst["rate"]<1 else "本批无失败。"
    live = flights(cfg, args, out, [(FACTORS[k], policy, [r for r in cases if r["factor"]==k])
                                     for k in FACTORS])
    for row in table:
        row.extend(live[row[0]])
    draw(out,groups)
    report(out,title="实验 10.1　泛化能力的受控变化测试",config=cfg,
           metrics={"飞行基准达标":live["基准"][0], "飞行工况":len(groups),
                    "模型基准成功":rate_text(groups["nominal"]), "模型配对数":len(groups["nominal"])},
           analysis=f'仿真飞行中基准组末端水平偏差均值为 {live["基准"][1]} mm。局部模型中，相同场景种子下，{FACTORS[worst["factor"]]}组相对基准的成功率变化为 '
                    f'{worst["delta_pp"]:+.1f} 个百分点。{reason}先检查定位误差和执行后偏差，再核对夹持力与松动角。'
                    "误差可在不同环节相互抵消，首个未达标环节只能帮助排查，不能证明唯一原因。",
           figures=[("flight.png","Isaac Sim 飞行对准 · 同组场景平均误差，虚线为门限"),
                    ("diagnosis.png","局部模型 · 首个样本的合成图像与各组全量结果")],
           note="飞行使用 ROS 2 读回机体和灯座位姿，生成局部灰度图并更新速度指令。灯位、光照、质量及摩擦写入仿真，纹理与探测信号由上层生成。表中末两列为飞行对准数据，旋松成功率与分阶段计数仅来自局部模型。",
           headers=["因素","模型成功","变化 (百分点)","定位失败","动作失败","预测失败","飞行达标","平面偏差 (mm)"],rows=table,headless=args.headless)


if __name__ == "__main__":
    main()
