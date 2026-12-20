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
from common.transfer import options, scenes, lock_cases, fit, evaluate, summarize, rate_text


def paired_chart(out,summary,records):
    fig,(a,b)=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    labels=[r["name"] for r in summary]
    x=np.arange(len(labels))
    bars=a.bar(x,[r["rate"]*100 for r in summary],color="#18786e",width=.65)
    a.bar_label(bars,fmt="%.1f%%",padding=3)
    a.set(ylim=(0,113),ylabel="成功率 (%)",title="同一组未见场景的成功率")
    for case in range(len(records[0])):
        values=[rows[case]["residual_mm"] for rows in records]
        b.plot(x,values,color="#627e9a",alpha=.3,lw=1)
    b.plot(x,[r["mean_mm"] for r in summary],color="#c1592e",marker="o",lw=2.5,label="全组均值")
    b.set(ylabel="执行后偏差 (mm)",title="相同场景的配对差异")
    b.legend()
    for ax in (a,b):
        ax.set_xticks(x,labels)
        ax.set_xlabel("训练范围相对于参考跨度的倍数")
        ax.grid(axis="y")
    fig.savefig(out/"transfer.png",dpi=150)
    plt.close(fig)


def main():
    cfg,args=options(HERE)
    out=HERE/"outputs"
    a=cfg["acceptance"]
    widths=cfg["widths"]
    if widths[0]!=0 or len(widths)<3 or widths!=sorted(set(widths)):
        raise ValueError("Specify 0 followed by at least two increasing training widths")
    factors={"texture","light","noise","friction","mass"}
    for span in (cfg["span"],a["span"]):
        if set(span)!=factors or min(span.values())<=0:
            raise ValueError("Expected five positive domain spans")
    domain=scenes(a["seed"],a["cases"],a["jitter_mm"],1.0,a["span"])
    cfg["acceptance_sha256"]=lock_cases(out,domain)
    records,summary,table=[],[],[]
    groups = []
    for j,width in enumerate(widths):
        name=f"{width:g}×" if j else "0× 固定"
        policy=fit(cfg,out,f"policy_{j}",width)
        rows=[dict(width=width,**evaluate(cfg,policy,r)) for r in domain]
        groups.append((name, policy, domain))
        records.append(rows)
        counts,rate=summarize(rows)
        baseline=summary[0]["rate"] if j else rate
        mean=np.mean([r["residual_mm"] for r in rows])
        summary.append(dict(name=name,width=width,rate=rate,mean_mm=mean,delta_pp=100*(rate-baseline),**counts))
        table.append([name,rate_text(rows),f"{100*(rate-baseline):+.1f}",f"{mean:.2f}",
                      counts["定位"],counts["动作"],counts["预测"]])
    save_csv(out/"trials.csv",[r for rows in records for r in rows])
    save_csv(out/"comparison.csv",summary)
    live = flights(cfg, args, out, groups)
    for row in table:
        row.extend(live[row[0]])
    paired_chart(out,summary,records)
    best=max(summary,key=lambda r:r["rate"])
    wide=summary[-1]["rate"]-best["rate"]
    report(out,title="实验 10.2　域随机化训练与跨场景迁移",config=cfg,
           metrics={"每组训练样本": cfg["training_examples"], "飞行场景 / 组": cfg["flight"]["cases"],
                    "固定域模型成功率":f'{summary[0]["rate"]:.1%}', "模型最高":f'{best["rate"]:.1%}'},
           analysis=f'飞行对准中，固定域末端水平偏差均值 {live[summary[0]["name"]][1]} mm，最宽域 {live[summary[-1]["name"]][1]} mm。局部模型的同一验收集上，{best["name"]} 组达到本批最高成功率。最宽范围相对该组变化 '
                    f'{100*wide:+.1f} 个百分点。范围太窄时训练样本不能覆盖外观和动力学偏差。范围太宽时，'
                    "在样本总量固定的情况下常见场景的覆盖可能减少，极端曝光会丢失外观信息。"
                    "本次比较只描述预设各组的表现，不能用同一批验收结果反复调整范围。",
           figures=[("flight.png","Isaac Sim 飞行对准 · 各策略的场景平均误差，虚线为门限"),
                    ("transfer.png","局部模型 · 浅色线连接同一场景在不同策略下的结果")],
           note="训练使用合成图与局部动力学，飞行按实测机体与灯座位姿生成灰度图，ROS 2 闭环更新速度。末两列为 Isaac Sim 对准达标数和水平偏差均值，其他列为独立验收集上的局部模型结果。飞行阶段没有真实接触。",
           headers=["跨度","模型成功","变化 (百分点)","模型偏差 (mm)","定位失败","动作失败","预测失败","飞行达标","飞行偏差 (mm)"],
           rows=table,headless=args.headless)


if __name__ == "__main__":
    main()
