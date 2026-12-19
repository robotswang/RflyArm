from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.lab import bootstrap
if __name__ == "__main__":
    bootstrap(__file__)
from common.lab import save_csv, report, plt, load_config

import argparse
import numpy as np
from improvement import experiment

LABELS={"gated":"合取门","no_gate":"直接替换"}
DECISIONS={"accept":"通过并替换","rollback":"回退","keep":"沿用","unchecked":"直接替换"}
REASONS={"success_ok":"置信下界","safety_ok":"不安全率","force_ok":"力峰值",
         "timing_ok":"超时","no_gain":"无改进","none":"各项满足"}


def plot(out, cfg, rounds):
    fig,axes=plt.subplots(1,3,figsize=(13.4,4.5),layout="constrained")
    for mode,label in LABELS.items():
        rows=[r for r in rounds if r["branch"]==mode]
        index=[r["iteration"] for r in rows]
        for ax,key in zip(axes,("after_n","lower","peak_contact_n")):
            ax.plot(index,[r[key] for r in rows],marker="o",lw=2,label=label)
            ax.set_xticks(index)
            ax.set_xlabel("迭代轮次")
            ax.grid(True)
            if mode=="gated" and key=="after_n":
                ax.scatter([r["iteration"] for r in rows if r["decision"]=="rollback"],
                           [r["proposal_n"] for r in rows if r["decision"]=="rollback"],
                           s=62,marker="x",color="#a23020",label="被拒候选")
    axes[0].set_ylabel("当轮结束后的夹持设定 (N)")
    axes[0].legend()
    axes[1].set_ylabel("候选策略的成功率下界")
    axes[1].axhline(cfg["gates"]["min_success_lower"],ls="--",color="#a23020")
    axes[1].set_ylim(0,1)
    axes[2].set_ylabel("候选策略的接触峰值 (N)")
    axes[2].axhline(cfg["gates"]["max_contact_n"],ls="--",color="#a23020")
    fig.savefig(out/"rollback.png",dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description="Bounded simulated feedback with independent acceptance gates")
    p.add_argument("--headless", action="store_true")
    args=p.parse_args()
    cfg=load_config(HERE)
    rounds,review,evidence=experiment(cfg)
    out=HERE/"outputs"
    save_csv(out/"versions.csv",rounds)
    save_csv(out/"validation.csv",review)
    save_csv(out/"evidence.csv",evidence)
    plot(out,cfg,rounds)
    guarded=[r for r in rounds if r["branch"]=="gated"]
    accepted=sum(r["decision"]=="accept" for r in guarded)
    rolled=sum(r["decision"]=="rollback" for r in guarded)
    unprotected=sum(not r["passed"] and r["decision"]=="unchecked" for r in rounds)
    final={r["branch"]:r for r in review if r["split"]=="test"}
    table=[]
    for r in rounds:
        criteria="、".join(REASONS[k] for k in r["rejected_by"].split(","))
        table.append([LABELS[r["branch"]]+f' · {r["iteration"]}',f'{r["proposal_n"]:.1f}',f'{r["lower"]:.1%}',
                      f'{r["unsafe_rate"]:.1%}',f'{r["peak_contact_n"]:.1f}',criteria,
                      DECISIONS[r["decision"]],f'{r["after_n"]:.1f}'])
    statements=[]
    for mode,r in final.items():
        status="通过" if r["passed"] else "未通过"
        statements.append(f'{LABELS[mode]}最终策略成功 {r["k"]}/{r["n"]}，下界 {r["lower"]:.1%}，'
                          f'不安全率 {r["unsafe_rate"]:.1%}，峰值 {r["peak_contact_n"]:.1f} N，{status}合取门。')
    report(out,title="实验 15.2　带安全门的递归自改进",config=cfg,
           metrics={"迭代轮次":cfg["rounds"],"通过并替换":accepted,"拒绝并回退":rolled,
                    "直接替换中未达标":unprotected},
           analysis=f"直接替换分支引入了 {unprotected} 个未通过独立验证的版本。"
                    "只看旋拧成功率会漏掉夹持峰值。失败反馈用于提出新参数，验证块只作版本判定。"
                    "合取门拒绝时保留旧参数并收窄下一步，未达标的候选不会成为该分支下轮的行为策略。\n"
                    "独立留出集评估。" + "".join(statements),
           figures=[("rollback.png","参数历史与逐轮独立验证。红色虚线表示对应门限。")],
           note="数字仿真教学。只更新内存中的单一夹持力参数，未控制硬件、改写代码或发布策略。采用第 7 章双侧置信区间与独立门限。",
           headers=["分支与轮次","候选 N","下界","不安全","峰值 N","检查结果","操作","保留 N"],rows=table,
           headless=args.headless)
    for r in guarded:
        print(r["iteration"],r["proposal_n"],r["decision"],r["rejected_by"])
    print(*statements)


if __name__=="__main__":
    main()
