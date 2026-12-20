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
from learning import evaluate, METHODS, NAMES


def render(out, matrices, order):
    fig,axes=plt.subplots(2,2,figsize=(10.5,7.4),layout="constrained")
    labels=[NAMES[t] for t in order]
    for (method,acc),ax in zip(matrices.items(),axes.flat):
        ax.imshow(acc,cmap="Blues",vmin=0,vmax=1,aspect="auto")
        for (i,j),v in np.ndenumerate(acc):
            ax.text(j,i,"未学习" if np.isnan(v) else f"{v:.1%}",ha="center",va="center",
                    color="white" if v>.55 else "#27405a")
        ax.set(title=METHODS[method], xticks=range(3), xticklabels=labels, xlabel="评估任务",
               yticks=range(3), yticklabels=["学完"+t for t in labels])
    fig.savefig(out/"retention.png",dpi=150)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description="Sequential contact skill learning")
    p.add_argument("--headless",action="store_true")
    args=p.parse_args()
    cfg=load_config(HERE)
    out=HERE/"outputs"
    raw,weights,summary,mats=evaluate(cfg)
    save_csv(out/"evaluations.csv",raw)
    save_csv(out/"weights.csv",weights)
    save_csv(out/"metrics.csv",summary)
    render(out,mats,cfg["order"])

    baseline=summary[0]
    shared=summary[1:3]
    best=max(shared,key=lambda r:r["final_old"])
    compare=(best["final_old"]-baseline["final_old"])*100
    cost=(best["final_new"]-baseline["final_new"])*100
    report(out,title="实验 15.1　持续学习的遗忘测量与缓解",config=cfg,
           metrics={"任务序列":" → ".join(NAMES[t] for t in cfg["order"]),
                    "每任务独立测试":cfg["test_count"],"基线最终旧任务成功率":f"{baseline['final_old']:.1%}",
                    "独立模块最终旧任务成功率":f"{summary[-1]['final_old']:.1%}"},
           note="CPU 接触力回归教学模型。三类任务使用带噪声的程序示范和独立测试集，成功仅表示局部接触力落在容差带内。",
           analysis=f"在正则与回放两种共享参数方案中，{METHODS[best['method']]}的旧任务最终表现较高或持平。"
                    f"相对顺序基线，旧任务成功率变化 {compare:+.1f} 个百分点，最后一个新任务变化 {cost:+.1f} 个百分点。"
                    "只看旧任务会掩盖新任务未学会的情形。独立模块以增长的参数量和正确的任务标识换取隔离。"
                    "遗忘量比较最终阶段前的历史最好成绩与最终成绩，负值表示后续任务带来迁移收益。",
           figures=[("retention.png","同一批冻结测试样本的分阶段成功率。对角线为新任务刚学完时的成绩。")],
           headers=["方案","平均初学","最终新任务","最终旧任务","旧样本保持率","遗忘量（百分点）","参数量","保留样本"],
           rows=[[METHODS[r["method"]],f'{r["acquisition"]:.1%}',f'{r["final_new"]:.1%}',f'{r["final_old"]:.1%}',
                  "无基准" if r["old_retention"] is None else f'{r["old_retention"]:.1%}',
                  f'{100*r["forgetting"]:.1f}',r["parameters"],r["memory_samples"]] for r in summary],
           headless=args.headless)
    print("Evaluation samples:",len(raw))


if __name__=="__main__":
    main()
