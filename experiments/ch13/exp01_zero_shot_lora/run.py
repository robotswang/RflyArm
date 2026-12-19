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
import torch
from common.vision import ACTIONS, LABELS, MODEL, REVISION, Encoder, fit, samples


def main():
    p = argparse.ArgumentParser(description="Zero-shot CLIP vs. low-rank adaptation")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--data", type=Path, help="train/0..2 and test/0..2 image directories")
    args = p.parse_args()
    cfg = load_config(HERE)
    if min(cfg[k] for k in ("train_per_class", "test_per_class", "epochs")) < 1:
        p.error("Sample counts and epochs must be positive")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    enc = Encoder(cfg["device"])
    cfg.update(model=MODEL, revision=REVISION, device=str(enc.device),
               source=str(args.data.resolve()) if args.data else "Isaac Sim RTX / common/targets.jpg")
    train, y = samples(cfg["train_per_class"], cfg["seed"], folder=args.data/"train" if args.data else None)
    test, truth = samples(cfg["test_per_class"], cfg["seed"] + 100000, True,
                          args.data/"test" if args.data else None)
    x = enc.encode(test)
    baseline = enc.logits(x).softmax(-1).cpu().numpy()
    adapter, losses = fit(enc, train, y, cfg)
    tuned = enc.logits(x, adapter).softmax(-1).cpu().numpy()
    out = HERE / "outputs"
    rows = []
    for i,(k,a,b) in enumerate(zip(truth, baseline, tuned)):
        j, m = int(a.argmax()), int(b.argmax())
        rows.append(dict(index=i, label=LABELS[k], zero_shot=LABELS[j], adapted=LABELS[m],
                         zero_correct=int(k==j), adapted_correct=int(k==m), zero_confidence=a[j],
                         adapted_confidence=b[m], reference_action=ACTIONS[k], proposed_action=ACTIONS[m]))
    save_csv(out/"predictions.csv", rows)
    save_csv(out/"training.csv", [dict(epoch=i,loss=value) for i,value in enumerate(losses,1)])
    torch.save(adapter.state_dict(), out/"lora.pt")
    rates = [np.mean(probs.argmax(1)==truth) for probs in (baseline,tuned)]
    breakdown = []
    fig, axes = plt.subplots(2,3, figsize=(12,7.2), layout="constrained")
    for k,label in enumerate(LABELS):
        indices = np.flatnonzero(np.asarray(truth)==k)
        vals = [np.mean(probs[indices].argmax(1)==k) for probs in (baseline,tuned)]
        breakdown.append([label, len(indices), *(f"{v:.1%}" for v in vals), ACTIONS[k]])
        axes[0,k].imshow(test[int(indices[0])])
        axes[0,k].set_title(label+" · "+ACTIONS[k])
        axes[0,k].axis("off")
    for i,(name,probs) in enumerate(zip(["零样本","LoRA"],[baseline,tuned])):
        matrix=np.zeros((len(LABELS),len(LABELS)),int)
        np.add.at(matrix, (truth,probs.argmax(1)),1)
        ax=axes[1,i]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=cfg["test_per_class"])
        ax.set(xticks=range(3), xticklabels=LABELS, yticks=range(3), yticklabels=LABELS,
               title=name+"混淆矩阵",xlabel="预测",ylabel="标注")
        for (r,c),num in np.ndenumerate(matrix):
            ax.text(c,r,str(num),ha="center",va="center",color="white" if num>cfg["test_per_class"]/2 else "black")
    axes[1,2].plot(range(1,len(losses)+1),losses,color="#006c81")
    axes[1,2].set(title="投影层低秩适配",xlabel="训练轮次",ylabel="交叉熵")
    fig.savefig(out/"recognition.png",dpi=150)
    plt.close(fig)
    note = "本地图片按目录分组，训练与测试集须由使用者按来源隔离。" if args.data else (
        "Isaac Sim RTX 渲染项目灯泡、灯座与本章按钮模型。训练和测试用不同角度，物体模型相同。只检验跨视角分类，不能外推到真实灯具。")
    report(out,title="实验 13.1　预训练模型的零样本识别与微调",config=cfg,
           metrics={"零样本准确率":f"{rates[0]:.1%}","适配后准确率":f"{rates[1]:.1%}",
                    "训练 / 测试":f"{len(train)} / {len(test)}","可训练参数":sum(x.numel() for x in adapter.parameters())},
           analysis=f"冻结 TinyCLIP 两个编码器，在视觉投影上学习秩 {cfg['rank']} 的更新。对相同测试集，"
                    f"准确率变化 {(rates[1]-rates[0])*100:+.1f} 个百分点。可供性由预测类别查表，"
                    "分类错误会传给动作建议。可供性未确认接触状态，执行前仍需核对几何和力反馈。",
           figures=[("recognition.png","独立测试样例、类别混淆与训练损失")],headless=args.headless,note=note,
           headers=["目标","测试数","零样本","适配后","候选动作"],rows=breakdown)


if __name__ == "__main__":
    main()
