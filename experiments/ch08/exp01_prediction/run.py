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

from common.world import forecast_errors, generate, predict, recorded, train


def summarize(errors, widths, source):
    results = []
    for index, radius in enumerate(widths):
        residuals = errors[:, index].reshape(-1, 2)
        rmse = np.mean(residuals**2, axis=0)**0.5
        covered = (residuals <= radius).mean(axis=0)
        results.append(dict(source=source, steps=index + 1, time_s=(index + 1) / 10,
                            rollouts=len(errors), windows=len(residuals),
                            position_rmse_mm=rmse[0], force_rmse_n=rmse[1],
                            radius_mm=radius[0], half_width_n=radius[1],
                            position_coverage=covered[0], force_coverage=covered[1]))
    return results


def make_plot(out, rows, prior, cfg):
    step = [r["steps"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), layout="constrained")
    for ax, field, budget, unit, title in (
        (axes[0], "position_rmse_mm", "budget_mm", "mm", "末端平面位置误差"),
        (axes[1], "force_rmse_n", "budget_n", "N", "接触力误差"),
    ):
        ax.plot(step, [r[field] for r in rows], "o-", color="#0a7184", label="第 7 章实测")
        ax.plot(step, [r[field] for r in prior], ".--", color="#738293", label="降阶模型对照")
        ax.axhline(cfg[budget], ls="--", color="#c25c27", label="误差预算")
        ax.set(title=title, ylabel=f"均方根误差 ({unit})", ylim=(0, None))
    ax = axes[2]
    for field, title, color in (("position_coverage", "位置", "#0a7184"),
                                ("force_coverage", "接触力", "#c25c27")):
        ax.plot(step, [100 * r[field] for r in rows], "o-", color=color, label=title)
    ax.axhline(100 * cfg["coverage"], ls="--", color="#596d80", label="校准目标")
    ax.set(title="预测范围的实际覆盖率", ylabel="覆盖率 (%)", ylim=(0, 104))
    for ax in axes:
        ax.set_xlabel("预测步数（每步 0.1 秒）")
        ax.grid(axis="y")
        ax.legend()
    fig.savefig(out / "prediction.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="多步预测误差与校准")
    parser.add_argument("--headless", action="store_true", help="保存报告但不打开浏览器")
    args = parser.parse_args()
    cfg = load_config(HERE)
    horizon = cfg["horizon"]
    if cfg["test_rollouts"] < 1 or min(cfg["budget_mm"], cfg["budget_n"]) <= 0:
        parser.error("Require positive test_rollouts and budgets")
    model, widths, rng = train(cfg, horizon)
    tests = generate(rng, cfg["test_rollouts"])
    errors = forecast_errors(model, tests, horizon)
    prior = summarize(errors, widths, "reduced")
    groups, external, traces, sources = [], [], [], set()
    for path, key, grid, sample in recorded(HERE.parent, horizon):
        sources.add(path)
        err = forecast_errors(model, [sample], horizon)
        groups.append(err)
        external.extend(summarize(err, widths, key))
        states, actions = sample
        # Store one matching pair per start at the requested horizon.
        count = len(actions) - horizon + 1
        current = states[:count]
        for h in range(horizon):
            current = predict(model, current, actions[h:h + count])
        for k, (estimated, actual) in enumerate(zip(current, states[horizon:])):
            traces.append(dict(source=path, episode=key, start_s=grid[k], end_s=grid[k + horizon],
                               y_mm=actual[0], z_mm=actual[1], force_n=actual[2],
                               predicted_y_mm=estimated[0], predicted_z_mm=estimated[1],
                               predicted_force_n=estimated[2]))
    if not groups:
        raise ValueError("No sufficiently long Chapter 7 close/twist recordings")
    cfg["recordings"] = sorted(sources)
    rows = summarize(np.concatenate(groups, axis=2), widths, "isaac_sim")
    for row in rows:
        row["rollouts"] = len(groups)
    out = HERE / "outputs"
    save_csv(out / "errors.csv", rows + external + prior)
    save_csv(out / "predictions.csv", traces)
    np.savez(out / "model.npz", weights=model, radii=widths)
    make_plot(out, rows, prior, cfg)
    usable = 0
    for row in rows:
        if row["position_rmse_mm"] > cfg["budget_mm"] or row["force_rmse_n"] > cfg["budget_n"]:
            break
        usable += 1
    first, last = rows[0], rows[-1]
    analysis = (f'从单步到第 {horizon} 步，末端位置均方根误差从 {first["position_rmse_mm"]:.2f} mm '
                f'变为 {last["position_rmse_mm"]:.2f} mm，接触力均方根误差从 {first["force_rmse_n"]:.2f} N '
                f'变为 {last["force_rmse_n"]:.2f} N。按位置 {cfg["budget_mm"]:g} mm 和力 {cfg["budget_n"]:g} N '
                f'的双重预算，从第一步连续达标的长度为 {usable} 步。超过该范围，应优先重新观测再推演。')
    analysis += (f'对照组在独立的降阶模型数据上，末步位置和力误差为 '
                 f'{prior[-1]["position_rmse_mm"]:.2f} mm 和 {prior[-1]["force_rmse_n"]:.2f} N。'
                 '跨到 Isaac Sim 后，夹紧时序和接触响应的差异会改变覆盖率，需按部署环境重新校准。')
    report(out, title="实验 8.1 世界模型的多步预测与校准", config=cfg,
           metrics={"仿真确认轨迹": len(groups), "目标覆盖率": f'{cfg["coverage"]:.0%}',
                    "预算内时长": f"{usable / 10:.1f} s", "对照轨迹": len(tests)},
           analysis=analysis, figures=[("prediction.png", "第 7 章实测轨迹的预测误差与覆盖率")],
           headers=["预测步数", "位置误差 (mm)", "力误差 (N)", "位置覆盖率", "力覆盖率"],
           rows=[[r["steps"], f'{r["position_rmse_mm"]:.2f}', f'{r["force_rmse_n"]:.2f}',
                  f'{r["position_coverage"]:.1%}', f'{r["force_coverage"]:.1%}'] for r in rows],
           note="训练与校准使用独立降阶样本，确认使用第 7 章 Isaac Sim 实测 TCP 与接触力。闭合量按阶段近似重建。重叠窗口的边际覆盖率不保证整条轨迹。",
           headless=args.headless)


if __name__ == "__main__":
    main()
