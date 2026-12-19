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
from scipy.optimize import minimize
from common.vehicle import ARM, mass_model
from rflyarm.core.robot_spec import ALLOCATION_MATRIX, MAX_THRUST_N


def max_reach():
    """Maximize TCP travel along +Y at fixed shoulder yaw and wrist roll."""
    def loss(v):
        return -ARM.forward([0., *v, 0.]).y
    bounds = list(zip(ARM.lower_limits[1:4], ARM.upper_limits[1:4]))
    fit = minimize(loss, np.zeros(3), bounds=bounds)
    if not fit.success:
        raise RuntimeError(fit.message)
    return np.array([0., *fit.x, 0.])


def evaluate(cfg, label, q, arm_w):
    model = mass_model(q)
    weight = model["mass"] * 9.81
    x, y, z = model["com"]
    # Wrench cancels r_COM x (0, 0, -mg). The allocation follows RflyArm's
    # pseudoinverse, before any saturation or desaturation is applied.
    wrench = np.array([0., 0., weight, weight*y, -weight*x, 0.])
    allocation = np.asarray(ALLOCATION_MATRIX)
    forces = np.linalg.pinv(allocation) @ wrench
    if min(forces) < 0 or not np.allclose(allocation @ forces, wrench, atol=1e-7):
        raise ValueError("No valid unconstrained allocation for this pose")
    thrust_limit = min(cfg["motor_limit_n"], MAX_THRUST_N)
    area = np.pi * cfg["rotor_radius_m"]**2
    eta = cfg["propulsive_efficiency"]
    drive = forces**1.5 / (eta * np.sqrt(2 * cfg["air_density_kg_m3"] * area))
    fixed = cfg["avionics_w"] + cfg["gripper_w"] + arm_w
    supply = cfg["loaded_voltage_v"] * cfg["continuous_current_a"]
    # Scale a fixed thrust distribution. Induced power scales as F ** 1.5.
    power_scale = (max(0., supply - fixed) / sum(drive)) ** (2/3)
    rotor_scale = thrust_limit / max(forces)
    scale = min(power_scale, rotor_scale)
    total_w = sum(drive) + fixed
    margin = 100 * (scale - 1)
    row = dict(point=label, mass_kg=model["mass"], **{k+"_kg": v for k,v in model["modules"].items()},
               com_x_m=x, com_y_m=y, com_z_m=z, reach_y_m=ARM.forward(q).y,
               thrust_n=weight, roll_nm=wrench[3], pitch_nm=wrench[4],
               drive_w=sum(drive), avionics_w=cfg["avionics_w"], arm_w=arm_w, tool_w=cfg["gripper_w"],
               total_w=total_w, bus_a=total_w/cfg["loaded_voltage_v"], supply_w=supply,
               max_required_rotor_n=max(forces), rotor_limit_n=thrust_limit, available_n=scale*weight,
               rotor_scale=rotor_scale, power_scale=power_scale, reserve_pct=margin,
               bottleneck="供电" if power_scale <= rotor_scale else "单桨",
               static_ok=bool(scale >= 1 and total_w <= supply),
               reserve_ok=bool(margin >= cfg["target_reserve_pct"]),
               **{f"q{j}_deg": deg for j, deg in zip([1,2,3,5,6], np.degrees(q))})
    rotors = [dict(point=label, rotor=i, thrust_n=f, power_w=w)
              for i,(f,w) in enumerate(zip(forces,drive),1)]
    return row, rotors


def main():
    parser = argparse.ArgumentParser(description="六旋翼换灯机器人静态质量与动力预算")
    parser.add_argument("--headless", action="store_true", help="只保存报告，不打开浏览器")
    args = parser.parse_args()
    cfg = load_config(HERE)
    if not 0 < cfg["propulsive_efficiency"] <= 1 or any(
        not np.isfinite(v) or v <= 0 for v in cfg.values()
    ):
        parser.error("预算参数须为正数，推进效率不能大于 1")
    rows, motors = [], []
    for name, q, arm in [("悬停", np.zeros(5), "hold_arm_w"), ("伸展", max_reach(), "extended_arm_w")]:
        r, m = evaluate(cfg, name, q, cfg[arm])
        rows.append(r)
        motors.extend(m)
    out = HERE / "outputs"
    save_csv(out/"budget.csv", rows)
    save_csv(out/"rotors.csv", motors)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    x = np.arange(1, 7)
    for i, r in enumerate(rows):
        a.bar(x+(i-.5)*.37, [m["thrust_n"] for m in motors[6*i:6*i+6]], width=.37,
              color=["#086c80","#ce5823"][i], label=r["point"])
    a.axhline(rows[0]["rotor_limit_n"], color="#344f68", ls="--", label="单桨上限")
    a.set(title="静态配平所需推力", xticks=x, xlabel="旋翼编号", ylabel="推力 (N)")
    a.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5,-.35))
    for dx, key, c, text in [(-.19,"thrust_n","#8ab4bb","所需"),
                             (.19,"available_n","#086c80","同分配比例下可用")]:
        bars = b.bar(np.arange(2)+dx, [r[key] for r in rows], .38, label=text, color=c)
        b.bar_label(bars, fmt="%.2f", padding=3)
    b.set(title="电源和单桨共同约束", xticks=[0,1], xticklabels=["悬停","伸展"], ylabel="总推力 (N)")
    b.margins(y=.2)
    b.legend(ncol=2, loc="lower center", bbox_to_anchor=(.5,-.35))
    fig.savefig(out/"budget.png", dpi=150)
    plt.close(fig)

    base, ext = rows
    advice = "优先核查电池连续输出和机械臂保持功耗" if ext["bottleneck"] == "供电" else "优先减轻末端或调整重心，再校核单桨上限"
    if ext["reserve_ok"]:
        verdict = "存在静态配平解且达到设定余量"
    elif ext["static_ok"]:
        verdict = "存在静态配平解，但未达到设定余量"
    else:
        verdict = "给定分配下无法维持静态配平"
    analysis = (f'伸展后质心沿 Y 轴移动 {(ext["com_y_m"]-base["com_y_m"])*1000:+.2f} mm。'
                f'总重不变，最大单桨需求由 {base["max_required_rotor_n"]:.2f} N 变为 '
                f'{ext["max_required_rotor_n"]:.2f} N。伸展工况{verdict}。'
                f'当前限制来自{ext["bottleneck"]}，余量不足时{advice}。')
    report(out, title="实验 2.1 换灯机器人的 SWaP 预算与推力余量校核", config=cfg,
           metrics={"整机质量": f'{base["mass_kg"]:.3f} kg', "伸展距离":f'{ext["reach_y_m"]:.3f} m',
                    "伸展推力余量": f'{ext["reserve_pct"]:.1f}%', "目标余量":f'{cfg["target_reserve_pct"]:g}%'},
           analysis=analysis, figures=[("budget.png","旋翼推力与供电约束")], headless=args.headless,
           headers=["工况","总功耗 (W)","母线 (A)","所需推力 (N)","可用推力 (N)","余量","限制"],
           rows=[[r["point"],f'{r["total_w"]:.1f}',f'{r["bus_a"]:.1f}',f'{r["thrust_n"]:.2f}',
                  f'{r["available_n"]:.2f}',f'{r["reserve_pct"]:.1f}%',r["bottleneck"]] for r in rows],
           note="质量与几何取自项目 URDF，功耗和供电参数为教学假设。静态余量不证明抗扰稳定性或实机安全性。")


if __name__ == "__main__":
    main()
