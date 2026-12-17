"""Run every fixed acceptance benchmark and write JSON/Markdown reports."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from armcontrol.control import load_impedance_configs
from armcontrol.model import SerialArm
from armcontrol.validation import (
    FK_PERFORMANCE_BUDGET,
    FK_POSITION_TOLERANCE,
    FK_SAMPLE_COUNT,
    FK_SAMPLE_SEED,
    GRAVITY_SAMPLE_COUNT,
    GRAVITY_SAMPLE_SEED,
    GRAVITY_TORQUE_TOLERANCE,
    IK_ORIENTATION_TOLERANCE,
    IK_POSITION_TOLERANCE,
    IK_SOLVER_MAX_ITERATIONS,
    IK_SOLVER_RESTARTS,
    IK_SOLVER_SEED,
    IK_SUCCESS_THRESHOLD,
    IK_TARGET_COUNT,
    IK_TARGET_SEED,
    JACOBIAN_SAMPLE_COUNT,
    JACOBIAN_SAMPLE_SEED,
    JACOBIAN_STEP,
    JACOBIAN_TOLERANCE,
    TRACKING_DURATION,
    TRACKING_DT,
    TRACKING_RMSE_TOLERANCE,
    TRACKING_SAMPLES,
    benchmark_fk,
    benchmark_ik,
    compare_fk_to_mujoco,
    compare_gravity_to_mujoco,
    compare_jacobian_to_finite_difference,
    simulate_tracking,
)

ROOT = Path(__file__).resolve().parents[1]
ROBOT_NAMES = ("arm6", "arm7")


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _source_commit() -> str | None:
    try:
        completed = subprocess.run(
            [
                "git",
                "-c",
                f"safe.directory={ROOT.as_posix()}",
                "rev-parse",
                "HEAD",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def _collect(arm: SerialArm, controller_config) -> dict:
    fk_result = compare_fk_to_mujoco(
        arm, count=FK_SAMPLE_COUNT, seed=FK_SAMPLE_SEED
    )
    jacobian_result = compare_jacobian_to_finite_difference(
        arm, count=JACOBIAN_SAMPLE_COUNT, seed=JACOBIAN_SAMPLE_SEED, step=JACOBIAN_STEP
    )
    ik_result = benchmark_ik(arm, count=IK_TARGET_COUNT, target_seed=IK_TARGET_SEED)
    gravity_result = compare_gravity_to_mujoco(
        arm, count=GRAVITY_SAMPLE_COUNT, seed=GRAVITY_SAMPLE_SEED
    )
    tracking_result = simulate_tracking(
        arm, controller_config, duration=TRACKING_DURATION
    )
    performance_result = benchmark_fk(
        arm, count=FK_SAMPLE_COUNT, seed=FK_SAMPLE_SEED
    )
    return {
        "fk": {
            "samples": fk_result.samples,
            "max_position_error_m": fk_result.max_position_error,
            "max_position_error_mm": fk_result.max_position_error * 1e3,
            "max_orientation_error_rad": fk_result.max_orientation_error,
        },
        "jacobian": {
            "samples": jacobian_result.samples,
            "max_absolute_error": jacobian_result.max_absolute_error,
        },
        "ik": {
            "samples": ik_result.samples,
            "successes": ik_result.successes,
            "success_rate": ik_result.success_rate,
            "strict_converged": ik_result.strict_converged,
            "max_success_position_error_m": ik_result.max_success_position_error,
            "max_success_position_error_mm": ik_result.max_success_position_error * 1e3,
            "max_success_orientation_error_rad": ik_result.max_success_orientation_error,
            "failed_targets": list(ik_result.failed_targets),
            "elapsed_seconds": ik_result.elapsed_seconds,
        },
        "gravity": {
            "samples": gravity_result.samples,
            "max_absolute_error_nm": gravity_result.max_absolute_error,
        },
        "tracking": {
            "samples": tracking_result.samples,
            "rmse_position_m": tracking_result.rmse_position,
            "rmse_position_mm": tracking_result.rmse_position * 1e3,
            "max_position_error_mm": tracking_result.max_position_error * 1e3,
            "rmse_orientation_rad": tracking_result.rmse_orientation,
            "max_orientation_error_rad": tracking_result.max_orientation_error,
            "saturated_steps": tracking_result.saturated_steps,
            "elapsed_seconds": tracking_result.elapsed_seconds,
        },
        "performance": {
            "samples": performance_result.samples,
            "elapsed_seconds": performance_result.elapsed_seconds,
            "configurations_per_second": performance_result.configurations_per_second,
        },
    }


def _gate_table(robots: dict) -> list[dict]:
    rows: list[dict] = []
    for name in ROBOT_NAMES:
        metrics = robots[name]
        rows.extend(
            [
                {
                    "name": "FK 位置误差",
                    "robot": name,
                    "measured": f"{metrics['fk']['max_position_error_mm']:.3e} mm",
                    "threshold": f"< {FK_POSITION_TOLERANCE * 1e3:g} mm",
                    "passed": metrics["fk"]["max_position_error_m"] < FK_POSITION_TOLERANCE,
                },
                {
                    "name": "Jacobian 有限差分误差",
                    "robot": name,
                    "measured": f"{metrics['jacobian']['max_absolute_error']:.3e}",
                    "threshold": f"< {JACOBIAN_TOLERANCE:g}",
                    "passed": metrics["jacobian"]["max_absolute_error"] < JACOBIAN_TOLERANCE,
                },
                {
                    "name": "IK 成功率",
                    "robot": name,
                    "measured": f"{metrics['ik']['success_rate'] * 100:.2f}% "
                    f"({metrics['ik']['successes']}/{metrics['ik']['samples']})",
                    "threshold": f"> {IK_SUCCESS_THRESHOLD * 100:g}%",
                    "passed": metrics["ik"]["success_rate"] > IK_SUCCESS_THRESHOLD,
                },
                {
                    "name": "IK 成功解最大位置误差",
                    "robot": name,
                    "measured": f"{metrics['ik']['max_success_position_error_mm']:.3e} mm",
                    "threshold": f"<= {IK_POSITION_TOLERANCE * 1e3:g} mm",
                    "passed": metrics["ik"]["max_success_position_error_m"] <= IK_POSITION_TOLERANCE,
                },
                {
                    "name": "IK 成功解最大姿态误差",
                    "robot": name,
                    "measured": f"{metrics['ik']['max_success_orientation_error_rad']:.3e} rad",
                    "threshold": f"<= {IK_ORIENTATION_TOLERANCE:g} rad",
                    "passed": metrics["ik"]["max_success_orientation_error_rad"]
                    <= IK_ORIENTATION_TOLERANCE,
                },
                {
                    "name": "重力补偿最大误差",
                    "robot": name,
                    "measured": f"{metrics['gravity']['max_absolute_error_nm']:.3e} N*m",
                    "threshold": f"< {GRAVITY_TORQUE_TOLERANCE:g} N*m",
                    "passed": metrics["gravity"]["max_absolute_error_nm"] < GRAVITY_TORQUE_TOLERANCE,
                },
                {
                    "name": "轨迹跟踪位置 RMSE",
                    "robot": name,
                    "measured": f"{metrics['tracking']['rmse_position_mm']:.3f} mm",
                    "threshold": f"< {TRACKING_RMSE_TOLERANCE * 1e3:g} mm",
                    "passed": metrics["tracking"]["rmse_position_m"] < TRACKING_RMSE_TOLERANCE,
                },
                {
                    "name": "10,000 次 FK 耗时",
                    "robot": name,
                    "measured": f"{metrics['performance']['elapsed_seconds']:.3f} s "
                    f"({metrics['performance']['configurations_per_second']:.0f} 次/秒)",
                    "threshold": f"< {FK_PERFORMANCE_BUDGET:g} s",
                    "passed": metrics["performance"]["elapsed_seconds"] < FK_PERFORMANCE_BUDGET,
                },
            ]
        )
    return rows


def _render_markdown(report: dict) -> str:
    environment = report["environment"]
    rows = report["gates"]["rows"]
    passed = report["all_passed"]
    lines = [
        "# 验收报告",
        "",
        f"- 生成时间（UTC）：{report['generated_at']}",
        f"- 源码提交：`{environment['source_commit']}`",
        f"- 环境：conda 环境 `{environment['conda_environment']}`，"
        f"Python {environment['python']}，NumPy {environment['numpy']}，"
        f"MuJoCo {environment['mujoco']}，SciPy {environment['scipy']}，"
        f"pytest {environment['pytest']}",
        f"- 结论：{'**全部通过**' if passed else '**存在未通过项**'}",
        "",
        "## 验收结果",
        "",
        "| 验收项 | 模型 | 实测 | 门槛 | 结果 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['robot']} | {row['measured']} | "
            f"{row['threshold']} | {'通过' if row['passed'] else '未通过'} |"
        )

    lines.extend(
        [
            "",
            "## 采样与记录项",
            "",
            f"- FK 交叉验证：每个模型 {FK_SAMPLE_COUNT:,} 组，种子 {FK_SAMPLE_SEED}。",
            "  "
            + "；".join(
                f"{name} 姿态误差 {report['robots'][name]['fk']['max_orientation_error_rad']:.3e} rad"
                for name in ROBOT_NAMES
            )
            + "。",
            f"- Jacobian：每个模型 {JACOBIAN_SAMPLE_COUNT:,} 个位形，中心差分步长 {JACOBIAN_STEP:g}。",
            f"- IK：每个模型 {IK_TARGET_COUNT} 个可达目标，目标种子 {IK_TARGET_SEED}，"
            f"初值随机流种子 {IK_SOLVER_SEED}，每目标最多 {IK_SOLVER_RESTARTS + 1} 次尝试"
            f"（{IK_SOLVER_RESTARTS} 次重启），单次最多 {IK_SOLVER_MAX_ITERATIONS} 步；"
            f"严格收敛数："
            + "，".join(
                f"{name} {report['robots'][name]['ik']['strict_converged']}/{IK_TARGET_COUNT}"
                for name in ROBOT_NAMES
            )
            + "。",
            f"- 重力补偿：每个模型 {GRAVITY_SAMPLE_COUNT:,} 组，种子 {GRAVITY_SAMPLE_SEED}。",
            f"- 轨迹跟踪：每个模型 {TRACKING_SAMPLES:,} 个采样点，"
            f"{TRACKING_DURATION:g} s minimum-jerk 直线参考，控制/仿真周期 {TRACKING_DT * 1e3:g} ms；"
            "饱和步数："
            + "，".join(
                f"{name} {report['robots'][name]['tracking']['saturated_steps']}"
                for name in ROBOT_NAMES
            )
            + "。",
            "",
            "本报告只汇总固定验收测试。完整单元测试和性能测试由 `pytest` 运行；"
            "详细规则见 `docs/validation_protocol.md`。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments" / "validation",
        help="directory for report.json and report.md",
    )
    parser.add_argument(
        "--docs-report",
        type=Path,
        default=None,
        help="optional second path for the Markdown report",
    )
    args = parser.parse_args()

    controller_configs = load_impedance_configs(
        ROOT / "configs" / "control" / "impedance.json"
    )
    robots: dict[str, dict] = {}
    for name in ROBOT_NAMES:
        arm = SerialArm.from_json(ROOT / "configs" / "robots" / f"{name}.json")
        robots[name] = _collect(arm, controller_configs[name])

    gate_rows = _gate_table(robots)
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "environment": {
            "source_commit": _source_commit(),
            "conda_environment": Path(sys.prefix).name,
            "python_prefix": sys.prefix,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": _version("numpy"),
            "mujoco": _version("mujoco"),
            "scipy": _version("scipy"),
            "pytest": _version("pytest"),
            "armcontrol": _version("armcontrol"),
        },
        "robots": robots,
        "gates": {"rows": gate_rows},
        "all_passed": all(row["passed"] for row in gate_rows),
    }

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    markdown = _render_markdown(report)
    (output_dir / "report.md").write_text(
        markdown, encoding="utf-8", newline="\n"
    )
    if args.docs_report is not None:
        args.docs_report.parent.mkdir(parents=True, exist_ok=True)
        args.docs_report.write_text(markdown, encoding="utf-8", newline="\n")

    for name in ROBOT_NAMES:
        metrics = robots[name]
        print(
            f"{name}: FK max {metrics['fk']['max_position_error_mm']:.3e} mm, "
            f"Jacobian max {metrics['jacobian']['max_absolute_error']:.3e}, "
            f"IK {metrics['ik']['successes']}/{metrics['ik']['samples']}, "
            f"gravity max {metrics['gravity']['max_absolute_error_nm']:.3e} N*m, "
            f"tracking RMSE {metrics['tracking']['rmse_position_mm']:.3f} mm, "
            f"FK 10k {metrics['performance']['elapsed_seconds']:.3f} s"
        )
    print(f"all acceptance gates passed: {report['all_passed']}")
    print(f"reports: {output_dir / 'report.json'}, {output_dir / 'report.md'}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
