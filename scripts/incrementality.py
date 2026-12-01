#!/usr/bin/env python3
"""增量实验统计与产能决策引擎（零外部依赖，纯标准库实现）。

公式来源与项目 ad-incrementality-lab 的 statistics_engine.py / decision_engine.py 一致：
- Fleiss JL. Statistical Methods for Rates and Proportions, 3rd ed. —— 两比例样本量公式
- 显著性用 pooled SE 的 z 检验；置信区间用 unpooled Wald interval（两者不可混用）
- CUPED: Deng et al., "Improving the Sensitivity of Online Controlled Experiments", KDD 2013

用法：
    python incrementality.py sample-size --baseline 0.008 --mde 0.003
    python incrementality.py analyze --nc 16500 --cc 132 --nt 16500 --ct 182 --json
    python incrementality.py decide --data result.json --planned-c 16412 --planned-t 16412 \
        --campaign-owner alice --control-owner bob --json
    python incrementality.py archive-line --title "首单免邮文案" --verdict STOP --reason "增量不显著" \
        --n-control 16500 --n-treatment 16500 --period "2026-11-01..2026-11-14" --lesson "下次只改权益表达"
    python incrementality.py self-test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Dict, List, Optional

# ---------- 正态分布：标准库实现，替代 scipy.stats.norm ----------
_SQRT2 = math.sqrt(2.0)


def norm_cdf(x: float) -> float:
    """标准正态 CDF。对应 scipy.stats.norm.cdf。"""
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def norm_sf(x: float) -> float:
    """标准正态生存函数 1-CDF。对应 scipy.stats.norm.sf，尾区精度优于 1-cdf。"""
    return 0.5 * math.erfc(x / _SQRT2)


def norm_ppf(p: float) -> float:
    """标准正态分位数。Acklam 有理逼近，精度约 1e-9，对应 scipy.stats.norm.ppf。"""
    if not 0.0 < p < 1.0:
        raise ValueError("p 必须落在 (0, 1)")
    a = [-39.6968302866538, 220.946098424521, -275.928510446969,
         138.357751867269, -30.6647980661472, 2.50662827745924]
    b = [-54.4760987982241, 161.585836858041, -155.698979859887,
         66.8013118877197, -13.2806815528857]
    c = [-0.00778489400243029, -0.322396458041136, -2.40075827716184,
         -2.54973253934373, 4.37466414146497, 2.93816398269878]
    d = [0.00778469570904146, 0.32246712907004, 2.445134137143, 3.75440866190742]
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > p_high:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


# ---------- 样本量 ----------
def calculate_sample_size(baseline_rate: float, mde: float,
                          mde_type: str = "absolute", alpha: float = 0.05,
                          power: float = 0.80, allocation: float = 1.0) -> Dict:
    """allocation = n_treatment / n_control。MDE 可为绝对比例或相对提升。"""
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate 必须落在 (0, 1)")
    if mde <= 0:
        raise ValueError("mde 必须大于 0")
    if not 0 < alpha < 1 or not 0 < power < 1:
        raise ValueError("alpha 和 power 必须落在 (0, 1)")
    if allocation <= 0:
        raise ValueError("allocation 必须大于 0")
    p1 = baseline_rate
    p2 = baseline_rate + mde if mde_type == "absolute" else baseline_rate * (1 + mde)
    if not 0 < p2 < 1:
        raise ValueError(f"目标转化率 {p2:.6f} 越界，请减小 MDE")
    z_alpha = norm_ppf(1 - alpha / 2)
    z_beta = norm_ppf(power)
    r = allocation
    p_bar = (p1 + r * p2) / (1 + r)
    delta = abs(p2 - p1)
    term1 = z_alpha * math.sqrt((1 + 1 / r) * p_bar * (1 - p_bar))
    term2 = z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / r)
    n_control = math.ceil((term1 + term2) ** 2 / (delta ** 2))
    n_treatment = math.ceil(n_control * r)
    return {
        "baseline_rate": p1, "target_rate": p2,
        "mde_absolute": delta, "mde_relative": delta / p1,
        "alpha": alpha, "power": power, "allocation": r,
        "n_control": n_control, "n_treatment": n_treatment,
        "n_total": n_control + n_treatment,
    }


def achieved_power(p_control: float, p_treatment: float, n_control: int,
                   n_treatment: int, alpha: float = 0.05) -> float:
    """给定真实效应与样本量，计算双侧检验的实际统计功效。"""
    delta = p_treatment - p_control
    if n_control < 1 or n_treatment < 1:
        return 0.0
    p_bar = (p_control * n_control + p_treatment * n_treatment) / (n_control + n_treatment)
    se_null = math.sqrt(p_bar * (1 - p_bar) * (1 / n_control + 1 / n_treatment))
    se_alt = math.sqrt(p_control * (1 - p_control) / n_control
                       + p_treatment * (1 - p_treatment) / n_treatment)
    if se_alt <= 0:
        return 0.0
    z_crit = norm_ppf(1 - alpha / 2)
    return float(norm_sf((z_crit * se_null - delta) / se_alt)
                 + norm_cdf((-z_crit * se_null - delta) / se_alt))


def minimum_detectable_effect(baseline_rate: float, n_per_group: int,
                              alpha: float = 0.05, power: float = 0.80) -> float:
    """给定样本量反算 MDE（绝对比例），二分搜索。"""
    if not 0 < baseline_rate < 1 or n_per_group < 2:
        raise ValueError("参数不合法")
    lo, hi = 1e-9, min(1.0 - baseline_rate - 1e-9, 1.0)
    for _ in range(200):
        mid = (lo + hi) / 2
        if achieved_power(baseline_rate, baseline_rate + mid, n_per_group, n_per_group, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


# ---------- 两比例 z 检验 ----------
def two_proportion_z_test(n_control: int, conv_control: int,
                          n_treatment: int, conv_treatment: int,
                          alpha: float = 0.05) -> Dict:
    """增量 = 实验组转化率 - 对照组转化率。pooled SE 检验，unpooled Wald CI。"""
    if n_control < 1 or n_treatment < 1:
        raise ValueError("样本量必须大于 0")
    if not 0 <= conv_control <= n_control or not 0 <= conv_treatment <= n_treatment:
        raise ValueError("转化数必须落在 [0, 样本量] 区间")
    if not 0 < alpha < 1:
        raise ValueError("alpha 必须落在 (0, 1)")
    p1 = conv_control / n_control
    p2 = conv_treatment / n_treatment
    diff = p2 - p1
    p_pool = (conv_control + conv_treatment) / (n_control + n_treatment)
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_control + 1 / n_treatment))
    if se_pool <= 0:
        raise ValueError("合并方差为 0，无法检验（两组转化数全为 0 或全量转化）")
    z = diff / se_pool
    p_value = float(2 * norm_sf(abs(z)))
    se_unpool = math.sqrt(p1 * (1 - p1) / n_control + p2 * (1 - p2) / n_treatment)
    z_crit = norm_ppf(1 - alpha / 2)
    ci_low, ci_high = diff - z_crit * se_unpool, diff + z_crit * se_unpool
    return {
        "p_control": p1, "p_treatment": p2,
        "absolute_lift": diff,
        "relative_lift": diff / p1 if p1 > 0 else None,
        "z_statistic": z, "p_value": p_value,
        "ci_low": ci_low, "ci_high": ci_high, "alpha": alpha,
        "significant": bool(p_value < alpha),
        "n_control": n_control, "n_treatment": n_treatment,
        "conv_control": conv_control, "conv_treatment": conv_treatment,
        "achieved_power": achieved_power(p1, p2, n_control, n_treatment, alpha),
    }


# ---------- CUPED 方差缩减 ----------
def cuped_adjust(y: List[float], x: List[float], theta: Optional[float] = None) -> Dict:
    """实验前协变量 x 修正实验后指标 y。需要逐用户级数据，聚合数据不要用。"""
    if len(y) != len(x) or len(y) < 2:
        raise ValueError("y 与 x 必须等长且长度 >= 2")
    n = len(y)
    mean_y = sum(y) / n
    mean_x = sum(x) / n
    var_x = sum((v - mean_x) ** 2 for v in x) / (n - 1)
    var_y = sum((v - mean_y) ** 2 for v in y) / (n - 1)
    if theta is None:
        if var_x > 0:
            cov = sum((y[i] - mean_y) * (x[i] - mean_x) for i in range(n)) / (n - 1)
            theta = cov / var_x
        else:
            theta = 0.0
    y_adj = [y[i] - theta * (x[i] - mean_x) for i in range(n)]
    mean_adj = sum(y_adj) / n
    var_adj = sum((v - mean_adj) ** 2 for v in y_adj) / (n - 1)
    reduction = 1 - var_adj / var_y if var_y > 0 else 0.0
    return {
        "theta": theta, "original_mean": mean_y, "adjusted_mean": mean_adj,
        "variance_reduction": max(0.0, min(reduction, 1.0)),
    }


# ---------- 五道门禁决策 ----------
def is_control_independent(campaign_owner: str, control_owner: str) -> bool:
    """对照组负责人与投放负责人不能是同一人，也不能为空。"""
    a = (campaign_owner or "").strip().lower()
    b = (control_owner or "").strip().lower()
    return bool(a and b and a != b)


def _verdict(verdict: str, verdict_zh: str, reason: str, actions: List[str],
             confidence: str, guardrail_ok: bool, independent: bool) -> Dict:
    return {
        "verdict": verdict, "verdict_zh": verdict_zh, "reason": reason,
        "actions": actions, "confidence": confidence,
        "guardrail_passed": guardrail_ok, "control_independent": independent,
    }


def decide(test_result: Dict, *, planned_n_control: int, planned_n_treatment: int,
           business_threshold: float = 0.003, guardrail_degraded: bool = False,
           guardrail_metric: str = "", campaign_owner: str = "",
           control_owner: str = "", alpha: float = 0.05) -> Dict:
    """顺序：纪律校验 → 护栏 → 样本量 → 显著性 → 业务价值。硬规则不可覆盖。"""
    independent = is_control_independent(campaign_owner, control_owner)
    diff = test_result["absolute_lift"]
    p_value = test_result["p_value"]
    ci_low = test_result["ci_low"]
    ci_high = test_result["ci_high"]
    significant = test_result["significant"]
    n_c = test_result["n_control"]
    n_t = test_result["n_treatment"]

    if p_value < 0.01:
        confidence = "高"
    elif p_value < 0.05:
        confidence = "中"
    else:
        confidence = "低"

    if not independent:
        return _verdict(
            "BLOCKED_CONTROL_LEAK", "阻断：对照组不独立",
            "对照组负责人与投放负责人相同或缺失。优化算法会向易成交人群倾斜，增量不可信。",
            ["指定独立于投放团队的对照负责人", "重新随机分流并保留持续对照组",
             "本次结果仅作参考，不得用于扩产决策"],
            "低", not guardrail_degraded, False,
        )
    if guardrail_degraded:
        return _verdict(
            "GUARDRAIL_BLOCK", "阻断：护栏指标恶化",
            f"护栏指标 {guardrail_metric or '未命名'} 恶化，即使主指标提升也不得扩大。",
            ["定位护栏恶化原因（退款率、投诉率、取消率等）", "修改创意或定向后重测",
             "维持现有产能，不追加预算"],
            confidence, False, True,
        )
    if n_c < planned_n_control or n_t < planned_n_treatment:
        return _verdict(
            "KEEP_RUNNING", "继续测试：样本不足",
            f"对照组 {n_c}/{planned_n_control}，实验组 {n_t}/{planned_n_treatment}。未达到计划样本量前不判胜负。",
            ["按计划样本量继续收集数据", "不要中途反复查看并提前停止（peeking 会抬高假阳性）",
             "达到计划量后再做一次分析"],
            "低", True, True,
        )
    if significant and diff > 0:
        if diff >= business_threshold:
            return _verdict(
                "SCALE", "扩大投放与产能",
                f"增量 {diff * 100:.2f} 个百分点，p={p_value:.4f}，95% CI=[{ci_low * 100:.2f}, {ci_high * 100:.2f}] pp，"
                f"超过业务阈值 {business_threshold * 100:.2f} pp。",
                ["分阶段扩大预算，每阶段保留持续对照组", "同步放大产能，但先锁定供应链关键参数",
                 "监控护栏指标，异常立即回退"],
                confidence, True, True,
            )
        return _verdict(
            "ITERATE", "迭代：统计显著但业务价值不足",
            f"增量 {diff * 100:.2f} pp 虽显著，但低于业务阈值 {business_threshold * 100:.2f} pp，覆盖不了增量成本。",
            ["核算增量毛利是否覆盖获客成本", "只改一个变量（人群/出价/赠品）再测", "不扩大产能"],
            confidence, True, True,
        )
    return _verdict(
        "STOP", "停止：增量不显著",
        f"增量 {diff * 100:.2f} pp，p={p_value:.4f}，95% CI=[{ci_low * 100:.2f}, {ci_high * 100:.2f}] pp 包含 0。"
        "样本量已达标，无法证明广告带来新增销售。",
        ["停止当前创意/人群，归档到失败档案", "换成新假设，每次只改一个变量",
         "复盘样本量假设是否高估了效应"],
        confidence, True, True,
    )


def archive_line(*, title: str, verdict: str, reason: str, n_control: int,
                 n_treatment: int, period: str, lesson: str) -> Dict:
    """生成结构化失败档案条目（STOP/ITERATE 必须归档）。"""
    return {
        "title": title, "verdict": verdict, "reason": reason,
        "n_control": n_control, "n_treatment": n_treatment,
        "period": period, "lesson": lesson,
        "_note": "归档不删除实验，只标记终止状态；经验需可搜索复用",
    }


# ---------- 自检 ----------
def self_test() -> None:
    """不依赖 pytest 的关键性质断言。"""
    assert abs(norm_ppf(0.975) - 1.959963984540054) < 1e-6
    assert abs(norm_cdf(0.0) - 0.5) < 1e-12
    ss = calculate_sample_size(0.008, 0.003)
    assert ss["n_control"] == 16412 and ss["n_treatment"] == 16412, ss
    r = two_proportion_z_test(16500, 132, 16500, 182)
    assert r["significant"] is True and abs(r["p_value"] - 0.00458) < 1e-3, r
    mde = minimum_detectable_effect(0.008, 16412)
    assert abs(mde - 0.003) < 5e-4, mde
    base = dict(planned_n_control=16412, planned_n_treatment=16412,
                campaign_owner="alice", control_owner="bob")
    assert decide(r, **base)["verdict"] == "SCALE"
    assert decide(r, **{**base, "control_owner": "alice"})["verdict"] == "BLOCKED_CONTROL_LEAK"
    assert decide(r, **{**base, "guardrail_degraded": True})["verdict"] == "GUARDRAIL_BLOCK"
    assert decide(r, **{**base, "planned_n_control": 20000})["verdict"] == "KEEP_RUNNING"
    assert decide(r, **{**base, "business_threshold": 0.005})["verdict"] == "ITERATE"
    print("self-test: all assertions passed (ppf/sample-size/z-test/mde/5-gates)")


# ---------- CLI ----------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="增量实验统计与产能决策引擎")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample-size", help="计算每组所需样本量")
    s.add_argument("--baseline", type=float, required=True)
    s.add_argument("--mde", type=float, required=True)
    s.add_argument("--mde-type", choices=["absolute", "relative"], default="absolute")
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--power", type=float, default=0.80)
    s.add_argument("--allocation", type=float, default=1.0)

    a = sub.add_parser("analyze", help="两比例 z 检验：增量 / p 值 / 95% CI")
    a.add_argument("--nc", type=int, required=True, help="对照组样本量")
    a.add_argument("--cc", type=int, required=True, help="对照组转化数")
    a.add_argument("--nt", type=int, required=True, help="实验组样本量")
    a.add_argument("--ct", type=int, required=True, help="实验组转化数")
    a.add_argument("--alpha", type=float, default=0.05)

    m = sub.add_parser("mde", help="给定样本量反算最小可检测效应")
    m.add_argument("--baseline", type=float, required=True)
    m.add_argument("--n", type=int, required=True, help="每组样本量")
    m.add_argument("--alpha", type=float, default=0.05)
    m.add_argument("--power", type=float, default=0.80)

    c = sub.add_parser("cuped", help="CUPED 方差缩减（需逐用户级数据）")
    c.add_argument("--y", required=True, help="实验后指标，逗号分隔")
    c.add_argument("--x", required=True, help="实验前协变量，逗号分隔")

    d = sub.add_parser("decide", help="五道门禁产能决策")
    d.add_argument("--data", required=True, help="analyze 输出的 JSON 文件路径，或 - 表示 stdin")
    d.add_argument("--planned-c", type=int, required=True, help="计划对照组样本量")
    d.add_argument("--planned-t", type=int, required=True, help="计划实验组样本量")
    d.add_argument("--business-threshold", type=float, default=0.003)
    d.add_argument("--guardrail-degraded", action="store_true")
    d.add_argument("--guardrail-metric", default="")
    d.add_argument("--campaign-owner", default="")
    d.add_argument("--control-owner", default="")
    d.add_argument("--alpha", type=float, default=0.05)

    ar = sub.add_parser("archive-line", help="生成结构化失败档案条目")
    for k in ("title", "verdict", "reason", "period", "lesson"):
        ar.add_argument(f"--{k}", required=True)
    ar.add_argument("--n-control", type=int, required=True)
    ar.add_argument("--n-treatment", type=int, required=True)

    sub.add_parser("self-test", help="运行关键性质自检")
    for sp in sub.choices.values():
        sp.add_argument("--json", action="store_true", help="输出 JSON")
    return p


def _print_result(result: Dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    for k, v in result.items():
        if isinstance(v, float):
            v = f"{v:.6f}"
        print(f"{k}: {v}")


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.cmd == "sample-size":
            out = calculate_sample_size(args.baseline, args.mde, args.mde_type,
                                        args.alpha, args.power, args.allocation)
        elif args.cmd == "analyze":
            out = two_proportion_z_test(args.nc, args.cc, args.nt, args.ct, args.alpha)
        elif args.cmd == "mde":
            out = {"mde_absolute": minimum_detectable_effect(
                args.baseline, args.n, args.alpha, args.power)}
        elif args.cmd == "cuped":
            out = cuped_adjust([float(v) for v in args.y.split(",")],
                               [float(v) for v in args.x.split(",")])
        elif args.cmd == "decide":
            raw = sys.stdin.read() if args.data == "-" else open(args.data, encoding="utf-8").read()
            test_result = json.loads(raw)
            out = decide(
                test_result,
                planned_n_control=args.planned_c, planned_n_treatment=args.planned_t,
                business_threshold=args.business_threshold,
                guardrail_degraded=args.guardrail_degraded,
                guardrail_metric=args.guardrail_metric,
                campaign_owner=args.campaign_owner, control_owner=args.control_owner,
                alpha=args.alpha,
            )
        elif args.cmd == "archive-line":
            out = archive_line(
                title=args.title, verdict=args.verdict, reason=args.reason,
                n_control=args.n_control, n_treatment=args.n_treatment,
                period=args.period, lesson=args.lesson,
            )
        elif args.cmd == "self-test":
            self_test()
            return 0
        else:
            raise ValueError(f"未知命令: {args.cmd}")
        _print_result(out, args.json)
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
