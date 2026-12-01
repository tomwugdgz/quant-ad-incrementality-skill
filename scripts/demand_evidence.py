#!/usr/bin/env python3
"""需求本体论 + 双端挖掘引擎（零外部依赖，纯标准库）。

与项目 ad-incrementality-lab 的 demand_ontology.py / dual_mining.py 公式一致。
核心理念：商品是企业提供的答案，需求才是消费者提出的问题。假设从需求本体派生，
实验结论回写验证或证伪需求——形成本体闭环。

用法：
    python demand_evidence.py score-demand --evidence evidence.json --json
    python demand_evidence.py completeness --demand demand.json --solutions solutions.json --json
    python demand_evidence.py draft-hypothesis --demand demand.json --solutions solutions.json --json
    python demand_evidence.py status --evidence evidence.json --hypotheses 1 --running 0 --json
    python demand_evidence.py mine --demand demand.json --products products.json --surveys surveys.json --json
    python demand_evidence.py self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Optional

MOTIVATION_DIMS = {
    "functional": "功能", "emotional": "情绪",
    "identity": "身份", "social": "社会关系",
}

EVIDENCE_TIERS: Dict[str, Dict] = {
    "like": {"weight": 0.10, "zh": "点赞 / 互动", "proves": "存在注意力，不证明购买意愿"},
    "comment": {"weight": 0.30, "zh": "评论 / 用户原声", "proves": "用户陈述了问题（需求存在性）"},
    "search": {"weight": 0.50, "zh": "主动搜索", "proves": "用户主动表达需求"},
    "preorder": {"weight": 0.80, "zh": "预售 / 加购", "proves": "用钱投票的前置承诺"},
    "repurchase": {"weight": 1.00, "zh": "复购 / 付费", "proves": "用钱投票的兑现（最强信号）"},
    "experiment": {"weight": 1.00, "zh": "增量实验", "proves": "受控实验带来的因果证据"},
}

SOURCE_TYPES = {"organic": 1.0, "algorithmic": 0.6, "paid": 0.4}
DEMAND_STATUSES = ["OBSERVED", "HYPOTHESIZED", "TESTING", "VALIDATED", "FALSIFIED"]
STATUS_ZH = {
    "OBSERVED": "观察到信号", "HYPOTHESIZED": "已派生假设", "TESTING": "实验进行中",
    "VALIDATED": "已验证（实验正向）", "FALSIFIED": "已证伪（实验负向）",
}
ADEQUACY_LEVELS = [(1000, "可支撑人群细分与定价区间"), (300, "可支撑痛点排序与动机结构"),
                   (100, "只能看方向性信号"), (0, "<30 不足以支撑任何结论")]

_SATURATION_K = 100.0


def _saturation(volume: float) -> float:
    v = max(float(volume), 0.0)
    return v / (v + _SATURATION_K)


def score_evidence(tier: str, volume: float, source_type: str = "organic",
                   polarity: str = "positive") -> Dict:
    """单条证据贡献 = 层级权重 × 信源折扣 × 体积饱和；负向证据不加分。"""
    if tier not in EVIDENCE_TIERS:
        raise ValueError(f"未知证据层级: {tier}")
    if source_type not in SOURCE_TYPES:
        raise ValueError(f"未知信源类型: {source_type}")
    if polarity not in ("positive", "negative"):
        raise ValueError("polarity 只能是 positive / negative")
    info = EVIDENCE_TIERS[tier]
    contribution = 0.0 if polarity == "negative" else \
        info["weight"] * SOURCE_TYPES[source_type] * _saturation(volume)
    return {
        "tier": tier, "tier_zh": info["zh"], "weight": info["weight"],
        "source_type": source_type, "source_reliability": SOURCE_TYPES[source_type],
        "polarity": polarity, "saturation": round(_saturation(volume), 4),
        "contribution": round(contribution, 4), "proves": info["proves"],
    }


def score_demand(evidence_rows: List[Dict]) -> Dict:
    """汇总需求证据 → 总可信度 0~1 + 诊断警告。"""
    contributions: List[Dict] = []
    total = 0.0
    tiers_seen = set()
    weak_only = True
    for row in evidence_rows:
        try:
            s = score_evidence(row.get("tier", "like"), row.get("volume", 0),
                               row.get("source_type", "organic"), row.get("polarity", "positive"))
        except ValueError:
            continue  # 脏数据不参与评分，也不让评分崩溃
        contributions.append(s)
        total += s["contribution"]
        tiers_seen.add(s["tier"])
        if s["tier"] in ("preorder", "repurchase", "experiment"):
            weak_only = False
    total = min(total, 1.0)
    warnings: List[str] = []
    if weak_only:
        warnings.append("证据全部来自弱信号层（点赞/评论/搜索），尚无付费行为或实验验证——"
                        "存在需求信号，不等于存在商业机会")
    algo_paid = [c for c in contributions
                 if c["source_type"] in ("algorithmic", "paid") and c["polarity"] == "positive"]
    if algo_paid and not any(c["source_type"] == "organic" for c in contributions):
        warnings.append("正向证据全部来自算法放大或付费制造的热度——这可能是幻觉而非需求")
    return {
        "credibility": round(total, 4), "contribution_breakdown": contributions,
        "tiers_seen": sorted(tiers_seen), "warnings": warnings,
    }


def demand_completeness(demand: Dict, solutions: List[Dict]) -> Dict:
    """五要素完整性：人群、情境、动机、取舍、含替代品的解法空间，每项 0.2。"""
    checks = [
        {"item": "特定人群", "ok": bool((demand.get("crowd") or "").strip()),
         "hint": "需求必须归属于具体人群，不是'所有人'"},
        {"item": "特定情境", "ok": bool((demand.get("situation") or "").strip()),
         "hint": "需求在什么场景下出现？没有情境就没有边界"},
        {"item": "动机维度", "ok": bool(demand.get("motivations") or []),
         "hint": "功能 / 情绪 / 身份 / 社会关系，至少声明一维"},
        {"item": "愿意做的取舍", "ok": bool((demand.get("tradeoff") or "").strip()),
         "hint": "消费者愿意付出什么（钱/时间/不便）？没有取舍就没有定价空间"},
        {"item": "解法空间（含替代品）",
         "ok": bool(solutions) and any(s.get("kind") == "substitute" for s in solutions),
         "hint": "列出所有能满足该需求的解法与替代品，竞争格局才完整"},
    ]
    return {
        "score": round(0.2 * sum(1 for c in checks if c["ok"]), 2),
        "checks": checks, "missing": [c["item"] for c in checks if not c["ok"]],
    }


def derive_status(evidence_rows: List[Dict], hypotheses_count: int = 0,
                  running_experiments: int = 0) -> str:
    """状态机：验证/证伪 > 测试中 > 有假设 > 观察到。"""
    exp_rows = [r for r in evidence_rows if r.get("tier") == "experiment"]
    pos = sum(1 for r in exp_rows if r.get("polarity") == "positive")
    neg = sum(1 for r in exp_rows if r.get("polarity") == "negative")
    if pos > 0:
        return "VALIDATED"
    if exp_rows and neg > 0 and pos == 0:
        return "FALSIFIED"
    if running_experiments > 0:
        return "TESTING"
    if hypotheses_count > 0:
        return "HYPOTHESIZED"
    return "OBSERVED"


def draft_hypothesis(demand: Dict, solutions: List[Dict]) -> Dict:
    """从需求本体生成四步法第一步假设草稿。"""
    dims_zh = " / ".join(MOTIVATION_DIMS.get(d, d) for d in (demand.get("motivations") or [])) or "未声明"
    subs = [s["name"] for s in solutions if s.get("kind") == "substitute"]
    subs_text = "、".join(subs) if subs else "暂无替代品记录"
    product = next((s["name"] for s in solutions if s.get("kind") == "product"), "待定答案")
    return {
        "title": f"【{demand.get('title', '未命名需求')}】测试：{product}",
        "audience": demand.get("crowd", "未声明人群"),
        "pain_point": f"情境：{demand.get('situation', '未声明情境')}；动机维度：{dims_zh}",
        "selling_point": f"答案={product}；取舍={demand.get('tradeoff', '未声明')}",
        "expected_result": f"在该情境下胜过替代品（{subs_text}），转化率显著高于对照",
    }


# ---------- 双端挖掘 ----------
def _wtp_median(values: List[float]) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def aggregate_survey(responses: List[Dict]) -> Dict:
    """调研聚合：痛点提及率、动机分布、支付意愿中位数、样本充足度。"""
    n = len(responses)
    if n == 0:
        return {"n": 0, "warning": "无调研数据，需求端判断不可信"}
    pain_counts: Dict[str, int] = {}
    motivation_counts: Dict[str, int] = {}
    wtp_values: List[float] = []
    for r in responses:
        pain = (r.get("pain_quote") or "").strip()
        if pain:
            pain_counts[pain] = pain_counts.get(pain, 0) + 1
        m = r.get("motivation")
        if m:
            motivation_counts[m] = motivation_counts.get(m, 0) + 1
        try:
            wtp_values.append(float(r["wtp"]))
        except (KeyError, TypeError, ValueError):
            pass
    top_pains = sorted(pain_counts.items(), key=lambda kv: -kv[1])[:5]
    pain_rates = {p: round(c / n, 4) for p, c in top_pains}
    adequacy = next(zh for threshold, zh in ADEQUACY_LEVELS if n >= threshold)
    warnings: List[str] = []
    if n < 30:
        warnings.append("样本不足 30，不足以支撑任何结论")
    low_freq = [p for p, rate in pain_rates.items() if rate < 0.20]
    if low_freq:
        warnings.append("存在提及率 <20% 的痛点：需求可能真实但低频，慎做大投入")
    return {
        "n": n, "pain_mention_rate": pain_rates,
        "motivation_distribution": {k: round(v / n, 4) for k, v in motivation_counts.items()},
        "wtp_median": _wtp_median(wtp_values), "adequacy": adequacy, "warnings": warnings,
    }


def product_coverage(products: List[Dict], demand_motivations: List[str]) -> Dict:
    """产品端覆盖度：动机覆盖、供给空白、价格带。"""
    if not products:
        return {"n": 0, "coverage": 0.0, "gap": 1.0,
                "warning": "产品端无盘点记录，供给空白判断不可信"}
    covered = set()
    prices: List[float] = []
    for p in products:
        for m in (p.get("covered_motivations") or []):
            covered.add(m)
        try:
            prices.append(float(p["price"]))
        except (KeyError, TypeError, ValueError):
            pass
    dims = set(demand_motivations) | covered
    coverage = len(covered & set(demand_motivations)) / len(dims) if dims else 0.0
    return {
        "n": len(products), "coverage": round(coverage, 4),
        "gap": round(1.0 - coverage, 4),
        "price_band": [min(prices), max(prices)] if prices else None,
        "uncovered_motivations": sorted(set(demand_motivations) - covered),
        "warnings": [] if products else ["产品端无盘点记录，供给空白判断不可信"],
    }


def mine_opportunity(demand_snapshot: Dict, products: List[Dict],
                     surveys: List[Dict]) -> Dict:
    """机会分 = 需求强度 × 供给空白 × 定义完整性加成；输出四象限建议。"""
    demand = demand_snapshot.get("demand", demand_snapshot)
    solutions = demand_snapshot.get("solutions", [])
    evidence = demand_snapshot.get("evidence", [])
    credibility = demand_snapshot.get("credibility")
    if credibility is None:
        credibility = score_demand(evidence)["credibility"]
    completeness = demand_snapshot.get("completeness")
    if completeness is None:
        completeness = demand_completeness(demand, solutions)["score"]
    survey = aggregate_survey(surveys)
    prod = product_coverage(products, demand.get("motivations") or [])
    strength = credibility
    gap = prod["gap"]
    bonus = 0.5 + 0.5 * completeness  # 定义残缺时惩罚
    score = round(strength * gap * bonus, 4)
    if strength >= 0.5 and gap >= 0.5:
        verdict, action = "优先生产", "空白维度做主打卖点；增量实验验证后再扩产能"
    elif strength >= 0.5 and gap < 0.5:
        verdict, action = "差异化切入", "不做同质新品；在未覆盖细节或价格带做运营型差异"
    elif strength < 0.5 and gap >= 0.5:
        verdict, action = "先补证据再生产", "小范围测试与预售验证付费意愿，量产保持冻结"
    else:
        verdict, action = "观察与撤出", "双端都弱：归档认知，资源转投其他需求"
    warnings = survey["warnings"] + prod["warnings"]
    wtp_median = survey["wtp_median"]
    if wtp_median is not None and prod["price_band"] and wtp_median > prod["price_band"][1]:
        warnings.append("支付意愿中位数高于现有价格带上限，存在定价空间")
    return {
        "title": demand.get("title", ""), "opportunity_score": score,
        "demand_strength": strength, "supply_gap": gap, "completeness": completeness,
        "verdict": verdict, "action": action,
        "survey": survey, "product": prod, "warnings": warnings,
    }


def self_test() -> None:
    assert abs(_saturation(100) - 0.5) < 1e-12
    ev = [
        {"tier": "like", "volume": 10000, "source_type": "algorithmic"},
        {"tier": "comment", "volume": 2000, "source_type": "organic"},
    ]
    s = score_demand(ev)
    assert 0 < s["credibility"] < 1
    # 全部来自算法/付费热度才触发幻觉警告
    ev_algo = [{"tier": "like", "volume": 10000, "source_type": "algorithmic"},
               {"tier": "comment", "volume": 2000, "source_type": "paid"}]
    assert any("幻觉" in w for w in score_demand(ev_algo)["warnings"])
    demand = {"title": "雨天电瓶车通勤", "crowd": "上班族", "situation": "下雨早高峰",
              "motivations": ["functional"], "tradeoff": "愿付溢价"}
    sols = [{"name": "加长雨衣", "kind": "product"}, {"name": "防水电脑包", "kind": "substitute"}]
    c = demand_completeness(demand, sols)
    assert c["score"] == 1.0
    assert derive_status([{"tier": "experiment", "polarity": "positive"}]) == "VALIDATED"
    h = draft_hypothesis(demand, sols)
    assert "防水电脑包" in h["expected_result"]
    o = mine_opportunity({"demand": demand, "solutions": sols, "evidence": ev},
                         [{"name": "某雨衣", "price": 89, "covered_motivations": []}],
                         [{"pain_quote": "罩不住电脑包", "motivation": "functional", "wtp": 99}])
    assert 0 <= o["opportunity_score"] <= 1
    print("self-test: all assertions passed (evidence/completeness/status/mining)")


def _load(path: str):
    return json.load(open(path, encoding="utf-8"))


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="需求本体论与双端挖掘引擎")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("score-demand", "status"):
        s = sub.add_parser(name)
        s.add_argument("--evidence", required=True)
        if name == "status":
            s.add_argument("--hypotheses", type=int, default=0)
            s.add_argument("--running", type=int, default=0)
    for name in ("completeness", "draft-hypothesis"):
        s = sub.add_parser(name)
        s.add_argument("--demand", required=True)
        s.add_argument("--solutions", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--demand", required=True)
    m.add_argument("--products", required=True)
    m.add_argument("--surveys", required=True)
    sub.add_parser("self-test")
    for sp in sub.choices.values():
        sp.add_argument("--json", action="store_true", help="输出 JSON")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.cmd == "score-demand":
            out = score_demand(_load(args.evidence))
        elif args.cmd == "status":
            out = {"status": derive_status(_load(args.evidence), args.hypotheses, args.running)}
            out["status_zh"] = STATUS_ZH[out["status"]]
        elif args.cmd == "completeness":
            out = demand_completeness(_load(args.demand), _load(args.solutions))
        elif args.cmd == "draft-hypothesis":
            out = draft_hypothesis(_load(args.demand), _load(args.solutions))
        elif args.cmd == "mine":
            out = mine_opportunity(_load(args.demand), _load(args.products), _load(args.surveys))
        elif args.cmd == "self-test":
            self_test()
            return 0
        else:
            raise ValueError(f"未知命令: {args.cmd}")
        print(json.dumps(out, ensure_ascii=False, indent=2) if args.json else
              "\n".join(f"{k}: {v}" for k, v in out.items()))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
