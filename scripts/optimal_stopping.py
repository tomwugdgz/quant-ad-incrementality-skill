#!/usr/bin/env python3
"""37% 最优停止决策引擎（Secretary Problem / Optimal Stopping，零外部依赖）。

数学基础（准确口径，不夸大）：
- 经典秘书问题：n 个候选按随机顺序到达，只能选一次、不可回头，目标是选中全局最优。
- 最优策略：观察前 k 个（只记录不选择），用它们建立基准；从第 k+1 个起，
  遇到第一个严格高于基准的候选立即选择；若始终没有超过，则选最后一个。
- 最优 k 满足 sum_{j=k}^{n-1} 1/j >= 1 的最大 k；当 n 增大时 k/n -> 1/e ≈ 36.8%。
- 选中全局最优的概率 P(k) = (k/n)·sum_{j=k}^{n-1} 1/j，当 n 增大时 P -> 1/e ≈ 36.8%。

诚实边界（必须随结果一起披露）：
- 1/e 是"上述经典约束下的最优"，不是普适最优；它不保证一定找到最优解，
  成功概率上限约 36.8%（即约 63.2% 概率拿不到全局最优，这是理论性质，不是实现缺陷）。
- 适用前提：候选随机顺序、不可回头、单次选择、可比较的单一指标。
  若候选非随机、可回头复选、有多目标或选择有成本，1/e 不再是正确策略。
- 广告场景映射：候选=创意/人群/报价方案，指标=增量或 ROI；观察期数据入 SQLite
  建立基准模型，决策期一旦超过历史最高基准即拍板——目的是减少无休止测试，
  前提是候选顺序近似随机且指标可比。

用法：
    python optimal_stopping.py k --n 20 --json                 # 理论最优观察数与成功率
    python optimal_stopping.py observe --value 0.012 --label "创意A" --db data/stop.sqlite3
    python optimal_stopping.py decide --value 0.015 --label "创意K" --db data/stop.sqlite3 --json
    python optimal_stopping.py status --db data/stop.sqlite3 --json
    python optimal_stopping.py simulate --n 20 --trials 10000 --seed 42 --json
    python optimal_stopping.py evaluate --values '[1,3,2,5,4]' --json   # 给定序列回测该策略
    python optimal_stopping.py self-test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sqlite3
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

E = math.e
ONE_OVER_E = 1.0 / E  # 0.36787944117144233


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------- 数学核心 ----------
def success_probability(n: int, k: int) -> float:
    """P(k) = (k/n)·sum_{j=k}^{n-1} 1/j，选中全局最优的概率。"""
    if not 1 <= k < n:
        raise ValueError("k 必须落在 [1, n-1]")
    return (k / n) * sum(1.0 / j for j in range(k, n))


def optimal_k_exact(n: int) -> int:
    """精确最优观察数：对 P(k) 取 argmax，等价于判据 sum_{j=k}^{n-1} 1/j 的临界点。"""
    if n < 2:
        raise ValueError("候选数 n 必须 >= 2")
    # 尾部调和和 T(k)=sum_{j=k}^{n-1} 1/j；P(k)=(k/n)·T(k)
    tail = [0.0] * (n + 1)
    for j in range(n - 1, 0, -1):
        tail[j] = tail[j + 1] + 1.0 / j
    return max(range(1, n), key=lambda k: (k / n) * tail[k])


def plan(n: int) -> Dict:
    """给出 n 个候选下的理论方案与诚实边界。"""
    if n < 2:
        raise ValueError("候选数 n 必须 >= 2")
    k = optimal_k_exact(n)
    p = success_probability(n, k)
    k_approx = max(1, min(n - 1, math.floor(n * ONE_OVER_E)))
    return {
        "n": n,
        "k_observe": k,
        "observe_ratio": round(k / n, 4),
        "one_over_e": round(ONE_OVER_E, 6),
        "k_approx_floor_ne": k_approx,
        "success_probability": round(p, 6),
        "success_probability_zh": f"{p * 100:.2f}%",
        "rule": "观察前 k 个建基准；之后遇到第一个严格高于基准的候选立即决策；若无则选最后一个",
        "caveats": [
            "1/e 是经典约束（随机顺序、单次选择、不可回头、单一可比指标）下的最优，不是普适最优",
            f"成功概率约 {p * 100:.1f}% 意味着约 {(1 - p) * 100:.1f}% 概率拿不到全局最优——这是理论上限，不是实现缺陷",
            "指标必须可比较；候选顺序应近似随机；若可回头复选或选择有成本，需改用其他策略",
        ],
    }


# ---------- 策略执行（纯函数，便于回测） ----------
def select_by_rule(values: Sequence[float], k: Optional[int] = None) -> Dict:
    """给定候选序列，执行 1/e 策略，返回选中项与是否全局最优。"""
    n = len(values)
    if n < 2:
        raise ValueError("候选序列长度必须 >= 2")
    if k is None:
        k = optimal_k_exact(n)
    if not 1 <= k < n:
        raise ValueError("k 必须落在 [1, n-1]")
    observe = list(values[:k])
    baseline = max(observe)
    chosen_idx, chosen_value, triggered = None, None, False
    for i in range(k, n):
        if values[i] > baseline:
            chosen_idx, chosen_value, triggered = i, values[i], True
            break
    if not triggered:
        chosen_idx, chosen_value = n - 1, values[-1]
    best = max(values)
    return {
        "k": k, "baseline": baseline,
        "chosen_index": chosen_idx, "chosen_value": chosen_value,
        "triggered": triggered,
        "global_best": best,
        "is_global_best": abs(chosen_value - best) < 1e-12,
        "observe_values": observe,
    }


def simulate(n: int, trials: int = 10000, seed: int = 42,
             k: Optional[int] = None) -> Dict:
    """Monte Carlo 验证：随机排列 n 个候选，统计选中全局最优的比例。"""
    if n < 2 or trials < 1:
        raise ValueError("n 必须 >= 2 且 trials >= 1")
    if k is None:
        k = optimal_k_exact(n)
    rng = random.Random(seed)
    successes = 0
    for _ in range(trials):
        ranks = list(range(1, n + 1))  # 1 最差，n 最好；随机到达顺序
        rng.shuffle(ranks)
        r = select_by_rule(ranks, k)
        if r["is_global_best"]:
            successes += 1
    empirical = successes / trials
    theoretical = success_probability(n, k)
    return {
        "n": n, "k": k, "trials": trials, "seed": seed,
        "empirical_success_rate": round(empirical, 6),
        "theoretical_success_rate": round(theoretical, 6),
        "abs_diff": round(abs(empirical - theoretical), 6),
        "caveat": "经验成功率随 trials 收敛到理论值；固定 seed 保证可复现",
    }


# ---------- SQLite 持久化：记录观察期基准 ----------
def _connect(db_path: str):
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS candidates (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        value REAL NOT NULL, label TEXT, phase TEXT NOT NULL,
        created_at TEXT NOT NULL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        candidate_seq INTEGER NOT NULL, value REAL NOT NULL,
        baseline REAL NOT NULL, action TEXT NOT NULL, created_at TEXT NOT NULL)""")
    conn.commit()
    return conn


def init_db(db_path: str, n: int) -> Dict:
    k = optimal_k_exact(n)
    conn = _connect(db_path)
    try:
        conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('n',?)", (str(n),))
        conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('k',?)", (str(k),))
        conn.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('created_at',?)", (_now(),))
        conn.commit()
    finally:
        conn.close()
    return plan(n)


def _get_meta(conn) -> tuple[int, int]:
    rows = dict(conn.execute("SELECT key,value FROM meta").fetchall())
    if "n" not in rows or "k" not in rows:
        raise ValueError("数据库未初始化，请先运行 init --n <候选总数>")
    return int(rows["n"]), int(rows["k"])


def observe(db_path: str, value: float, label: str = "") -> Dict:
    """观察期录入：只记录不决策，用于建立基准。"""
    conn = _connect(db_path)
    try:
        n, k = _get_meta(conn)
        seq = conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] + 1
        phase = "observe" if seq <= k else "decide"
        conn.execute("INSERT INTO candidates(value,label,phase,created_at) VALUES(?,?,?,?)",
                     (value, label or f"候选{seq}", phase, _now()))
        conn.commit()
        obs = [r[0] for r in conn.execute(
            "SELECT value FROM candidates WHERE phase='observe'").fetchall()]
        baseline = max(obs) if obs else None
    finally:
        conn.close()
    return {
        "seq": seq, "n": n, "k": k, "phase": phase,
        "baseline": round(baseline, 6) if baseline is not None else None,
        "message": ("观察期录入，仅建立基准不做决策" if phase == "observe"
                    else "观察期已满，请用 decide 命令进入决策期"),
    }


def decide(db_path: str, value: float, label: str = "") -> Dict:
    """决策期：严格高于观察期基准即 DECIDE_NOW，否则 SKIP。"""
    conn = _connect(db_path)
    try:
        n, k = _get_meta(conn)
        seq = conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] + 1
        if seq <= k:
            raise ValueError(f"仍在观察期（{seq}/{k}），应继续使用 observe 建立基准")
        baseline_row = conn.execute(
            "SELECT MAX(value) FROM candidates WHERE phase='observe'").fetchone()[0]
        if baseline_row is None:
            raise ValueError("观察期无数据，无法建立基准")
        baseline = float(baseline_row)
        action = "DECIDE_NOW" if value > baseline else "SKIP"
        conn.execute("INSERT INTO candidates(value,label,phase,created_at) VALUES(?,?,?,?)",
                     (value, label or f"候选{seq}", "decide", _now()))
        conn.execute("""INSERT INTO decisions(candidate_seq,value,baseline,action,created_at)
                        VALUES(?,?,?,?,?)""", (seq, value, baseline, action, _now()))
        conn.commit()
        decided = conn.execute(
            "SELECT candidate_seq FROM decisions WHERE action='DECIDE_NOW' LIMIT 1").fetchone()
    finally:
        conn.close()
    result = {
        "seq": seq, "value": value, "baseline": round(baseline, 6),
        "action": action, "n": n, "k": k,
        "reason": (f"候选值 {value} > 基准 {baseline}，按 1/e 规则立即决策"
                   if action == "DECIDE_NOW"
                   else f"候选值 {value} <= 基准 {baseline}，跳过继续观察"),
        "already_decided_seq": decided[0] if decided else None,
    }
    if decided:
        result["caveat"] = "规则只允许一次决策；已有决策记录，本次仅作观察"
    return result


def status(db_path: str) -> Dict:
    conn = _connect(db_path)
    try:
        n, k = _get_meta(conn)
        total = conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        obs = [r[0] for r in conn.execute(
            "SELECT value FROM candidates WHERE phase='observe'").fetchall()]
        decisions = conn.execute(
            "SELECT candidate_seq,value,baseline,action FROM decisions").fetchall()
    finally:
        conn.close()
    return {
        "n": n, "k": k, "observe_ratio": round(k / n, 4),
        "recorded": total, "observe_recorded": len(obs),
        "baseline": round(max(obs), 6) if obs else None,
        "phase": "observe" if total <= k else "decide",
        "decisions": [{"seq": d[0], "value": d[1], "baseline": d[2], "action": d[3]}
                      for d in decisions],
    }


# ---------- 自检 ----------
def self_test() -> None:
    assert abs(ONE_OVER_E - 0.367879441171) < 1e-12
    for n in (20, 100, 1000):
        k = optimal_k_exact(n)
        p = success_probability(n, k)
        assert 1 <= k < n
        # 有限 n 的最优成功率从上方收敛到 1/e，恒 >= 1/e
        assert ONE_OVER_E <= p < 1.0, (n, k, p)
    k20 = optimal_k_exact(20)
    assert k20 in (6, 7), k20  # 20 个候选的精确最优观察数
    p1000 = success_probability(1000, optimal_k_exact(1000))
    assert abs(p1000 - ONE_OVER_E) < 0.001, p1000  # 大 n 收敛到 1/e
    # 策略：序列 [1,3,2,5,4]，n=5，k=2，基准=3，遇 5 立即选 -> 全局最优
    r = select_by_rule([1, 3, 2, 5, 4], k=2)
    assert r["triggered"] and r["chosen_value"] == 5 and r["is_global_best"]
    # 无候选超过基准 -> 选最后一个
    r2 = select_by_rule([5, 4, 3, 2, 1], k=2)
    assert not r2["triggered"] and r2["chosen_value"] == 1
    sim = simulate(20, 3000, seed=42)
    assert abs(sim["empirical_success_rate"] - sim["theoretical_success_rate"]) < 0.03, sim
    print("self-test: all assertions passed (k/policy/simulate)")


# ---------- CLI ----------
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="37% 最优停止决策引擎（Secretary Problem）")
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("k", help="理论最优观察数与成功率")
    k.add_argument("--n", type=int, required=True)

    i = sub.add_parser("init", help="初始化候选库（设定候选总数 n）")
    i.add_argument("--n", type=int, required=True)
    i.add_argument("--db", default="data/optimal_stopping.sqlite3")

    o = sub.add_parser("observe", help="观察期录入候选（只记录不决策）")
    o.add_argument("--value", type=float, required=True)
    o.add_argument("--label", default="")
    o.add_argument("--db", default="data/optimal_stopping.sqlite3")

    d = sub.add_parser("decide", help="决策期：超基准即 DECIDE_NOW")
    d.add_argument("--value", type=float, required=True)
    d.add_argument("--label", default="")
    d.add_argument("--db", default="data/optimal_stopping.sqlite3")

    s = sub.add_parser("status", help="查看基准、阶段与决策记录")
    s.add_argument("--db", default="data/optimal_stopping.sqlite3")

    sim = sub.add_parser("simulate", help="Monte Carlo 验证 1/e 成功率")
    sim.add_argument("--n", type=int, required=True)
    sim.add_argument("--trials", type=int, default=10000)
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--k", type=int, default=None)

    ev = sub.add_parser("evaluate", help="给定候选序列回测策略")
    ev.add_argument("--values", required=True, help="JSON 数组，如 '[1,3,2,5,4]'")
    ev.add_argument("--k", type=int, default=None)

    sub.add_parser("self-test")
    for sp in sub.choices.values():
        sp.add_argument("--json", action="store_true", help="输出 JSON")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.cmd == "k":
            out = plan(args.n)
        elif args.cmd == "init":
            out = init_db(args.db, args.n)
        elif args.cmd == "observe":
            out = observe(args.db, args.value, args.label)
        elif args.cmd == "decide":
            out = decide(args.db, args.value, args.label)
        elif args.cmd == "status":
            out = status(args.db)
        elif args.cmd == "simulate":
            out = simulate(args.n, args.trials, args.seed, args.k)
        elif args.cmd == "evaluate":
            values = json.loads(args.values)
            if not isinstance(values, list) or len(values) < 2:
                raise ValueError("--values 必须是长度 >= 2 的 JSON 数组")
            out = select_by_rule([float(v) for v in values], args.k)
            out["caveat"] = "回测仅验证策略在此序列上的表现，不代表普适有效性"
        elif args.cmd == "self-test":
            self_test()
            return 0
        else:
            raise ValueError(f"未知命令: {args.cmd}")
        print(json.dumps(out, ensure_ascii=False, indent=2) if args.json else
              "\n".join(f"{k}: {v}" for k, v in out.items()))
        return 0
    except (ValueError, OSError, sqlite3.Error, json.JSONDecodeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
