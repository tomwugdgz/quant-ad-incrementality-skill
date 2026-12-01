#!/usr/bin/env python3
"""SSR（Semantic-Similarity Rating）满意度评分引擎（零外部依赖，纯标准库）。

算法来源（MIT License）：
- 仓库：https://github.com/pymc-labs/semantic-similarity-rating
- 论文：Maier, Aslak, Fiaschi, Pappas, Wiecki (2025),
  Measuring Synthetic Consumer Purchase Intent Using Embeddings-Similarity Ratings

公式（对齐原仓库 compute.py）：
  γ(r, ℓ) = (1 + cosine(r, ℓ)) / 2
  p_i = (γ_i - min γ + ε·δ_{i,argmin}) / (Σγ - n·min γ + ε)
  温度缩放：p'_i = p_i^(1/T) / Σ_j p_j^(1/T)
  总体 PMF = 各条回答 PMF 的算术平均

嵌入层可插拔：
- 安装 sentence-transformers 时走真实语义嵌入（诚实标注 semantic_embedding）。
- 未安装时走确定性字符 unigram+bigram 哈希，标注 deterministic_hash / lexical_only，
  词汇零重叠导致分母为 0 时最大熵回退为均匀分布并计入 degraded_rows，绝不冒充语义相似度。

用法：
    python ssr_rate.py rate --texts '["特别好，电脑包没湿","外观太丑像快递制服","还行吧"]' --json
    python ssr_rate.py rate --file reviews.json --json
    python ssr_rate.py fuse --ssr ssr_result.json --laya '{"action":"SCALE_SAMPLE","answer_confidence":0.7}' \
        --has-real --json
    python ssr_rate.py self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

LIKERT_REFERENCE_SETS: Dict[str, List[str]] = {
    "formal": ["非常不满意", "不满意", "一般", "满意", "非常满意"],
    "colloquial": ["差得远", "不太行", "说不好", "还行", "特别好"],
}
LIKERT_POINTS = [1, 2, 3, 4, 5]
HASH_DIM = 256
N_REF = len(LIKERT_POINTS)

_ACTION_RANK = {"STOP": 0, "ITERATE": 1, "SCALE_SAMPLE": 2}
_RANK_ACTION = {v: k for k, v in _ACTION_RANK.items()}
_SYNTHETIC_DISCOUNT = 0.7


# ---------- 向量运算（纯标准库） ----------
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _unit(v: Sequence[float]) -> List[float]:
    n = _norm(v)
    return [x / n for x in v] if n > 0 else list(v)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na, nb = _norm(a), _norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return _dot(a, b) / (na * nb)


# ---------- 嵌入层 ----------
@lru_cache(maxsize=1)
def _sentence_model():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        return None


def _stable_bucket(token: str, dim: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dim


def _hash_encode(texts: Sequence[str], dim: int = HASH_DIM) -> List[List[float]]:
    """确定性字符 unigram + bigram 哈希向量，L2 归一化。非语义嵌入。"""
    out: List[List[float]] = []
    for text in texts:
        clean = "".join(str(text).split())
        counters: Dict[int, float] = {}
        if clean:
            for i, ch in enumerate(clean):
                b = _stable_bucket("u:" + ch, dim)
                counters[b] = counters.get(b, 0.0) + 1.0
                if i + 1 < len(clean):
                    bb = _stable_bucket("b:" + ch + clean[i + 1], dim)
                    counters[bb] = counters.get(bb, 0.0) + 0.5
        vec = [0.0] * dim
        for idx, val in counters.items():
            vec[idx] = val
        out.append(_unit(vec))
    return out


def encode_texts(texts: Sequence[str]) -> tuple[List[List[float]], str]:
    """返回 (嵌入矩阵, 模式)。真实模型优先，失败则哈希并标注。"""
    if not texts:
        return [], "empty"
    model = _sentence_model()
    if model is not None:
        try:
            arr = [list(map(float, row)) for row in model.encode(list(texts))]
            if len(arr) == len(texts):
                return arr, "sentence_transformers"
        except Exception:
            pass
    return _hash_encode(texts), "deterministic_hash"


# ---------- 原算法公式 ----------
def gamma_similarity(responses: Sequence[Sequence[float]],
                     likerts: Sequence[Sequence[float]]) -> List[List[float]]:
    """γ(r, ℓ) = (1 + cosine) / 2，落在 [0,1]。行=回答，列=参考句。"""
    return [[(1 + _cosine(r, l)) / 2 for l in likerts] for r in responses]


def similarities_to_pmf(similarities: Sequence[Sequence[float]],
                        epsilon: float = 0.0) -> List[List[float]]:
    """SSR 主公式：减去行内最小相似度后归一化，epsilon 平滑最小项；全相等时均匀回退。"""
    out: List[List[float]] = []
    uniform = 1.0 / N_REF
    for row in similarities:
        row = list(row)
        cmin, csum = min(row), sum(row)
        denominator = csum - N_REF * cmin + epsilon
        if abs(denominator) < 1e-12:
            out.append([uniform] * N_REF)
            continue
        numerator = [v - cmin for v in row]
        amin = row.index(cmin)
        numerator[amin] += epsilon
        out.append([v / denominator for v in numerator])
    return out


def scale_pmf(pmf: Sequence[float], temperature: float = 1.0) -> List[float]:
    """p'_i = p_i^(1/T) 归一化。"""
    if temperature <= 0:
        # one-hot 退化：均匀输入保持不变
        if all(abs(p - pmf[0]) < 1e-12 for p in pmf):
            return list(pmf)
        out = [0.0] * len(pmf)
        out[max(range(len(pmf)), key=lambda i: pmf[i])] = 1.0
        return out
    scaled = [p ** (1.0 / temperature) for p in pmf]
    total = sum(scaled)
    return [p / total for p in scaled] if total > 0 else [1.0 / len(pmf)] * len(pmf)


def rate_responses(texts: Sequence[str], reference_set_id: str = "mean",
                   temperature: float = 1.0, epsilon: float = 0.0) -> Dict:
    """评价文本 → 5 点李克特 PMF。"""
    texts = [str(t) for t in texts]
    if not texts:
        raise ValueError("texts 不能为空")
    if temperature <= 0 or temperature > 5:
        raise ValueError("temperature 必须落在 (0, 5]，one-hot 请用极小值或 0")
    if epsilon < 0:
        raise ValueError("epsilon 不能为负")
    if reference_set_id != "mean" and reference_set_id not in LIKERT_REFERENCE_SETS:
        raise ValueError(f"未知参考集：{reference_set_id}")

    response_matrix, mode = encode_texts(texts)
    sets = sorted(LIKERT_REFERENCE_SETS) if reference_set_id == "mean" else [reference_set_id]
    pmfs_per_set: List[List[List[float]]] = []
    for sid in sets:
        ref_matrix, _ = encode_texts(LIKERT_REFERENCE_SETS[sid])
        sim = gamma_similarity(response_matrix, ref_matrix)
        pmf = similarities_to_pmf(sim, epsilon)
        pmfs_per_set.append([scale_pmf(row, temperature) for row in pmf])

    uniform = 1.0 / N_REF
    n_sets = len(pmfs_per_set)
    individual = [
        [sum(pmfs_per_set[s][i][j] for s in range(n_sets)) / n_sets for j in range(N_REF)]
        for i in range(len(texts))
    ]
    # 与原项目一致：基于跨参考集平均后的 PMF 判断退化（每行全等于均匀分布）
    degraded_rows = sum(
        1 for row in individual
        if all(abs(p - uniform) < 1e-9 for p in row)
    )
    survey = [sum(row[j] for row in individual) / len(individual) for j in range(N_REF)]
    return {
        "n": len(texts), "reference_set_id": reference_set_id,
        "temperature": temperature, "epsilon": epsilon,
        "embedding_mode": mode,
        "semantic_fidelity": "semantic_embedding" if mode == "sentence_transformers" else "lexical_only",
        "degraded_rows": degraded_rows,
        "reference_sentences": (
            LIKERT_REFERENCE_SETS["formal"] + LIKERT_REFERENCE_SETS["colloquial"]
            if reference_set_id == "mean" else LIKERT_REFERENCE_SETS[reference_set_id]
        ),
        "likert_points": LIKERT_POINTS,
        "individual_pmfs": [[round(x, 6) for x in row] for row in individual],
        "survey_pmf": [round(x, 6) for x in survey],
    }


def summarize(result: Dict) -> Dict:
    """从 PMF 导出满意度指标：均值、Top-2-box、底-2-box、集中度。不新增预测。"""
    pmf = [p / sum(result["survey_pmf"]) for p in result["survey_pmf"]]
    mean_score = sum(p * pt for p, pt in zip(pmf, LIKERT_POINTS))
    top2, bottom2 = sum(pmf[3:]), sum(pmf[:2])
    entropy = -sum(p * math.log(p) for p in pmf if p > 0)
    concentration = 1 - entropy / math.log(N_REF)
    return {
        "n": result["n"], "mean_score": round(mean_score, 4),
        "top2box": round(top2, 4), "bottom2box": round(bottom2, 4),
        "entropy": round(entropy, 4), "concentration": round(concentration, 4),
        "pmf": result["survey_pmf"],
        "embedding_mode": result["embedding_mode"],
        "semantic_fidelity": result["semantic_fidelity"],
        "degraded_rows": result["degraded_rows"],
    }


def rate_satisfaction(texts: Sequence[str], **kwargs) -> Dict:
    return summarize(rate_responses(texts, **kwargs))


# ---------- 保守融合 ----------
def _ssr_action(ssr: Dict) -> str:
    if ssr["mean_score"] >= 4.0 and ssr["top2box"] >= 0.6:
        return "SCALE_SAMPLE"
    if ssr["bottom2box"] >= 0.4:
        return "STOP"
    return "ITERATE"


def fuse_prediction(ssr: Dict, laya: Optional[Dict], has_real_reviews: bool) -> Dict:
    """SSR 定基准，Laya 可升/降一档，STOP 永不被升级；冲突取保守 + 记录。"""
    warnings: List[str] = []
    base = _ssr_action(ssr)
    final = base
    overridden = False
    if laya and laya.get("action"):
        la = laya["action"]
        if base == "STOP":
            if la != "STOP":
                warnings.append("SSR 判定 STOP，Laya 建议升级——按纪律不升级，维持 STOP")
        elif _ACTION_RANK.get(la, 1) < _ACTION_RANK[base]:
            final = la
            overridden = True
            warnings.append(f"Laya 建议更保守动作 {la}，已下调（冲突取保守）")
        elif _ACTION_RANK.get(la, 1) > _ACTION_RANK[base] and base != "STOP":
            warnings.append(f"Laya 建议更激进动作 {la}，SSR 基准维持 {base}")
    confidence = min(ssr.get("concentration", 0.5), laya.get("answer_confidence", 1.0)) if laya else ssr.get("concentration", 0.5)
    if not has_real_reviews:
        confidence *= _SYNTHETIC_DISCOUNT
        warnings.append("评价为 LLM 合成：置信度乘 0.7 折扣，不能替代真实调研或增量实验")
    if ssr.get("degraded_rows", 0) > 0:
        warnings.append(f"SSR 有 {ssr['degraded_rows']} 行退化为均匀分布（词汇零重叠），语义保真度低")
    if ssr.get("embedding_mode") == "deterministic_hash":
        warnings.append("未安装 sentence-transformers，使用字符哈希近似，lexical_only")
    return {
        "final_action": final, "ssr_action": base,
        "laya_action": laya.get("action") if laya else None,
        "overridden": overridden, "confidence": round(confidence, 4),
        "has_real_reviews": has_real_reviews, "warnings": warnings,
        "_note": "STOP 永不被升级；合成评价不回写需求可信度",
    }


def self_test() -> None:
    texts = ["特别好，电脑包一点没湿", "外观太丑像快递制服", "还行吧"]
    r = rate_responses(texts)
    pmf = r["survey_pmf"]
    assert len(pmf) == 5 and abs(sum(pmf) - 1) < 1e-3
    assert r["embedding_mode"] in ("deterministic_hash", "sentence_transformers")
    s = summarize(r)
    assert 1 <= s["mean_score"] <= 5
    assert abs(gamma_similarity([[1, 0]], [[1, 0]])[0][0] - 1.0) < 1e-12
    assert abs(gamma_similarity([[1, 0]], [[-1, 0]])[0][0] - 0.0) < 1e-12
    assert all(abs(p - 0.2) < 1e-9 for p in similarities_to_pmf([[0.5] * 5])[0])
    f = fuse_prediction({"mean_score": 2.0, "bottom2box": 0.6, "top2box": 0.1,
                         "concentration": 0.8, "degraded_rows": 0,
                         "embedding_mode": "sentence_transformers"},
                        {"action": "SCALE_SAMPLE", "answer_confidence": 0.9}, True)
    assert f["final_action"] == "STOP" and f["overridden"] is False
    f2 = fuse_prediction({"mean_score": 4.5, "bottom2box": 0.0, "top2box": 0.8,
                          "concentration": 0.9, "degraded_rows": 0,
                          "embedding_mode": "sentence_transformers"},
                         {"action": "ITERATE", "answer_confidence": 0.8}, False)
    assert f2["final_action"] == "ITERATE" and f2["overridden"] is True
    assert f2["confidence"] <= 0.9 * 0.7
    print("self-test: all assertions passed (gamma/pmf/temperature/fusion)")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SSR 满意度评分与保守融合引擎")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rate", help="评价文本 → Likert PMF + 满意度摘要")
    r.add_argument("--texts", help="JSON 数组字符串")
    r.add_argument("--file", help="JSON 文件路径（字符串数组）")
    r.add_argument("--reference-set", default="mean", choices=["mean", "formal", "colloquial"])
    r.add_argument("--temperature", type=float, default=1.0)
    r.add_argument("--epsilon", type=float, default=0.0)
    f = sub.add_parser("fuse", help="SSR + Laya 保守融合")
    f.add_argument("--ssr", required=True, help="rate 输出的 JSON 文件路径")
    f.add_argument("--laya", help="Laya 信号 JSON：{action, answer_confidence}")
    f.add_argument("--has-real", action="store_true", help="评价来自真实客户（非合成）")
    sub.add_parser("self-test")
    for sp in sub.choices.values():
        sp.add_argument("--json", action="store_true", help="输出 JSON")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.cmd == "rate":
            if args.file:
                texts = json.load(open(args.file, encoding="utf-8"))
            elif args.texts:
                texts = json.loads(args.texts)
            else:
                raise ValueError("需要 --texts 或 --file")
            out = rate_satisfaction(texts, reference_set_id=args.reference_set,
                                    temperature=args.temperature, epsilon=args.epsilon)
        elif args.cmd == "fuse":
            ssr = json.load(open(args.ssr, encoding="utf-8"))
            laya = json.loads(args.laya) if args.laya else None
            out = fuse_prediction(ssr, laya, args.has_real)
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
