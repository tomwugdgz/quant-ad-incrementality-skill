# SSR 满意度评分与三层混合预测（完整判据）

对应脚本 `ssr_rate.py`。算法来源 [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating)（MIT），论文 Maier, Aslak, Fiaschi, Pappas, Wiecki (2025), *Measuring Synthetic Consumer Purchase Intent Using Embeddings-Similarity Ratings*。

## 为什么需要 SSR

双端挖掘回答「该不该做这个产品」，还缺一层：**消费者看到候选产品后，满意度与评价会落在什么分布上**。

SSR 把一段文本评价转成 5 点李克特的**概率分布**，而不是硬贴一个星级。「还行，但外观太丑」本就同时带有 3 分和 4 分的成分，单一数字会丢掉这种不确定性。

## 算法公式（对齐原仓库 compute.py）

| 步骤 | 公式 | 说明 |
|---|---|---|
| 相似度 | γ(r, ℓ) = (1 + cos(r, ℓ)) / 2 | 评价嵌入与参考句嵌入的余弦相似度映射到 [0,1] |
| PMF | pᵢ = (γᵢ − minγ + ε·δ_{i,argmin}) / (Σγ − n·minγ + ε) | 减行内最小相似度后归一化；ε 平滑零概率 |
| 温度 | p'ᵢ = pᵢ^(1/T) / Σⱼ pⱼ^(1/T) | T=0 退化为 one-hot，T 越大越平滑 |
| 总体 | survey_pmf = mean(individual_pmfs) | 所有评价的 PMF 算术平均 |

中文参考句两套并行（`formal`：非常不满意→非常满意；`colloquial`：差得远→特别好），`reference_set_id="mean"` 时取两套 PMF 均值，降低单一措辞偏差。

## 满意度摘要指标（`summarize`）

- `mean_score`：PMF × [1,2,3,4,5] 的期望值，1~5。
- `top2box`：4 分 + 5 分的概率和。
- `bottom2box`：1 分 + 2 分的概率和。
- `concentration = 1 − entropy/ln(5)`：分布集中度，越高越一致。

这些只做期望与熵，不新增预测。

## 嵌入层的诚实边界（可插拔）

- 安装 `sentence-transformers` 时走真实语义嵌入（默认 `all-MiniLM-L6-v2`），标注 `embedding_mode=sentence_transformers` / `semantic_fidelity=semantic_embedding`。
- 未安装时走确定性字符 unigram+bigram 哈希，标注 `embedding_mode=deterministic_hash` / `semantic_fidelity=lexical_only`。**它不是语义嵌入，只做词汇重叠近似，绝不冒充论文的语义相似度。**
- 词汇零重叠导致 PMF 分母为 0（所有 γ 相等）时，按最大熵原则回退为均匀分布（每点 0.2），计入 `degraded_rows` 显式披露。

本地实现不直接安装原包——原包依赖 `sentence-transformers` 与数百 MB 模型下载，离线环境不可跑。公式逐行对齐，嵌入层可插拔。

## 三层混合预测

```
System 2（慢）：LLM 生成合成消费者评价（只输出文本，禁止数字评分）
       ↓
测量层：SSR 评分（文本 → 5 点 Likert PMF → 均值/Top-2-box/集中度）
       ↓
System 1（快）：Laya 快判（choice / score / noul + answer_confidence）
       ↓
融合层：保守规则（SSR 定基准，Laya 可升/降一档，STOP 永不被升级，冲突取保守并记录）
       ↓
输出：样品/预售 · 改一款再测 · 停止
```

### 各层边界

| 层 | 输入 | 产出 | 越界约束 |
|---|---|---|---|
| LLM | 需求 + 候选产品 + 卖点/短板 | 中文评价文本（默认 30 条） | 无 API Key 返回空列表不伪造；文本里禁止数字评分 |
| SSR | 评价文本 | PMF、满意度均值、Top-2-box、集中度 | 不调用外部服务；退化时显式披露 |
| Laya | SSR 摘要 | 建议动作、预售概率、风险评分 | 不可用则如实标注，不做伪造判断 |
| 融合 | 两层信号 | 最终动作 + 一致性置信度 | 一致性取较小值；合成评价再乘 0.7；它不是真实概率 |

### Laya System 1 契约

Laya 是非自回归 System 1 决策引擎，一次前向传播输出：

- `choice`（多选一）：下一步产能动作 `scale / iterate / stop / hold`
- `score`（等级）：证据可信度 `低 / 中 / 高`
- `noul`（是/否概率）：是否值得进入实物样品与付费预售

自动判断只读 `answer_confidence`，**不读 `confidence`**——官方文档明确两者算法不同。选项文字保持简短（Laya 用 192 token 窗口读选项，长选项触发 422 或降准确率）。

### 保守融合纪律（`fuse_prediction`）

1. SSR 定基准动作：`mean_score≥4 且 top2box≥0.6` → `SCALE_SAMPLE`；`bottom2box≥0.4` → `STOP`；否则 `ITERATE`。
2. Laya 建议更保守（STOP < ITERATE < SCALE_SAMPLE）时下调，标记 `overridden=true`，记录冲突。
3. Laya 建议更激进时维持 SSR 基准，仅记录，**不自动升级**。
4. **SSR 判 STOP 时，Laya 任何升级建议都被拒绝**——STOP 永不被升级。
5. 一致性置信度 = min(SSR 集中度, Laya answer_confidence)；合成评价再乘 0.7。它不是真实概率。
6. 所有警告进入 `warnings`：评价<20 条、退化行、Laya 不可用、两层冲突、合成评价、哈希嵌入。

### 关键纪律：合成评价不进真实证据链

- LLM 生成的评价单独存 `satisfaction_predictions` 表，**永不回写需求可信度**——LLM 想象出来的好评不能变成「真实需求证据」。
- 它用于「量产前模拟客户会怎么反应」，不能替代真实客户调研或增量实验。
- 未配置 `AI_API_KEY` 时返回空评价并明确说明，不伪造。

## 字段与降级对照

| 情形 | 输出标记 | 含义 |
|---|---|---|
| 语义嵌入可用 | `semantic_fidelity=semantic_embedding` | 走 sentence-transformers |
| 语义嵌入不可用 | `embedding_mode=deterministic_hash`, `semantic_fidelity=lexical_only` | 字符哈希近似，保真度低 |
| 词汇零重叠 | `degraded_rows>0`, PMF 均匀 (0.2 each) | 最大熵回退，数据无区分力 |
| 合成评价 | `has_real_reviews=false`, 置信度×0.7 | 非真实证据 |
| Laya 不可用 | `laya_action=null`, warnings 追加 | 只用 SSR 基准 |

正式业务判断请安装语义模型并回测校准参考句与温度参数；字符哈希近似只用于本地演示与离线兜底。
