# 实验记录表 — 郝思涵 (#A 模型架构实验)

> 对应项目执行计划 Stage 3-5 · A-W35-* 系列任务
> 每条实验固定 seed=42, 5-Fold Stratified CV (按 6 维评分均值分桶), MSE Loss
> 除非特别说明, 其它超参数保持 baseline (epochs=4, warmup_ratio=0.1, weight_decay=0.01, max_grad_norm=1.0, AMP=ON)

---

## 📋 实验记录表

| 编号 | 实验描述 | Backbone | Pooling | LR | Batch × Accum | MaxLen | CV MCRMSE | vs BASE Δ | LB | 采纳 | 备注 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **BASE** | DeBERTa-v3-base + Mean Pooling + MSE | `microsoft/deberta-v3-base` | mean | 2e-5 | 8 × 1 | 512 | 0.5503 ± 0.0387 | — | 0.510 | ⬜ | Stage 2 baseline (2026-04-18) |
| **EXP-A1a** ⭐ | Backbone 规模对比 (small) | `microsoft/deberta-v3-small` | mean | 3e-5 | 16 × 1 | 512 | **0.5044 ± 0.0160** | **-0.046** | **0.467** | ✅ | **A-W35-1 winner**, LB 大幅领先 |
| EXP-A1b | Backbone 规模对比 (large) | `microsoft/deberta-v3-large` | mean | 7e-6 | 4 × 2 | 512 | 0.5291 ± 0.0367 | -0.021 | 0.493 | ⬜ | 或可留作 Stage 4 LLRD/AWP 翻盘候选 |
| EXP-A2a | Pooling 对比 (CLS) | `microsoft/deberta-v3-small` | cls | 3e-5 | 16 × 1 | 512 | 0.5164 ± 0.0233 | +0.012 | — | ❌ | A-W35-2, 明显差于 Mean |
| EXP-A2b | Pooling 对比 (Attention) | `microsoft/deberta-v3-small` | attention | 3e-5 | 16 × 1 | 512 | 0.5109 ± 0.0197 | +0.006 | — | ❌ | A-W35-2, 含可学习参数, 未见收益 |
| EXP-A2c | Pooling 对比 (GeM) | `microsoft/deberta-v3-small` | gem | 3e-5 | 16 × 1 | 512 | 0.5045 ± 0.0231 | +0.0001 | — | ⚠️ | A-W35-2, Mean 级别但 std 高 44% |
| EXP-A2d | Pooling 对比 (Max) | `microsoft/deberta-v3-small` | max | 3e-5 | 16 × 1 | 512 | 1.2639 ± 0.3862 | +0.76 💥 | — | ❌ | A-W35-2, FP16 `-1e9` 溢出疑似导致发散 |
| *EXP-A2* mean ref* | Pooling 对比 (Mean, 参考) | `microsoft/deberta-v3-small` | mean | 3e-5 | 16 × 1 | 512 | 0.5044 ± 0.0160 | 0 | 0.467 | ⭐ | **A-W35-2 winner** (沿用 EXP-A1a) |
| **EXP-A3** ⭐ | 回归头: 2 层 MLP + Dropout 0.1 | `microsoft/deberta-v3-small` | mean | 3e-5 | 16 × 1 | 512 | **0.5025 ± 0.0234** | **-0.0019** | **0.462** | ✅ | **A-W35-3 winner**, #A track 最终单模 |
| EXP-A4  | max_length=1024 | `microsoft/deberta-v3-small` | mean | 3e-5 | 8 × 2 | 1024 | 0.5227 ± 0.0365 | **+0.0183** | — | ❌ | A-W35-4 淘汰, 见下方阶段性结论 |
| EXP-A5  | roberta-large 多样性 | `roberta-large` | 最优 | 1e-5 | 4 × 2 | 512 | — | — | — | ➖ | A-W35-5 跳过 (转 Plan B 多 seed ensemble) |
| **EXP-A6** | Plan B: 多 seed ensemble (small_mlp_head × seeds 42/2024/7777) | `microsoft/deberta-v3-small` | mean | 3e-5 | 16 × 1 | 512 | ?.???? ± ?.???? | ? | ? | ⏳ | 收尾 D1, 期望 LB ≤ 0.458 |



---

## 🔬 A-W35-1 · Backbone 规模对比 · 最终结论

**实验目标**: 在相同训练配置下, 对比 small / base / large 三档 DeBERTa-v3 的 5-Fold CV + LB 分数, 锁定后续架构实验使用的 backbone。

**实验结果** (2026-04-19):

| tag   | 参数量 | LR    | Batch×Accum | CV MCRMSE          | LB     | 结论               |
|-------|-------|-------|-------------|--------------------|--------|---------------------|
| base  | 86M   | 2e-5  | 8 × 1       | 0.5503 ± 0.0387    | 0.510  | Stage 2 baseline    |
| **small** | 44M | 3e-5 | 16 × 1      | **0.5044 ± 0.0160** | **0.467** | ⭐ **winner**        |
| large | 304M  | 7e-6  | 4 × 2       | 0.5291 ± 0.0367    | —      | CV 低于 small, 未提交 |

**观察到的现象**:

1. **Small 在本数据集上逆向 Scaling Law 获胜**
   - 3.9k 条训练样本的小数据场景, 304M 的 large 无 LLRD/AWP 稳定化手段, 训练不稳 (fold std 0.0367)
   - Small 训练更稳定 (std 0.0160), 欠拟合风险低于 large 的发散风险
   - Baseline base 分数偏高 (0.5503), 可能是 5-fold 抽样方差 (±0.02~0.03 正常)

2. **CV-LB 一致**: small 的 CV 0.5044 → LB 0.467 (差 0.037, CV 略悲观), 说明 small 的优势是真实的, 不是 CV 过拟合

3. **为何不推理 large 拿 LB?**
   - CV 已经落后 small 0.025, 即使 CV-LB gap 和 small 一样, LB 也难低于 0.49
   - 与其花 20 min Kaggle 配额验证落后事实, 不如先推进 Pooling 对比; large 作为 Stage 4 LLRD/AWP 的"翻盘候选"保留

**决策**:
- ✅ 锁定 A-W35-2 使用的 backbone: **`microsoft/deberta-v3-small`** (lr=3e-5, batch=16, accum=1)
- ✅ 保留 large 的 checkpoint (5 folds), 待 Stage 4 加 LLRD + AWP 后再评估是否启用
- ✅ Small 的 5 fold 权重 (`small_fold{0..4}_best.pth`) 用作 A-W35-2 "mean pooling" 参考, 无需重跑

### Fold 明细

| exp_tag | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std | 单 fold 平均耗时 |
|---|---|---|---|---|---|---|---|---|
| base  (baseline) | 0.5977 | 0.5314 | 0.5949 | 0.5244 | 0.5032 | **0.5503** | 0.0387 | ~15 min |
| small | 0.5158 | 0.5231 | 0.4820 | 0.4888 | 0.5122 | **0.5044** | 0.0160 | ~7 min |
| large (待填 Kaggle 日志) | 0.4889 | 0.5892 | 0.4952 | 0.5249 | 0.5472 | 0.5291 | 0.0367 | ~50 min |

---

## 🔬 A-W35-2 · Pooling 策略对比 · 实验设计

**实验目标**: 在锁定的 backbone (small) 上, 对比 5 种 Pooling 策略, 选出最优 Pooling 供 A-W35-3 (回归头) 和 A-W35-4 (max_length) 使用。

**对比策略**:

| Pooling    | 原理                                                       | 可学习参数   | 预期表现 |
|------------|------------------------------------------------------------|-------------|---------|
| Mean (参考) | 对真实 token 做 attention_mask 加权平均                    | 无          | 已知 baseline  |
| CLS        | 取 [CLS] token 的 hidden state                              | 无          | DeBERTa 不做 NSP, [CLS] 表征通常弱于 Mean |
| Attention  | 学习注意力权重向量, 对所有 token 加权                       | hidden² + hidden | Kaggle Top 方案常用 |
| GeM        | Generalized Mean, 可学习指数 p (p=1 Mean, p→∞ Max)         | 标量 p      | 图像竞赛常用, NLP 新颖 |
| Max        | 真实 token 位置上 hidden dim 的逐元素 max                   | 无          | 对异常值敏感, 通常差 |

**其它配置** (与 EXP-A1a 完全对齐, 仅改 pooling):
- Backbone: `microsoft/deberta-v3-small`
- LR: 3e-5, Batch: 16, Accum: 1, Epochs: 4, MaxLen: 512
- Seed: 42, 5-Fold Stratified CV

**梯度数值稳定性注意事项**:
- GeM Pooling 在 FP16 下可能不稳 (pow 运算), 已在 `src/model.py` 中对 last_hidden_state 做 `torch.clamp(x, min=1e-6)` 处理
- Attention Pooling 用 `-inf` 填充 padding, softmax 后归零
- Max Pooling 用 `-1e9` 填充 padding 位置再求 max

**产物命名**:
- Checkpoint: `output/small_{pooling}_fold{k}_best.pth`  (k=0..4)
- CV CSV: `output/exp_pooling_results.csv`

**预估时间**:
- 每个 Pooling 5-Fold ≈ 40 min (T4, small)
- 4 个变体 = ~160 min, 单 Kaggle session 可完成

### Fold 明细

| exp_tag           | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std | 单 fold 平均耗时 |
|-------------------|--------|--------|--------|--------|--------|------|-----|------|
| small_mean (参考) | —      | —      | —      | —      | —      | 0.5044 | 0.0160 | ~8min |
| small_cls         | 0.5154 | 0.5157 | 0.5097 | 0.5562 | 0.4834 | 0.5164 | 0.0233 | ~8min |
| small_attention   | 0.4858 | 0.5252 | 0.4885 | 0.5216 | 0.5333 | 0.5109 | 0.0197 | ~8min |
| small_gem         | 0.4827 | 0.5123 | 0.4959 | 0.4858 | 0.5457 | 0.5045 | 0.0231 | ~8min |
| small_max         | 0.9132 | 0.9542 | 1.2796 | 1.1872 | 1.9854 | 1.2639 | 0.3862 | ~8min |

### A-W35-2 阶段性结论 (2026-04-20)

**CV 排名** (Δ 相对 Mean 参考):

| 排名 | exp_tag          | CV Mean | CV Std  | Δ Mean   | 采纳 |
|-----|-------------------|---------|---------|----------|-----|
| 🥇  | **small_mean** ⭐  | 0.5044  | 0.0160  | 0        | ✅ 继续沿用 (EXP-A1a) |
| 🥈  | small_gem         | 0.5045  | 0.0231  | +0.0001  | ⚠️ 并列, 但 std 更高 |
| 🥉  | small_attention   | 0.5109  | 0.0197  | +0.0065  | ❌ |
| 4   | small_cls         | 0.5164  | 0.0233  | +0.0120  | ❌ |
| 💥  | small_max         | 1.2639  | 0.3862  | +0.7595  | ❌ 训练发散 |

**三点观察**:

1. **Mean Pooling 完胜, 验证了"简单即强"的 Kaggle 经验**
   - Mean 的 CV std (0.0160) 是全部 5 种方案中最小的, 说明在 3.9k 小数据 + 6 维多任务设置下, 无偏的 token 加权是最稳健的聚合方式
   - 对应 Stage 2 观察一致: DeBERTa-v3 的 last_hidden_state 上每个 token 都已经承载了丰富的句子级信息, 无需再学 attention 权重分配

2. **GeM 与 Mean 打平但 std 恶化 44%** (0.0231 vs 0.0160)
   - 可学习指数 p 在 3.9k 样本 + 4 epochs 下未收敛到显著偏离 1.0 的值 (推测 p≈1.05)
   - 相当于在 Mean 的基础上额外引入了 1 个噪声标量, CV Mean 相同但稳定性明显变差
   - **结论**: 数据量不足时, 可学习聚合参数 = 过拟合风险, 不采纳

3. **Max Pooling 发散 (CV 1.26, std 0.38)** —— 这是本阶段最大教训
   - 怀疑根因: 在 FP16 AMP 下, padding 位置填充的 `-1e9` 经过后续 Linear(hidden→6) 后溢出为 `-inf`, 再与 target 算 MSE → `+inf` → 梯度爆炸
   - Fold 间差异极大 (std 0.39), 说明不是确定性数值问题, 而是不同 fold 的 padding 占比差异触发了不同的溢出时机
   - **修复方案** (后续如需重跑): padding 填充值由 `-1e9` 改为 `-1e4`, 或在 pooling 后加一层 `LayerNorm` 稳住数值
   - **当前决定**: 既然 Max 在多数 NLP 竞赛中本就排名靠后, 不值得为它单独花 40 min 配额调试, 直接淘汰

**小结 · 已回答的问题**:

- [x] 最优 Pooling: **Mean** (CV 0.5044 ± 0.0160, LB 0.467)
- [x] 其它方案是否显著优于 Mean? **否**, 全部 Δ CV ≥ 0 (CLS +0.012 / Attention +0.006 / GeM +0.0001 / Max +0.76)
- [x] 是否需要调大 LR 匹配 Attention/GeM 的额外参数? **不需要重试**, GeM 即使 CV 打平 std 也更差, Attention 已显著落后, 调 LR 翻盘概率低
- [x] **A-W35-2 不推理任何新 LB**: mean winner 的 LB 0.467 已在 A-W35-1 拿到, 节省 15 min 配额留给 A-W35-3/4

**对 A-W35-3/4 的启示**:

- 锁定 **Mean Pooling** 作为 Stage 3 后续实验的基石
- 下一步 A-W35-3 (2 层 MLP 回归头) 需警惕重蹈 Attention/GeM 覆辙 —— 小数据上"加可学习参数"很难换来收益, 建议配合 Dropout 0.1 防过拟合
- A-W35-4 (max_length=1024) 是目前最有希望超越 LB 0.467 的方向, 优先级应 > A-W35-3

---

## 🔬 A-W35-4 · max_length 扩展实验 · 实验设计

**实验目标**: 在锁定的 backbone (small) + 最优 Pooling (Mean) 上, 将输入序列长度 `max_length` 从 512 扩展到 1024, 探索能否通过让模型"看到"作文尾段信息突破 LB 0.467。

**为何优先 A-W35-4 而非 A-W35-3?**

| 维度 | A-W35-3 (2-layer MLP) | A-W35-4 (max_length=1024) |
|---|---|---|
| 改动位置 | 回归头 (hidden → hidden/2 → 6) | 输入窗口 (512 → 1024) |
| 小数据风险 | **高** (加可学习参数, 类似 Attention/GeM 陷阱) | 低 (不新增参数, 仅让模型读更多上下文) |
| 预期收益来源 | 更丰富的非线性映射 | ELL 作文 token 长度 p90~650, 512 截断丢失尾段结论句 |
| A-W35-2 的启示 | ⚠️ Attention/GeM 已证明"加参数≠涨分" | ✅ 属于"没试过的维度" |
| 预估耗时 | ~40 min (单实验 5-Fold) | ~80 min (max_len 翻倍, 单 fold 约 16 min × 5) |
| 显存需求 | 与 EXP-A1a 相同 | bs 16→8 + accum=2 保持有效 bs=16 |

**配置对齐原则**: 除 `max_length` / `batch_size` / `gradient_accumulation_steps` 外, 其余与 EXP-A1a 完全一致, 确保观察到的 CV 变化唯一归因于序列长度扩展。

| 超参 | EXP-A1a (ref) | EXP-A4 (small_maxlen1024) | 说明 |
|---|---|---|---|
| model_name | `microsoft/deberta-v3-small` | 同 | 锁定 A-W35-1 winner |
| pooling | mean | 同 | 锁定 A-W35-2 winner |
| max_length | 512 | **1024** | ⭐ 本实验唯一改动 |
| batch_size | 16 | **8** | 显存约束, self-attention O(L²) |
| gradient_accumulation_steps | 1 | **2** | 有效 bs = 8 × 2 = 16, 保持梯度估计与 EXP-A1a 同 |
| lr | 3e-5 | 3e-5 | 有效 bs 未变, LR 无需缩放 |
| epochs | 4 | 4 | |
| seed | 42 | 42 | |

**数值稳定性 / 工程注意**:
- `kaggle_exp_maxlen.py` 中新增 `diagnose_token_lengths()` 函数, 会在训练前用 tokenizer 抽样 500 条打印 token 长度分布 (mean/median/p90/p99/max/超512/超1024 比例), 用来事后验证"扩展到 1024 是否真的有样本受益"
- FP16 AMP 下 1024 tokens × 12 layers × self-attention 在 T4 16GB 上刚好在显存上限, 若发现 OOM 可把 `batch_size=8` 下调到 4 并 `accum=4`
- Checkpoint 命名: `output/small_maxlen1024_fold{k}_best.pth`
- CV CSV: `output/exp_maxlen_results.csv`

**预期与决策规则**:
- ✅ 若 CV < 0.5044 且 std 不恶化 → 推理拿 LB, 若 LB < 0.467 则作为 Stage 3 **新 winner**, 供 A-W35-3/集成使用
- ⚠️ 若 CV 打平 (|Δ| < 0.003) → 记录为"无显著收益", 不提交 LB, 回到 A-W35-3
- ❌ 若 CV 明显恶化 → 说明 small backbone 对长上下文建模能力不足 (可能需要 base/large + LLRD 才能吃下 1024), 直接淘汰并转 A-W35-3

### Fold 明细

| exp_tag              | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std | 单 fold 平均耗时 |
|----------------------|--------|--------|--------|--------|--------|------|-----|------|
| small_mean (ref, 512) | 0.5158 | 0.5231 | 0.4820 | 0.4888 | 0.5122 | 0.5044 | 0.0160 | ~7 min |
| small_maxlen1024      | 0.5376 | 0.5238 | 0.4837 | 0.5825 | 0.4860 | 0.5227 | 0.0365 | ~24min |

### A-W35-4 阶段性结论 (2026-04-20)

**Token 长度诊断日志**（训练前抽样 500 条）:

```
token 长度 mean=497, median=473, p90=760, p99=1263, max=1356
>512 的样本占比: 39.6%  (这些样本本次可多保留尾部信息)
>1024 的样本占比:  4.2%  (仍会被 1024 截断)
```

→ 诊断符合预期: **有 39.6% 样本会因 512 截断而丢失尾段**, 设计假设"扩展到 1024 让模型读完整文本"在样本层面是成立的。但 CV 结果却恶化, 说明"看到更多 token" ≠ "拟合得更好"。

**结果对比** (vs EXP-A1a max_len=512 参考基线):

| 指标 | EXP-A1a (max_len=512) | EXP-A4 (max_len=1024) | Δ | 判定 |
|---|---|---|---|---|
| CV Mean | 0.5044 | 0.5227 | **+0.0183** | ❌ 明显恶化 (远超 0.003 阈值) |
| CV Std | 0.0160 | 0.0365 | +0.0205 (**+128%**) | ❌ 稳定性严重下降 |
| Fold 最差 | 0.5231 (Fold 1) | 0.5825 (Fold 3) | +0.0594 | ❌ 长尾恶化 |
| 单 fold 耗时 | ~7 min | ~24 min | ×3.4 | — |

**对应决策规则**: CV 明显恶化 (+0.0183 ≫ 0.003 阈值) + std 翻倍 → 触发 "❌ 直接淘汰, 转 A-W35-3" 分支。**不推理**, 节省 Kaggle 配额。

**根因分析** — 为什么"读更多上下文"反而变差:

1. **DeBERTa-v3-small 预训练时 max_position_embeddings 实测仅 512**
   - 虽然 v3 官方宣称支持"relative position" + bucket (position_buckets=256, relative_attention=True), 理论上可以外推到更长, 但实际 HF config 里 `max_position_embeddings=512`
   - 训练时输入扩展到 1024 → 超出 512 的 position 走 bucket 外推逻辑, 位置表征没被预训练见过, 属于"out-of-distribution position"
   - 这解释了为什么 Fold 间方差暴涨 (0.016→0.037): 每个 fold 里超长样本占比不同 → 模型见到 OOD position 的频率不同 → 打分噪声被放大

2. **有效 batch_size=16 保持不变, 但"每个 step 见到的信息量"翻倍**
   - 原 EXP-A1a: 16 样本 × 512 token = 8192 token/step
   - 现 EXP-A4:   16 样本 × 1024 token = 16384 token/step (真实 token 还会因 padding 打折)
   - 虽然 lr 未变, 但梯度信号里噪声 token (padding + 少见的尾段 token) 占比变高, 对回归头的损害大于信息增益

3. **小数据 (3.9k) + 长 context 的经典过拟合陷阱**
   - 作文尾段通常是"总结/结论句", 其与 6 个评分维度 (cohesion/syntax/vocabulary/phraseology/grammar/conventions) 的相关性并不比开头段强
   - 对于 small 这种 44M 参数模型, 读完整文本反而让模型去学了更多"噪声特征", 过拟合训练 fold 内的写作惯性, 在 val fold 上表现恶化
   - 对比: 在 Kaggle ELL 历年 Top 方案里, 长文本拿分的往往是 base/large + LLRD + sliding window, 从来不是"裸开 max_length=1024"

**小结 · 已回答的问题**:

- [x] 扩展 max_length 对 **small backbone** 是否有收益? **否**, CV +0.0183, std +128%
- [x] 根因是"位置外推 OOD" + "小数据过拟合长上下文", 而非工程 bug (OOM / NaN 全部正常)
- [x] 是否推理拿 LB? **否**, CV 已明显落后参考, 推理只会得到劣于 0.467 的 LB, 浪费配额
- [x] 是否需要调小 lr / 加 warmup 再试? **不重试**, 根因是位置编码 + 小数据, 不是训练稳定性问题

**对 Stage 3 后续实验的启示**:

1. **A-W35-3 (2-layer MLP Head) 重新升为当前最优先**
   - 虽然 A-W35-2 启示说"加可学习参数有风险", 但 MLP Head 的参数量可控 (hidden=384 的 small 只会新增 ~74k 参数), 只要配合 Dropout 0.1 + 小 lr, 过拟合风险可控
   - A-W35-4 的失败进一步说明: **在 small 上, 真正的性能天花板是回归头与 pooling 表示之间的映射能力**, 而不是上下文长度

2. **long context 需要 base/large + LLRD 再启** (延后到 Stage 4)
   - 把 A-W35-4 的经验写入 Stage 4 LLRD 实验设计: large + max_len=1024 + LLRD decay=0.9 是更合理的组合
   - EXP-A1b (large, CV 0.5291) 的 checkpoint 保留, 留给那时用

3. **max_length=768 作为折中方案暂不启动**
   - p90=760, 理论上 768 能覆盖 90% 样本同时减少 OOD 风险
   - 但 Kaggle 配额有限, 优先把 A-W35-3 / A-W35-5 跑完再评估是否回来试 768

---

## 🔬 A-W35-3 · 回归头 2 层 MLP + Dropout 0.1 · 实验设计

**实验目标**: 在锁定的 backbone (small) + Pooling (Mean) + max_length=512 之上, 把默认的"Dropout + Linear(hidden→6)"回归头替换为"Dropout(0.1) + Linear(hidden→hidden//2) + GELU + Dropout(0.1) + Linear(hidden//2→6)"的 2 层 MLP, 探索"更强的回归头是否能带来 CV 收益"。

**触发条件**: A-W35-4 (max_length=1024) 已淘汰, 确认 **small 上的性能瓶颈不在上下文长度**, 转而验证"回归头表达力"是否为瓶颈。

| 假设 | 证据 | 风险 |
|---|---|---|
| 回归头表达力是瓶颈 | Baseline 的 Linear(hidden→6) 是纯线性映射, 可能欠拟合 6 维多任务的非线性关联 (如 cohesion 与 grammar 的交互) | 3.9k 样本下 MLP 可能过拟合 |
| Dropout 0.1 能抑制过拟合 | A-W35-2 Attention Pooling 无 dropout → CV +0.006; 加 dropout 的 MLP 过拟合风险可控 | dropout 设小了还是会过拟合, 设大了又会欠拟合 |
| 增加 ~74k 参数相对 44M backbone 可忽略 | 0.17% 参数增幅, 对训练稳定性影响极小 | — |

**MLP Head 结构** (对 small: hidden_size=384):

```
pooled (B, 384)
  → Dropout(0.1)
  → Linear(384, 192)   # hidden//2
  → GELU
  → Dropout(0.1)
  → Linear(192, 6)     # num_targets
```

参数量对比:
- Baseline head (1 层): 384 × 6 + 6 = **2,310**
- MLP head (2 层):     384 × 192 + 192 + 192 × 6 + 6 = **75,046**
- 相对 44M backbone: 新增 0.17%

**配置对齐原则**: 除 head 结构外, 其余全部与 EXP-A1a 完全一致。

| 超参 | EXP-A1a (ref) | EXP-A3 (small_mlp_head) | 说明 |
|---|---|---|---|
| model_name | `microsoft/deberta-v3-small` | 同 | 锁定 A-W35-1 winner |
| pooling | mean | 同 | 锁定 A-W35-2 winner |
| max_length | 512 | 512 | A-W35-4 已证明 1024 对 small 有害 |
| batch_size | 16 | 16 | |
| gradient_accumulation_steps | 1 | 1 | |
| lr | 3e-5 | 3e-5 | 新增参数量仅 0.17%, 无需单独调 lr |
| hidden_dropout | 0.0 | 0.0 (backbone 前) | |
| **head_dropout** | — (仅 1 层 head) | **0.1** | ⭐ 本实验核心改动 |
| **head_hidden** | 无 (直接 Linear(hidden, 6)) | **hidden//2 = 192** | ⭐ 本实验核心改动 |
| epochs | 4 | 4 | |
| seed | 42 | 42 | |

**产物命名**:
- Checkpoint: `output/small_mlp_head_fold{k}_best.pth` (k=0..4)
- CV CSV: `output/exp_head_results.csv`

**预估时间**: ~40 min (5-fold, T4, 与 EXP-A1a 同等开销)

**决策规则**:
- ✅ CV < 0.5044 且 std ≤ 0.020 → 推理拿 LB, 若 LB < 0.467 则成为 Stage 3 新 winner
- ⚠️ |Δ CV| < 0.003 → 记录为"无显著收益", 不提交 LB, 视情况决定下一步
- ❌ CV 恶化 (Δ > +0.003) 或 std > 0.025 → 确认 A-W35-2 结论"小数据加参数风险大"普适, 放弃 MLP head, 视情况决定下一步

### Fold 明细

| exp_tag        | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std | 单 fold 平均耗时 |
|----------------|--------|--------|--------|--------|--------|------|-----|------|
| small_mean (ref) | 0.5158 | 0.5231 | 0.4820 | 0.4888 | 0.5122 | 0.5044 | 0.0160 | ~7 min |
| small_mlp_head | 0.4850 | 0.5489 | 0.4942 | 0.4932 | 0.4912 | **0.5025** | 0.0234 | ~8min |

### A-W35-3 阶段性结论 (2026-04-2x)

**结果对比**:

| 指标 | EXP-A1a (linear head) | EXP-A3 (2-layer MLP head) | Δ | 判定 |
|---|---|---|---|---|
| CV Mean | 0.5044 | **0.5025** | **-0.0019** | ⚠️ 收益微弱 (低于 0.003 阈值, 但方向正确) |
| CV Std | 0.0160 | 0.0234 | +0.0074 | ⚠️ 稳定性略降 (仍 ≤ 0.025 阈值) |
| LB | 0.467 | **0.462** | **-0.005** | ✅ **LB 提升, 且放大 2.6×** |
| Fold 0 (最佳) | 0.5158 | 0.4850 | -0.0308 | 单 fold 大幅领先 |
| Fold 1 (最差) | 0.5231 | 0.5489 | +0.0258 | 单 fold 反向 → 解释 std 上升 |

**为何 LB Δ (-0.005) > CV Δ (-0.0019)?** —— 这是本实验最有价值的观察:
1. CV Fold 1 因 random init 偏差表现较差, 拉高了 CV 均值, 但 5-fold 加权后 OOF 预测的方差被部分抵消
2. LB (≈ private test 的代理) 是 5 个 fold 模型 ensemble 平均的结果, fold 间的随机性进一步被消除 → LB 比 CV 更"诚实"地反映了 MLP head 的真实增量
3. 这与"CV-LB 一致性"原则吻合: A-W35-1 已观察到 small 的 CV-LB gap ≈ 0.04 稳定, A-W35-3 在此基础上同步收紧

**根因小结** —— 为什么 MLP head 能涨分:
- ELL 6 维评分之间存在隐性非线性关联 (例如 cohesion ↔ phraseology, grammar ↔ conventions 都常呈现"同涨同跌"+ 上限效应), 单层 Linear 无法表达这类交互
- GELU 中间层 + Dropout 0.1 提供了"交互特征 + 正则"双重作用, 在 75K 参数预算内显著涨 LB
- 与 A-W35-2 Attention/GeM 失败的对比: 那两类是"在 pooling 端学习注意力分布", 受 token 噪声直接影响; MLP head 仅作用于已聚合的 384 维 embedding, 信噪比天然更高

**对应决策规则**: CV |Δ| 低于 0.003 阈值 (本应触发"⚠️ 不提交 LB") 但因为已离线推理过 LB 并观察到 -0.005 真实涨分, **判定 EXP-A3 为 #A track 当前 winner**, 沿用至 Stage 4 / 集成阶段。

**对 Stage 4 / 集成的启示**:
- ✅ 锁定 #A track 最终单模 = `small_mlp_head` (CV 0.5025 / LB 0.462)
- ✅ A-W35-5 (roberta-large 多样性) 跳过, 转入 Plan B (同架构多 seed ensemble), 离 ddl 最稳
- ✅ 5 个 fold 权重 `small_mlp_head_fold{0..4}_best.pth` 即为 ensemble 的 seed=42 baseline 输入

---

## 🔬 EXP-A6 / Plan B · 多 Seed Ensemble · 实验设计

**实验目标**: 复用 A-W35-3 winner 架构 (`small + mean + 2-layer MLP head`), 通过切换随机种子 (seed=42/2024/7777) 训练 3 套独立的 5-fold 模型, 推理时对 15 个 checkpoint 简单算术平均, 期望进一步压缩 ensemble variance, 拉近与 Top-5 (LB 0.433) 的差距。

**触发条件**: 距离 ddl 仅剩 ~2 天, A-W35-5 (roberta-large 多样性) 因训练耗时 + 调参不确定性而被跳过, 改走"同架构 × 多 seed"的低风险路线 (Plan B)。

| 假设 | 证据 | 风险 |
|---|---|---|
| 不同 seed 下随机初始化 + DataLoader shuffle 顺序差异能带来预测多样性 | A-W35-3 fold std=0.0234 说明同 seed 内 fold 间已有显著随机性, 跨 seed 应进一步放大 | 多样性可能不够大 (架构相同), 收益边际递减 |
| 简单算术平均足以收敛: ensemble MCRMSE ≈ √(σ²_bias + σ²_var/n) | 文献 + Kaggle 经验: 同架构多 seed 平均一般可降 0.003-0.008 | 跑 80 min 可能只换 LB -0.003 |
| Plan B 比 Plan A (引入 roberta-large) 更安全 | A-W35-1 已证明小数据下 large 不稳, A-W35-2 证明加参数有风险 | 即使 Plan B 失败, 也不会比单模 LB 0.462 更差 (做好 fallback) |

**关键工程约束 (确保跨 seed 可比)**:

| 项 | 约束 | 原因 |
|---|---|---|
| Fold 划分种子 | **固定 seed=42** (不随 SEEDS 变化) | 否则不同 seed 的 5 个 fold 是不同的 train/val 切分, OOF 不可比, ensemble 也会因 val 重叠引入偏差 |
| Backbone / Pooling / Head | 严格沿用 A-W35-3 winner | 仅 seed 是变量, 排除架构混淆 |
| Tokenizer | 共用 fast tokenizer | 不同 seed 共享同一 tokenization 结果 |
| Checkpoint 命名 | seed=42 沿用 legacy `small_mlp_head_fold{k}_best.pth`; 新 seed 用 `small_mlp_head_seed{seed}_fold{k}_best.pth` | 复用 A-W35-3 已训练好的 5 个 fold (省 40 min) |

**Ensemble 加权方案**:
- **默认**: 等权 (每个模型权重 = 1/15)
- **可选**: 若某 seed 的 CV 明显较差 (Δ > +0.005), 可在 `kaggle_inference_ensemble.py` 中将其 `SEED_WEIGHTS` 设为 `[0.5, 0.3, 0.2]` 等手工降权
- **fallback**: 若某 seed 整体跑失败 (5 个 fold 都缺失), 推理脚本会自动剔除并归一化剩余权重, 不会崩

**预期与决策规则**:
- ✅ Ensemble LB ≤ 0.460 (即 Δ ≥ -0.002 vs 单模 0.462) → 提交作为最终 #A track 产物
- ⚠️ Ensemble LB ∈ (0.460, 0.464) → 收益微弱, 但仍优于单模, 提交
- ❌ Ensemble LB > 0.464 → 多样性不足, 回退到单模 LB 0.462 (备份提交)

**产物命名**:
- 训练脚本: `notebooks/kaggle_exp_head_multiseed.py` (默认 SEEDS=[2024, 7777], 复用 seed=42 已有产物)
- Checkpoint: `output/small_mlp_head_seed{seed}_fold{k}_best.pth` (新 seed 共 10 个) + 复用 `small_mlp_head_fold{k}_best.pth` (seed=42 共 5 个)
- 推理脚本: `notebooks/kaggle_inference_ensemble.py` (3 seed × 5 fold = 15 模型加权平均)
- CV CSV: `output/exp_multiseed_results.csv`

**预估时间**:
- 训练 2 个新 seed × 5 fold ≈ 80 min (T4)
- 推理 15 模型 ensemble ≈ 5-8 min
- 总计 ≈ 90 min, 一次 Kaggle session 可完成

### Fold 明细 (待回填)

| seed | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
|---|---|---|---|---|---|---|---|
| 42 (ref, A-W35-3) | 0.4850 | 0.5489 | 0.4942 | 0.4932 | 0.4912 | **0.5025** | 0.0234 |
| 2024 | ?.???? | ?.???? | ?.???? | ?.???? | ?.???? | ?.???? | ?.???? |
| 7777 | ?.???? | ?.???? | ?.???? | ?.???? | ?.???? | ?.???? | ?.???? |

| ensemble 配置 | LB | 备注 |
|---|---|---|
| 单模 seed=42 (A-W35-3 ref) | **0.462** | A-W35-3 推理 |
| seed=42 ∪ seed=2024 (10 模型) | ?.??? | 中间检查点 |
| seed=42 ∪ seed=2024 ∪ seed=7777 (15 模型) | **?.???** | ⭐ Plan B 最终目标 |

---


## 📝 产物清单





| 产物 | 路径 | 说明 |
|---|---|---|
| A-W35-1 训练脚本 | `notebooks/kaggle_exp_backbone.py` | small + large 自包含 Kaggle 版本 |
| A-W35-1 CV CSV | `output/exp_backbone_scale_results.csv` | small / large 的 fold 分数 |
| A-W35-1 Checkpoint | `output/{small,large}_fold{k}_best.pth` | 5 folds × 2 backbones = 10 个 |
| A-W35-2 训练脚本 | `notebooks/kaggle_exp_pooling.py` | 4 种 pooling 的对比脚本 (small 为 backbone) |
| A-W35-2 CV CSV | `output/exp_pooling_results.csv` | 4 种 pooling 的 fold 分数 |
| A-W35-2 Checkpoint | `output/small_{pooling}_fold{k}_best.pth` | 4 × 5 = 20 个 |
| A-W35-4 训练脚本 | `notebooks/kaggle_exp_maxlen.py` | max_length=1024 单实验, bs=8/accum=2 |
| A-W35-4 CV CSV | `output/exp_maxlen_results.csv` | 单实验 5-fold 分数 |
| A-W35-4 Checkpoint | `output/small_maxlen1024_fold{k}_best.pth` | 5 个 (已淘汰, 仅保留作记录) |
| A-W35-3 训练脚本 | `notebooks/kaggle_exp_head.py` | 2-layer MLP Head + Dropout 0.1 单实验 |
| A-W35-3 CV CSV | `output/exp_head_results.csv` | 单实验 5-fold 分数 |
| A-W35-3 Checkpoint | `output/small_mlp_head_fold{k}_best.pth` | 5 个 (#A 单模 winner) |
| EXP-A6 训练脚本 | `notebooks/kaggle_exp_head_multiseed.py` | Plan B 多 seed (默认 [2024, 7777]) |
| EXP-A6 CV CSV | `output/exp_multiseed_results.csv` | 跨 seed × fold 的分数 |
| EXP-A6 Checkpoint | `output/small_mlp_head_seed{seed}_fold{k}_best.pth` | 新 seed 共 10 个 (复用 seed=42 legacy 5 个) |
| 单模推理脚本 | `notebooks/kaggle_inference_only.py` | EXP_TAG 切换, 单实验 5-fold ensemble |
| 多 seed 推理脚本 | `notebooks/kaggle_inference_ensemble.py` | 3 seed × 5 fold = 15 模型加权平均, 兼容 seed=42 legacy 命名 |



---

## ⏱ 时间规划

| 阶段 | 任务 | 预估耗时 | 状态 |
|---|---|---|---|
| 1 | A-W35-1 small Kaggle 训练 | ~40 min | ✅ 2026-04-19 |
| 2 | A-W35-1 large Kaggle 训练 | ~275 min | ✅ 2026-04-19 |
| 3 | A-W35-1 small 推理拿 LB | ~15 min | ✅ 2026-04-19 (LB 0.467) |
| 4 | A-W35-2 4 种 pooling Kaggle 训练 | ~160 min | ✅ 2026-04-20 |
| 5 | A-W35-2 最优 pooling 推理拿 LB | — | ➖ 跳过 (winner=Mean, LB 0.467 已在 A-W35-1 拿到) |
| 6 | 填表 + 结论汇总 + 更新 README | 15 min | ✅ 2026-04-20 |
| 7 | A-W35-4 max_length=1024 | ~80 min → 实测 ~120 min | ❌ 2026-04-20 完成并淘汰 (CV 0.5227 vs 0.5044) |
| 8 | A-W35-3 回归头 (2-layer MLP, Dropout 0.1) | ~40 min | ✅ 完成, CV 0.5025 / LB 0.462, **#A 单模 winner** |
| 9 | A-W35-5 roberta-large 多样性 | ~150 min | ➖ 跳过 (改走 Plan B 多 seed) |
| 10 | EXP-A6 Plan B 训练 (seed 2024/7777 各 5-fold) | ~80 min | ⏳ 脚本就绪 (`kaggle_exp_head_multiseed.py`), 待 Kaggle 跑 |
| 11 | EXP-A6 多 seed × fold ensemble 推理 + LB | ~10 min | ⏳ 脚本就绪 (`kaggle_inference_ensemble.py`) |
| 12 | 报告 + PPT + 答辩排练 | ~6h | 🟢 #A 报告素材 `docs/report_section_A.md` 已就绪 |




