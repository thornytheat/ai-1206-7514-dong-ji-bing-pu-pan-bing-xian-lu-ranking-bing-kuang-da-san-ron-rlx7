# `ice_climb_rank` 技术契约与算法规格 (`SPEC`)

## 1. 输入数据结构与业务域契约

### 1.1 攀登者上下文 (`ClimberContext`)
- `guide_id`: 非空字符串（向导/领队编号）。
- `max_wi_grade`: 规范化等级 `WI2..WI7`（对应整数 `2..7`），兼容全角数字、大小写及 `+` 后缀归一化。
- `style_preference`: 枚举 `PURE_ICE` | `MIXED_ROCK_ICE` | `ALPINE_ANY`。
- `freezing_level_m`: 零度等温线海拔（米），合法范围 `(0.0, 8849.0]`，拒绝 `NaN`/`Inf`/非正数。
- `climb_time_utc`: ISO-8601 时间戳（支持 `Z`、`+08:00` 等偏置），统一转为 UTC `datetime`。
- `top_k`: 期望返回终排数量，`>= 1`。

### 1.2 候选冰瀑分段 (`IcePitchCandidate`)
- `pitch_id`: 唯一线路段标识。
- `crag_sector`: 所属沟谷/冰壁分区。
- `wi_grade`: `WI2..WI7`。
- `ice_style`: `PURE_ICE` | `MIXED_ROCK_ICE`。
- `slope_bucket`: `GENTLE_45_60` | `STEEP_60_75` | `VERTICAL_75_85` | `OVERHANG_MIXED_85P`。
- `ice_condition`: `SOLID_BLUE` | `BRITTLE_COLD` | `CANDLE_SHELL` | `MIXED_DRY`。
- `ice_thickness_cm`: 冰层厚度（cm）。
- `ice_surface_temp_c`: 冰面温度（°C）。
- `slope_angle_deg`: 实测坡度（度）。
- `elevation_m`: 冰壁海拔（米）。
- `candlestick_ratio`: 冰柱空心化比例 `[0.0, 1.0]`。
- `delamination_risk`: 冰岩剥离风险 `[0.0, 1.0]`。
- `ice_age_hours`: 最近一次稳定冻结距今小时数 `>= 0.0`。
- `solar_melt_windows`: 融冰危险时间窗列表 `[{"start": ISO8601, "end": ISO8601, "severity": str}]`。

## 2. 核心数学公式与数值容限

### 2.1 Welford 在线标准化 (`icethick_welford_norm`)
对每个数值特征列按序递推：
$$\mu_n = \mu_{n-1} + \frac{x_n - \mu_{n-1}}{n}, \quad M_{2,n} = M_{2,n-1} + (x_n - \mu_{n-1})(x_n - \mu_n)$$
样本方差 $\sigma^2 = \frac{M_{2,N}}{N}$（当 $N \ge 1$），标准化输出：
$$z_n = \begin{cases} 0.0, & \sigma^2 \le \epsilon_{\text{const}} \\ \frac{x_n - \mu_N}{\sqrt{\sigma^2 + \epsilon}}, & \text{otherwise} \end{cases}$$
其中 $\epsilon = 10^{-8}$。在均值偏移 $10^5$ 且微扰为 $10^{-3}$ 量级时，与 50 位 `Decimal` 计算方差相对误差 $< 10^{-8}$。

### 2.2 批不变平移 Softmax 与 LogSumExp (`pitch_safety_ranker`)
对任意单条请求的候选安全得分向量 $s \in \mathbb{R}^M$ 与布尔有效掩码 $m \in \{0, 1\}^M$：
- 掩码位 $m_i = 0$ 在归约前强制置为 $-\infty$。
- 若存在至少一个 $m_i = 1$，记 $s_{\max} = \max_{m_i=1} s_i$：
$$\text{LogSumExp}(s, m) = s_{\max} + \ln \sum_{m_i=1} \exp(s_i - s_{\max})$$
$$p_i = \begin{cases} \exp(s_i - \text{LogSumExp}(s, m)), & m_i = 1 \\ 0.0, & m_i = 0 \end{cases}$$
- 若整行全掩码（$\sum m_i = 0$），则所有 $p_i = 0.0$，返回 `ALL_MASKED_QUEUE`，不产生 `NaN`。
- `±500` 极端 Logits 下与 50 位 `Decimal` 参考实现绝对误差 `< 1e-6`；`batch=1` 与填充 `batch=8` 同下标误差 `< 1e-6`。

### 2.3 Hamilton 最大余额配额分配 (`icegrade_div_mix`)
给定有效候选总数 $N_{\text{avail}}$、目标长度 $K = \min(\text{top\_k}, N_{\text{avail}})$ 与桶权重 $w_b$：
1. 计算理论配额 $q_b = K \cdot \frac{w_b}{\sum_j w_j}$，先取下界 $a_b = \lfloor q_b \rfloor$。
2. 剩余名额 $R = K - \sum_b a_b$ 按小数余数 $q_b - a_b$ 降序（同余数按桶名字母序）逐一加 1。
3. 若桶 $b$ 实际可用候选数 $c_b < a_b$，将超额 $a_b - c_b$ 按可用余量与权重确定性回补至其他桶，确保 $\sum_b a_b = K$ 严格守恒。

### 2.4 融冰半开区间与新鲜度衰减 (`melt_age_rerank`)
- 危险窗判定：`start_utc <= climb_time_utc < end_utc`（半开区间 `[start_utc, end_utc)`）。
- 成冰新鲜度衰减系数：
$$f(\text{age}) = 2^{-\text{age\_hours} / H_{1/2}}$$
其中 $H_{1/2}$ 由策略配置 `freshness_half_life_hours` 指定（默认 `36.0` 小时）。重排得分：
$$S_{\text{final}} = w_{\text{safety}} \cdot p_{\text{safety}} + w_{\text{fresh}} \cdot f(\text{age}) - w_{\text{delam}} \cdot \text{delamination\_risk}$$

### 2.5 离线评测与退化状态码 (`ice_ndcg_eval`)
- `OK`：正常计算 `NDCG@k`、`MRR`、`Recall@k`。
- `EMPTY_RELEVANT_SET`：真实相关集合为空（`IDCG = 0`），不触发除零，单独计入 `empty_relevant_count`。
- `EMPTY_PREDICTIONS`：预测序列为空，指标记 `0.0` 并计入 `empty_predictions_count`。
- `ALL_NEGATIVE_BUCKET`：预测与相关集均非空但命中数为 `0`，计入 `all_negative_bucket_count`。

### 2.6 冰段排单分配 (`pitch_book_alloc`)

**申请单 (`BookingApplication`)**：`request_id`（幂等键）、`team_id`、`candidates`（融冰重排后合格冰段，偏好降序）、`slot_start_utc`/`slot_end_utc`（半开时段）、`depart_by_utc`（出发时限）、可选 `cohort_id` + `cohort_expected`（同批决策组与预期申请数）。

**确认号**：`confirmation_no = "ICF-" + SHA256(request_id)[:12]`，确定性派生——同一申请重试复现同一确认号，不新增确认，且可随时按 `request_id`/`order_id`/`confirmation_no` 查原单当前状态；同 `request_id` 不同载荷报 `IDEMPOTENCY_PAYLOAD_MISMATCH`。

**订单状态机**：
```
PENDING --(无冲突)--> CONFIRMED --(request_cancel)--> CANCEL_PENDING --(settle)--> CANCELLED
PENDING --(候选齐/到决策时限)--> CONFIRMED | WAITLISTED --(释放)--> CONFIRMED
PENDING / WAITLISTED --(超过 depart_by)--> EXPIRED
```
- 占用判定：状态 ∈ {`CONFIRMED`, `CANCEL_PENDING`} 且冰段相同、时段半开重叠（`start_a < end_b ∧ start_b < end_a`）。**取消未落账，原单照常占用冰段**；落账与候补提升在同一 `BEGIN IMMEDIATE` 事务内完成。
- 候补提升顺序：按 `(submitted_at, seq_no)` 先到先接；提升不换确认号。

**分配时机（何时定下分配）**：`decision_due = depart_by - decision_lead`（默认 45 分钟）。每次状态变更后在单事务内执行分配扫描：
1. `EXPIRED` 清理：超过 `depart_by` 仍未定的单。
2. 候补提升：有空闲候选冰段的候补单按 FIFO 接上（`WAITLIST_PROMOTION`）。
3. 批量决策点：到达 `decision_due` 的单（`DEADLINE_DUE`，临出发强制即定，不等候选齐）与同批申请数达到 `cohort_expected` 的组（`COHORT_COMPLETE`，候选齐统一定）。批内按 **(可行候选数, depart_by, 提交时间) 升序** 稀缺优先贪心匹配，使只剩一条合格线路的队先定；未匹配者转 `WAITLISTED`。
4. 快速通道（`FAST_PATH`）：不在未齐批次内的待定单即来即定；若其首选冰段是另一待定队的**唯一**可行候选且时段重叠，则让位到自身次优候选，无备选则保持 `PENDING` 至决策时限。

## 3. 错误码表
| 错误码 | 触发条件 | 对应模块 |
|---|---|---|
| `INVALID_WI_GRADE` | 攀登等级不在 `WI2..WI7` | `alpinist_ctx_prep` |
| `INVALID_FREEZING_ALTITUDE` | 冻结线海拔非有限数或越界 | `alpinist_ctx_prep` |
| `ZERO_VARIANCE_CONSTANT` | 特征列所有样本值相同 | `icethick_welford_norm` |
| `ALL_MASKED_QUEUE` | 批次内某行候选全部被掩码 | `pitch_safety_ranker` |
| `MELT_HAZARD_WINDOW_EXCLUDED` | 攀登时刻落入午后融冰半开窗 | `melt_age_rerank` |
| `STALE_VERSION_CONFLICT` | 发布/回滚携带过期版本号 | `crag_policy_vault` |
| `DB_PATH_UNWRITABLE` | 存储路径被普通文件阻断，切入内存降级 | `crag_wal_store` / `crag_policy_vault` |
| `JOURNAL_CHAIN_BROKEN` | 哈希链校验发现篡改或断链 | `icefall_rank_log` |
| `INVALID_BOOKING_REQUEST` | 排单申请缺字段或 `cohort_expected` 无 `cohort_id` | `pitch_book_alloc` |
| `EMPTY_CANDIDATE_LIST` | 申请未携带任何融冰重排后候选冰段 | `pitch_book_alloc` |
| `INVALID_SLOT_WINDOW` | 时段无法解析或 `slot_end <= slot_start` | `pitch_book_alloc` |
| `IDEMPOTENCY_PAYLOAD_MISMATCH` | 同 `request_id` 重试但载荷不一致 | `pitch_book_alloc` |
| `ORDER_NOT_FOUND` | 按 `order_id`/`request_id`/`confirmation_no` 查无此单 | `pitch_book_alloc` |
| `CANCEL_NOT_REQUESTED` | 未先 `request_cancel` 直接 `settle` | `pitch_book_alloc` |
