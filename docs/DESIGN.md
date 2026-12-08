# 冬季冰瀑攀冰线路精排与冰况打散及融冰时效重排系统设计

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐（精排重排与多样性-时效约束）
- 工程定位：纯 Python 3.11 标准库实现的冬季冰瀑攀冰线路候选队列精排、坡度/冰况均衡打散及午后融冰时效窗重排引擎，配合 SQLite WAL 乐观锁策略仓与 SHA-256 链式排单日志。
- 目标场景：攀冰向导在出发前依据队员 `WI2..WI7` 能力等级、纯冰/混合路线偏好及当日零度等温线海拔筛选冰瀑线路，系统先做安全精排与批不变校准，再按坡度与冰况配额滑动打散，并在出发时刻剔除午后向阳融冰危险窗后给出终排单与成冰时效排序。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `alpinist_ctx_prep` | 攀登者 WI 等级、冰况偏好与冻结海拔校验 | `AlpinistCtxPrepService.prepare_context` | `src/ice_climb_rank/alpinist_ctx_prep/service.py` `src/ice_climb_rank/alpinist_ctx_prep/contracts.py` | `tests/test_alpinist_ctx_prep.py` |
| `icethick_welford_norm` | 冰厚与冰温单趟 Welford 在线归一化 | `IceThickWelfordNormService.fit_transform` | `src/ice_climb_rank/icethick_welford_norm/service.py` `src/ice_climb_rank/icethick_welford_norm/contracts.py` | `tests/test_icethick_welford_norm.py` |
| `pitch_safety_ranker` | 批不变安全精排与平移 Softmax 校准 | `PitchSafetyRankerService.rank_batch` | `src/ice_climb_rank/pitch_safety_ranker/service.py` `src/ice_climb_rank/pitch_safety_ranker/contracts.py` | `tests/test_pitch_safety_ranker.py` |
| `icegrade_div_mix` | 坡度/冰况最大余额配额与滑动窗口打散 | `IceGradeDivMixService.diversify` | `src/ice_climb_rank/icegrade_div_mix/service.py` `src/ice_climb_rank/icegrade_div_mix/contracts.py` | `tests/test_icegrade_div_mix.py` |
| `melt_age_rerank` | 午后融冰半开窗剔除与成冰新鲜度衰减重排 | `MeltAgeRerankService.rerank` | `src/ice_climb_rank/melt_age_rerank/service.py` `src/ice_climb_rank/melt_age_rerank/contracts.py` | `tests/test_melt_age_rerank.py` |
| `crag_policy_vault` | SQLite WAL 策略发布/回滚与下游缓存失效 | `POST /api/v1/crag/policy/publish` / `CLI policy` | `src/ice_climb_rank/crag_policy_vault/service.py` `src/ice_climb_rank/crag_policy_vault/contracts.py` | `tests/test_crag_policy_vault.py` |
| `icefall_rank_log` | SHA-256 链式排单台账与原子快照导出 | `GET /api/v1/journal/verify` | `src/ice_climb_rank/icefall_rank_log/service.py` `src/ice_climb_rank/icefall_rank_log/contracts.py` | `tests/test_icefall_rank_log.py` |
| `pitch_book_alloc` | 带确认号的冰段排单：幂等申请、互斥确认、两阶段取消、候补提升与分配时机决策 | `POST /api/v1/booking/apply` 等 / `CLI booking` | `src/ice_climb_rank/pitch_book_alloc/service.py` `src/ice_climb_rank/pitch_book_alloc/contracts.py` | `tests/test_pitch_book_alloc.py` |
| `ice_ndcg_eval` | 空集安全离线 NDCG@k / MRR / Recall@k 评测 | `POST /api/v1/eval/ndcg` / `CLI eval` | `src/ice_climb_rank/ice_ndcg_eval/service.py` `src/ice_climb_rank/ice_ndcg_eval/contracts.py` | `tests/test_ice_ndcg_eval.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 高海拔传感器基准偏移（`1e5`）与常数冰温序列 | 朴素二阶矩方差出现负值 `NaN` 或零方差除零崩溃 | Welford 单趟中心化递推，`eps` 置于开方内并标记零方差常数特征 | `src/ice_climb_rank/icethick_welford_norm/service.py` | `tests/test_icethick_welford_norm.py` |
| 极端安全分值（`±500`）与不等长队列动态填充 | 直接指数计算溢出，或填充位拉偏批内归一化与概率 | 最大值平移 LogSumExp/Softmax 对照 50 位 `Decimal`；冻结统计量并按有效掩码逐样本独立打分 | `src/ice_climb_rank/pitch_safety_ranker/service.py` | `tests/test_pitch_safety_ranker.py` |
| 多坡度桶按比例截断取整 | 各自四舍五入造成推荐总数多于或少于目标 `top_k` | Hamilton 最大余额法分配整数配额，缺额时按可供给桶回补，保证严格守恒 | `src/ice_climb_rank/icegrade_div_mix/service.py` | `tests/test_icegrade_div_mix.py` |
| 午后融冰窗口时区混用与端点边界 | 闭区间双计端点或本地时区与 UTC 偏差导致危险时段漏剔 | 全部窗口归一化 UTC 并严格使用半开区间 `[start_utc, end_utc)` 判定 | `src/ice_climb_rank/melt_age_rerank/service.py` | `tests/test_melt_age_rerank.py` |
| 策略并发发布与配置变更后陈旧缓存复用 | 旧版本覆盖新策略，或下游精排/重排/日志仍命中过期配置 | SQLite WAL `BEGIN IMMEDIATE` 校验 `expected_version`，变更后更新 `config_hash` 并广播失效下游缓存 | `src/ice_climb_rank/crag_policy_vault/service.py` | `tests/test_crag_policy_vault.py` |
| 离线评测全负分桶、无相关线或空预测输出 | 计算 `NDCG@k` 或 `MRR` 除零报错或虚高平均分 | 显式分离 `EMPTY_RELEVANT_SET`、`EMPTY_PREDICTIONS`、`ALL_NEGATIVE_BUCKET` 计数 | `src/ice_climb_rank/ice_ndcg_eval/service.py` | `tests/test_ice_ndcg_eval.py` |
| 不可写数据库路径或阻塞文件占坑 | 启动或落盘直接抛出 `OperationalError` 中断服务 | 捕获路径阻塞并自动切换内存降级模式，返回 `degraded=True` 与诊断原因码 | `src/ice_climb_rank/crag_wal_store.py` | `tests/test_crag_policy_vault.py` |
| 两队同时提交、重叠时段争同一冰段 | 并发下重复确认同一冰段 | 全部写路径收进 SQLite WAL `BEGIN IMMEDIATE` 单事务，占用判定（`CONFIRMED`/`CANCEL_PENDING` + 半开时段重叠）与确认同事务提交 | `src/ice_climb_rank/pitch_book_alloc/service.py` | `tests/test_pitch_book_alloc.py` |
| 同一申请网络重试 | 重复出单、确认号漂移 | `request_id` 唯一约束 + 请求体哈希比对；确认号由 `request_id` 确定性派生，重试返回原单当前状态，不同载荷报 `IDEMPOTENCY_PAYLOAD_MISMATCH` | `src/ice_climb_rank/pitch_book_alloc/service.py` | `tests/test_pitch_book_alloc.py` |
| 取消与落账不同步 | 取消途中冰段被重复出售 | 两阶段取消：`CANCEL_PENDING` 仍计入占用，`settle` 落账同事务释放并提升候补 | `src/ice_climb_rank/pitch_book_alloc/service.py` | `tests/test_pitch_book_alloc.py` |
| 唯一合格线路队被先来多候选队挤占；等候选齐又耽误临出发队 | 出单时机一刀切 | 三触发决策：无冲突即定（fast-path 向待定唯一线路队让位）、同批候选齐做稀缺优先匹配、`decision_due = depart_by - lead` 强制即定 | `src/ice_climb_rank/pitch_book_alloc/service.py` | `tests/test_pitch_book_alloc.py` |

## 4. 核心一致性与工程不变式
- **批不变性与数值精度**：同一候选冰段在 `batch=1` 与填充至 `batch=8` 时，安全分数与校准概率偏差 `< 1e-6`；`±500` Logits 下对数配分函数与 50 位 `Decimal` 参考误差 `< 1e-6`。
- **配额守恒与哈希链完整性**：打散阶段输出配额总和恒等于 `min(top_k, eligible_count)`；排单日志满足 `prev_hash[i] == entry_hash[i-1]`；策略版本号 `version` 严格单调递增。
- **排单占用互斥**：任意时刻同一冰段在半开时段 `[start, end)` 重叠方向上，状态为 `CONFIRMED`/`CANCEL_PENDING` 的订单至多一单；`request_id` 与 `confirmation_no` 全局唯一且重试稳定。
- **有向无环依赖**：9 个子包仅通过 `contracts.py` 与 `service.py` 衔接，无反向或环形依赖。

## 5. 当前范围与运行边界
- 本项目仅使用 Python 3.11 标准库运行，不依赖第三方科学计算包或外部网络接口。
- 单机 SQLite WAL 模式服务单节点进程，不包含跨机房分布式共识协调。
