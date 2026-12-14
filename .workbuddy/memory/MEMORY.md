# StockUsaV2 — 项目长期记忆

> 精炼版长期笔记（每日流水账见 `.workbuddy/memory/YYYY-MM-DD.md`；可复用操作流程见项目级 skill `.workbuddy/skills/stockusav2-ops/`）。

## 项目定位
美股趋势信号研究 + 监控系统。工作区 `D:/Software/WorkBuddy/StockUsaV2`，远端 `rayhewei/stock-signal-workbuddy-v2`。
链路：上游价格仓库镜像 → 候选池 → 策略研究/OOS → 合格股注册表 → 每日 signal → Slack DM → dashboard。
**LLM 只做策略研究与发现，日常信号由确定性代码生成**（不由 LLM 产出）。

## 关键路径
- 注册表 `config/strategy_registry.json`：`symbols[].status = active|watch`，含 `oos`、`category`
- 设置 `config/settings.yaml`：标签 15% / 33 交易日，embargo 33，`labeling.categories` 为配置驱动；`trend_suspension` 为风险窗口配置（见下）
- **趋势暂停窗口**（2026-12-04 起）`stocklab/circuit_breaker.py` + `stocklab/suspension.py`；live / research / discovery / batch 共用同一 mask
- 候选池 `config/candidates_batch.yaml`（546 symbols，2026-12-08 清掉 6 只上游无数据的死标的）
- 数据 `StockData/daily/*.{parquet,csv}`（`date,open,high,low,close,volume,adj_close`）；信号 `StockData/signals/YYYY-MM-DD.json`；幂等标记 `signals/_runs/`
- **数据同步**（2026-12-04 起）`stocklab/external_data.py` + `cli sync-data`；checkpoint `StockData/_sync/state.json`；workflow `sync-data.yml`
- 生成 `scripts/build_dashboard.py` → `dashboard.html`、`dashboard_snapshot.json`、`dashboard_trends.js/.json`、`dashboard_site/`
- 推送 `scripts/gh_push.py`；PAT 在 `.gh_pat.tmp`（不入库）
- 时间与日历唯一来源 `stocklab/timeguard.py`（NYSE 假日算法生成）

## 环境与约定
- Python：`/c/Users/rayhe/.workbuddy/binaries/python/envs/default/Scripts/python`（含 numpy/pandas/scipy/requests/pytest）；系统 python 缺依赖
- `gh` CLI 未安装 → 查 CI 一律用 PAT + GitHub REST API
- `github.com` 与 `raw.githubusercontent.com` 走本地代理 CONNECT 502，但 `api.github.com` 通 → **推送一律用 `scripts/gh_push.py --from HEAD~1`**；读上游文件用 `api.github.com/.../contents/<path>?ref=<sha>` + `Accept: application/vnd.github.raw`
- 验证：`python -m pytest tests/ -q`（2026-12-14 基线 **168 passed**，含 19 例 `tests/test_suspension.py` + 14 例 `tests/test_volagent.py` + 14 例 `tests/test_vol_readiness.py`）、`python -m compileall -q stocklab/ scripts/`、`node --check`、无头 Chrome 在 `/c/Program Files/Google/Chrome/Application/chrome.exe`
- 用户偏好：中文输出；改完要推送到 GitHub 并如实说明验证范围

## 核心语义
- **数据源（2026-12-04 起，Ingest Agent 已退役）**：日线不再自抓。每天美股收盘 +8h（16:00 ET + 8h = 次日 00:00 ET）`sync-data` 以固定 commit SHA 镜像公开仓库 `water80email/stock-data-usa`：`snapshot/daily_prices.zip` 补本地最后一根 bar 之后的历史缺口（`adjusted_close`→`adj_close`，空值回退 `close`，**无 volume**），`data/daily/YYYY-MM-DD.csv` 按日期 upsert 增量（有 volume）。快照不覆盖已有本地 bar，保住已注册策略的历史复权口径；价格尺度已验证与本地连续。`sources.py` 只剩 signal 运行时需要的 `fetch_today_bar` / `fetch_nasdaq_quote`。财报日历刷新是 `sync-data` 里独立一步（`cli calendar`）。
- **趋势暂停窗口（2026-12-04 起，取代旧非对称 earnings blackout）**：`config/settings.yaml: trend_suspension`（`enabled` / `research_aware` / `circuit_breaker` / `earnings`）驱动 `stocklab/circuit_breaker.py` + `stocklab/suspension.py`。**窗口内停止全部趋势分析**：`signals.evaluate_entry()` 把 `sig_arr[mask]=0.0`，已有趋势在窗口前最后一根 bar 结束；窗口后第一根方向 bar 因 `prev=0` 成为 `is_new=True`、`trend_start` 重置、`trend_target_price` 重新锚定 → 是**新趋势不是续接**。窗口 = ① 财报（per symbol）前 1 交易日 + 当天 + 后 1 交易日；② 全市场熔断（所有 symbol）熔断日 + `days_after=1` 交易日。`circuit_breaker.py` 用 **SPY 日线 low / 前收** 在 `-7%/-13%/-20%`（strictest-first）保守检测（日线看不到 15:25 ET，近失如 2025-04-10 low -7.16% 也判 Level 1；误报只缩短趋势）。真实熔断在 2020-03 早于数据起点，主要防未来 bar。`info()` 熔断优先；`blackout` 字段兼容保留，新增 `suspension` 与 payload `trend_suspension` 健康块。研究层用**同一 mask**：`score_events()` 剔除窗口内 trigger，`forward_labels()/days_to_move(blocked=)` 在下一个暂停 bar 截断 forward path（窗口前触及阈值仍算 hit）；`blocked=None` 复现旧口径。fail-open：`earnings_blackout.research_aware` 为 legacy fallback。看板新增「趋势暂停窗口」卡片
- **速度类别**（配置驱动、strictest-first）：TURBO ±11% ≤5d >90%；RAPID ±15% ≤15d >90%；FAST ±15% ≤21d >80%；SLOW ±15% 22–33d >80%；其余未分类
- **趋势字段**：`trend_start` / `trend_days` / `expected_end` / `success_rate`（有类别取类别成功率，否则取 OOS precision）
- **目标价**（2026-11-23 新增）：`trend_target_price` = `trend_start_price × (1 ± 类别幅度)`（TURBO ±11%，其余 ±15%），锚定趋势起始 bar、整个趋势期间固定；与 `target_price`（从当日现价算的滚动止盈位，Slack 标 `rolling target ... (from now)`）不是同一个数；历史档案无该字段时由起始价现场推导
- **Slack DM 七要素**（硬性）：symbol、bullish/bearish、start date、expected end date、trading days、success rate、target price
- **Dashboard 趋势表**：7 列，目标价列显示固定目标 + 起始价/现价/距现价%/已达标
- **Dashboard 新趋势**：只收 `active` 股、最新信号档案里仍成立、14 自然日回看，按 `(symbol, stance, trend_start)` 去重；用 `<script>` 标签而非 fetch，保证 `file://` 也能自动刷新
- **波动 agent（2026-12-08 起，生产）**：`stocklab/volagent.py`，预测「某票 5 个交易日内动 ±15%」的**幅度**（不预测方向）。`cli vol-signal` 跑在 `sync-data.yml` 同一 job（候选池 552 只由 `sync-data` 抓取但不入库，独立 workflow 只会看到 43 只受监控股 → 静默换模型）。配置 `settings.yaml: vol_agent`。要点：① **isotonic 校准**（训练块后 35%，与拟合段隔 embargo）是概率能当门槛用的前提 —— 原始概率 p>0.5 处过信（预测 0.96/实际 0.83）；② 规则先验固定 `alert_floor=0.90`、`min_symbol_base_rate=0.20`，**不做 OOS 阈值搜索**（搜过，精度反降）；③ |ρ|≥0.9 去重（SOXL/SOXS 同一注）。**实测（生产同源上游快照 2016-12~2026-11、554 只、818k OOS 行、5 折 expanding WF）：290 次告警 / 86.2% 命中 / Wilson 下界 81.8% / 基准率 11.4%（lift 7.5×）/ 每交易日 0.19 次 → 未达 90%；门槛曲线 0.92→88.8%、0.94→89.0%（164 calls，见顶）、0.97→80%，90% 不可达，天花板 ~89%**。⚠️ 用本地 `StockData/daily`（起点 2021-01）复算会得偏高的 93.1%（折边界不同，2023-05~2026-11 五折），生产口径必须用上游快照 + `build_panel(..., frames=)` 重建；CI 实跑 85.8%（190 calls）与本地重测 86.2%（290 calls）互证。归档 `StockData/vol/<day>.json`（不放 `signals/`，否则 evolution 会误扫）
- **波动/振幅可预测性（2026-12-08，独立分析，未改生产）**：`scripts/analyze_volatility_5d.py` + `reports/volatility_5d.html`（50 只 / 5 日 ≥15% / 5 折 purged WF）。**「准确率 90%」是口径陷阱**：收盘口径「永远预测 NO」= 90.56%（基准率 9.44%）即达标；振幅口径 90% 不可达（上限 88.34%）；命中率 ≥90% 两口径都不可达（81.17% / 61.28%）。AUC 0.866 中 0.846 来自横截面「股票身份」，波动特征时序增益仅 +0.021，逐股 AUC 0.621。回答「能否达到 X% 准确率」必须先分清整体 accuracy 还是 precision，并对照基准率与「永远 NO」基线

## CI / 调度
- **2026-12-08 起只剩 1 个 workflow：`vol-move-monitor`**（收盘 +8h；同步行情 → verify → `vol-signal --guard` → 提交数据与档案）。`sync-data` / `evolve` / `signal-preclose` / `signal-postclose` / `signal-catchup` 全部删除（提交 `f55c8eb` → 远端 `108667d375`，468 行）；趋势链路不再在 GitHub 上跑，数据冻结在 2026-12-07。恢复见 skill 流程 7
- 以下调度口径是**已删除**那 5 个 workflow 的历史记录，恢复后才重新生效
- cron 避开整点：`sync-data` EDT `11 4 * * 2-6` / EST `17 5 * * 2-6` UTC（= 次日 00:11 / 00:17 ET）；preclose `7 19`/`17 20`；postclose `27 21`/`37 22`；catchup `47 23 * * 1-5`/`53 0 * * 2-6`（≈19:47 ET）
- `sync-data` guard 只有「收盘 +8h」下界、无上界，容忍 GitHub schedule 延迟；幂等靠固定 SHA + upsert + `_sync/state.json`
- signal guard 不用 ±30min 硬窗口，改为「归属交易日 + session 最早时刻下界」；`(交易日, session)` marker 给双 DST cron 去重；手动 dispatch 强制重跑（`STOCKLAB_SKIP_GUARD=1`）
- **补跑**：guard 只容忍「太晚」，job 落在下界之前会绿色空跑且整天丢信号（12-01/12-02/12-04）。`signal-catchup` 用 `last_closed_trading_day()` + marker/已提交 postclose 档案双证据，皆无才 `signals.run(day=..., catch_up=True)`；只补 postclose，默认 `--days 1`（≤4）；档案在 marker 丢只 backfill 不重发 DM。三个 signal workflow 共用 `concurrency.group: stocklab-signal`
- 旧 signal / catch-up 跑完会 CI 重建 dashboard 并一起提交；现在没有任何 CI 重建，看板只有手动 `python scripts/build_dashboard.py` 才动
- 备份：删掉的 6 个 yml 在 `%TEMP%\stockusav2_workflows_backup_20261208\`

## 线上
- 分享链接 `https://wbapp-wlfcdioaa3bmizfofusjrs.app.workbuddy.host/?sharecode=QWQ4RQKNFS`
- `dashboard_site/` 是**静态上传快照**，线上要看新数据必须重新发布（发布为应用）；数据源 >36h 页面会提示「线上可能待重新发布」

## 状态（截至 2026-12-07）
- **合格股口径**：回答「合格股数量」前先核对远端 `config/strategy_registry.json`，别用本地旧文件（本地曾长期停在 11-17 的 30 active 旧版）。11-30 周日 evolve 后远端为 **19 active / 22 watch / 2 unqualified（AMD、MSTR）/ 43 条目**；**2026-12-04 按新「趋势暂停窗口」语义全量重跑 `cli research` + `cli evolve` 后变为 10 active / 33 watch / 43 条目**（active：AAOI AXTI COHR EOSE KEEL MSTU RIOT SBET SOXL TSLL），仅 RIOT 保有 FAST 类别、OOS 81.2%→77.8%。该版本已推送并发布线上；**2026-12-07 远端周日 evolve 再审计后为 10 active / 31 watch / 2 unqualified（AMD、MSTR）/ 43 条目**，active 数不变，仅 watch/unqualified 分类变动；远端看板产物仍是 10/33，下次 CI 重建会刷新
- 测试基线 **148 passed**（新增 19 例 `tests/test_suspension.py` + 14 例 `tests/test_volagent.py`）；日线已追到 2026-12-03（换源前停在 11-17），价格尺度连续
- 看板 ① Ingest Agent 已改为 ① Data Sync；新增「趋势暂停窗口」卡片（熔断检出 2025-04-10 Level 1、研究镜像 ON）
- **线上已同步为 10-active / 趋势暂停窗口版**（2026-12-07 用户「同步 / 发布」后覆盖，`verified: true`，链接不变）：`dashboard_site/` 是静态上传快照，之后每次改产物仍需本轮明确说「同步 / 发布」才会重新覆盖；数据源 >36h 页面会提示「线上可能待重新发布」
- 本地 `StockData/_reports/batch/research/`（489 份研究报告）与 `discovery/latest_premirror_*` 未入库，CI 环境读不到 → 远端 CI 重建的看板「发现层」会显示 0 / None；本地重建版才显示 489。两者注册表口径一致，仅该统计不同

## 已发生过的事故（详见 skill references）
- 11-12～11-18 signal job 全绿空跑：整点 cron 延迟 + 硬窗口 guard 静默 return，导致 6 个交易日无信号、无 Slack DM
- 33d 标签下 episode 计数只看间隔不看方向，高波动股被误杀
- `timeguard` 两个假日边界错误（元旦逢周六、Juneteenth 起始年份）
- `gh_push.py` 删除条目崩溃（D 条目需 `sha: None`）
- 趋势暂停窗口改造（12-04）：`pd.Timestamp` 被当成 `dt.date` 导致 `fromisoformat` 崩、默认 kwarg 打破两参数 monkeypatch、`next_earnings` 只在有方向时查、mock `suspension.note` 掩盖断言、raw media 解析 `JSONDecodeError`、本地 config 漂移导致注册表倒退（详见 skill `incidents.md` 第 8 条）
- **波动 agent 降级池 + marker 日期错配（12-11 发生、12-14 修复）**：`sync-data` skipped → 干净 checkout 只剩 47 只 whitelisted frames → 拟合出没测量过的模型、发 MSTU DM、覆盖正确 12-10 档案；同时 `cmd_vol_signal` 用日历归因日 12-11 写 marker，`volagent.run()` 用数据 `as_of=12-10` 命名档案，12-12 全量池到位的 run 被 `already ran vol for trading day 2026-12-11` 挡掉，`vol/2026-12-11.json` 永久缺失。修复：`MIN_UNIVERSE=400` + `data_readiness()` 拒绝 `degraded_universe` / `stale_data` 且不产生任何副作用；`as_of` 统一档案 / marker / freshness；幂等 `archive_exists or (marker_exists and not bypassed())`。恢复被污染档案用 `7660add5b`，补跑让 CI dispatch `49279667190` 完成（`as_of=12-11 scored=546 alerts=0 tiers 187/0.861`）。详见 `incidents.md` 第 9 条
- **数据就绪契约（长期约束）**：`vol-signal` 的一切身份绑 `data_as_of`；`workflow_dispatch` 的 `STOCKLAB_SKIP_GUARD=1` 只绕 marker、绕不过已提交档案；**补历史档案绝不能用本地 `StockData/daily` 复算**（高估 315/89.84% vs 生产 187/86.1%），只能让生产 CI 用全量快照跑
