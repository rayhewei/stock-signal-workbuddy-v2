---
name: stockusav2-ops
description: 运维、排查、修改与发布 StockUsaV2 美股信号系统（工作区 D:/Software/WorkBuddy/StockUsaV2，GitHub 仓库 rayhewei/stock-signal-workbuddy-v2）时使用。涵盖 GitHub Actions signal job 空跑诊断、guard 与幂等标记、上游价格仓库镜像（sync-data）、趋势暂停窗口（财报 + 熔断，强制终止/重启）、git 传输层被代理阻断时经 REST API 推送提交、重建并发布 dashboard、测试与端到端验证、Slack DM 七要素、合格股与每日新趋势口径。当用户询问该项目的 CI 状态、信号没发到 Slack、dashboard 更新或发布、数据源与每日更新、类别与成功率定义、熔断/财报窗口为何没有趋势，或要求把工作沉淀为长期记忆时使用。关键词：StockUsaV2、stocklab、signal job、guard、sync-data、stock-data-usa、dashboard、Slack DM、gh_push、每日新趋势、合格股、趋势暂停窗口、trend_suspension、circuit breaker、熔断、SPY、earnings。
agent_created: true
---

# StockUsaV2 运维手册

对 `D:/Software/WorkBuddy/StockUsaV2` 做运维、排查、改动与发布前，先按本手册确认环境与固定路径。产品语义、历史事故、API 配方分别放在 `references/`，避免每次重新推导。

## 固定环境

| 项 | 值 |
| --- | --- |
| Python（含 numpy / pandas / scipy / requests / pytest） | `/c/Users/rayhe/.workbuddy/binaries/python/envs/default/Scripts/python` |
| GitHub PAT | 项目根 `.gh_pat.tmp`（不入库，绝不写死到文件） |
| 上游价格仓库 | `water80email/stock-data-usa`（公开，无需 secret；读 `api.github.com` + `Accept: application/vnd.github.raw`） |
| `gh` CLI | 未安装；查 CI 一律用 GitHub REST API |
| git 传输层 | `github.com` 与 `raw.githubusercontent.com` 走本地代理会 CONNECT 502；`api.github.com` 正常 |
| 推送方式 | `scripts/gh_push.py --from HEAD~1`（叠加到远端当前 HEAD、tree 校验不丢文件） |
| 无头 Chrome | `/c/Program Files/Google/Chrome/Application/chrome.exe` |
| 时间 / 日历 | `stocklab/timeguard.py` 是唯一来源；勿另写 NYSE 假日表 |

始终用绝对路径调用上面那个 Python；系统 `python` 缺科学计算依赖，`pytest` 会直接失败。

## 流程 1 — 诊断「signal job 停了 / Slack 没发」

1. 运行 `<SKILL_DIR>/scripts/ci_status.py`，读 workflows 启用状态、最近 signal runs 以及 "Generate and send" 步骤耗时。**CI 全绿 ≠ 在干活**：该步骤耗时 0–2 秒即为空跑嫌疑。
2. 空跑时追加 `--logs <RUN_ID>` 看 guard 输出，并对照 `references/incidents.md` 第 1 条（整点 cron + 硬窗口，**太晚**）与第 7 条（job 落在下界之前，**太早**）事故——两者症状相同（绿色空跑），方向相反。
3. 核对 `StockData/signals/` 最新档案日期与 `signals/_runs/` 的 `(交易日, session)` 标记。价格数据由 `sync-data` 在收盘 +8h 镜像上游仓库后提交（旧 `daily-ingest` 已于 2026-12-04 退役），所以「数据在涨、信号没有」是典型症状。远端 `_runs/` 可能比本地多（bot 提交），查标记一律以 REST `/contents/StockData/signals/_runs?ref=main` 为准。
4. 检查 secrets `SLACK_BOT_TOKEN` / `SLACK_DM_USER_ID` 是否存在；`SLACK_CHANNEL_ID` 未配置属正常（代码默认走 DM）。
5. 需要端到端确认时，用 REST API 对 workflow id 发 `dispatches`（inputs 值一律传字符串，见 `api-recipes.md` 坑 5；手动触发带 `STOCKLAB_SKIP_GUARD=1`，只验证投递链路，**不检验 guard 逻辑**），再读 job 日志里的 `session=... tracked=... new=... slack=...`。`signal-catchup` 不读 `STOCKLAB_SKIP_GUARD`，其 dispatch 只验证命令与幂等分支。
6. 若 guard 日志是 `too early for postclose: before 16:30 ET`，属于「**太早**空跑」（12-01/12-02/12-04 真实发生过），与第 2 步的「太晚」相反：`job` 绿色但整天无档案。查 `signal-catchup` 是否在 ~19:47 ET 补齐；其判定用「最近**已收盘**交易日」+ marker/档案双证据，本地可用 `python -m stocklab.cli catch-up --dry-run` 看补跑计划（不写文件、不发 Slack）。

## 流程 2 — 修改后推送到 GitHub

1. `git add` 明确列出改动文件，commit 信息写清「为什么」而非只写「改了什么」。
2. 先 `git fetch origin main` 试一次；失败不要重试各种 SSL/HTTP 参数浪费时间，直接走下一步。
3. 用 PAT + REST API 读远端 main 的 sha 和最新 commit message，确认远端 bot 提交（`data: sync upstream ...` 或 `data: daily ingest ...` 历史提交）没碰本次改动的文件。
4. 执行 `scripts/gh_push.py --from HEAD~1`，确认输出里 tree 文件数校验通过。
5. 回读远端 `contents/<file>?ref=main` 验证关键改动（cron、代码标记）确实生效。

## 流程 3 — 重建并发布 dashboard

1. 若远端有本地缺失的信号档案，先从 `/contents/StockData/signals/YYYY-MM-DD.json?ref=main` 拉回本地，否则趋势源不完整。
2. `python scripts/build_dashboard.py` → 产出 `dashboard.html`、`dashboard_snapshot.json`、`dashboard_trends.js/.json` 及 `dashboard_site/` 镜像。
3. 提交上述全部产物；CI 里 `signal-preclose` / `signal-postclose` 已在 signal 步骤后自动重建并提交，日常无需手动。
4. **线上是静态上传快照**：用户说「发布 / 同步 / 上线」时，用「发布为应用」能力上传 `dashboard_site/` 并复用原 `applicationId`；不重新发布，线上永远读构建时的同源数据文件。页面在数据源超过 36 小时会自行提示「线上可能待重新发布」。

## 流程 4 — 每次改动的验证清单

- `python -m pytest tests/ -q`（当前基线 168 passed，含 14 例 `tests/test_vol_readiness.py`）
- `python -m compileall -q stocklab/ scripts/`
- 若改了生成出的 JS：抽出 `<script>` 内容存临时文件后 `node --check`
- 若改了页面：无头 Chrome `--headless=new --dump-dom "file:///D:/Software/WorkBuddy/StockUsaV2/dashboard_site/dashboard.html"`，grep `refresh-status` 与表格行确认 JS 真的重绘；必要时 `--screenshot` 看布局
- 如实区分「手动 dispatch 验证了什么」与「哪些只由单测覆盖」，不要把 CI 全绿说成端到端通过

## 流程 5 — 改了标签 / 风险窗口后做全量重跑

研究层口径变更（标签 horizon、暂停窗口、gating）会改动 OOS 数值与合格率，必须重跑并重建注册表，否则看板与 Slack 仍报旧成功率：

1. 重跑前先用 REST 拉回远端 `config/universe_auto.yaml`、`config/discovery_shadow.yaml`、`config/candidates_batch.yaml`、`config/settings.yaml` —— 本地这几个文件容易过期，用旧 universe 重跑会让注册表从 43 条目倒退。核对 `active_symbols` 与 registry keys 一致，并把 `config/strategy_registry.json` 备份到 `/tmp/`。
2. `python -m stocklab.cli research` 全量重跑 → 再 `python -m stocklab.cli evolve` 刷新审计 / Scout 报告（2026-12-04 结果：`resolved=0, strategies=0, changes=[]`，`scout examined=9, promoted=[]`）。
3. `python scripts/build_dashboard.py` 重建全部产物；核对 `dashboard_snapshot.json` 的 active/watch/buckets 与注册表一致。
4. 按流程 4 验证，再按流程 2 推送。**线上是静态快照**，要覆盖分享链接仍需用户本轮明确说「同步 / 发布」。

## 流程 6 — 改波动 agent（volagent）后怎么验

`stocklab/volagent.py` 是**方向无关**的大幅波动 agent，`cli vol-signal`（每日随 `vol-move-monitor` 跑）与 `cli vol-backtest`（只重测、不发 DM）。

1. 改了特征/标签/校准 → `python -m stocklab.cli vol-backtest`，看 `StockData/_reports/vol_agent_backtest.json` 的 `tiers.precision` / `wilson_lb` / `per_fold`。**任何一次改动都要重报数字**，不要把旧 93% 套到新口径上。
2. 只看「发出告警的命中率」，不要用整体 accuracy —— 基准率 11% 时「永远说不」就有 89%，那是零信息量。
3. 本地看输出用 `vol-signal --no-send`（写产物不发 DM），再 `python scripts/build_dashboard.py` 刷新看板卡片。
4. 门槛 `alert_floor` / `min_symbol_base_rate` 是**先验固定**的，不要在 OOS 上网格搜索——试过一次，按折搜出来的阈值把精度从 93% 拉到 88%。
5. 改 `vol_agent.focus`（告警白名单）后，先确认两件事：`tiers`（全池、规则本身的精度）**不该变**，`focus_tiers`（白名单内实际收到的告警）会变，且 `n_called < 40` 时 DM 会自动改口成 "unmeasured"——如果改完 `focus_tiers.reliable` 翻成 true，说明样本刚过线，下界一定要一起念。

## 流程 7 — 恢复 / 调整监控（2026-12-08 之后）

**当前只有一个 workflow：`vol-move-monitor`**（`.github/workflows/vol-move-monitor.yml`），每日收盘 +8h 同步行情 → verify → `vol-signal --guard` → 提交数据与档案。原来的 `sync-data` / `signal-preclose` / `signal-postclose` / `signal-catchup` / `evolve` 已在 2026-12-08 全部删除（提交 `f55c8eb`，远端 `108667d375`），趋势链路现在**完全不在 GitHub 上跑**。

- 恢复旧的定时监控：`git revert f55c8eb` 后推送；或把 `%TEMP%\stockusav2_workflows_backup_20261208\*.yml` 拷回 `.github/workflows/`（本机留了副本）。
- 改告警名单：编辑 `config/settings.yaml` → `vol_agent.focus`（大小写不敏感，`policy_of` 会归一），不要动 `universe`（那是**训练集**，改成 11 只会把模型毁掉）。
- 名单怎么来的：远端 `config/strategy_registry.json` 里 `status ∈ {active, watch}` 且 `oos.precision ≥ 0.70`，2026-12-08 为 11 只（AAOI AXTI COHR EOSE KEEL MSTU RIOT SBET SOXL U VFC）。改阈值必须重新核对远端注册表，别用本地旧文件。
- 手动跑一次：`POST /actions/workflows/vol-move-monitor.yml/dispatches`（`inputs` 值传字符串，`STOCKLAB_SKIP_GUARD=1` 会绕过时钟 guard），或本地 `python -m stocklab.cli vol-signal --no-send`。
- ⚠️ **这套系统的失败是安静的**：数据不动就不发 DM，所以「没消息」既可能是没机会，也可能是流水线死了。停监控期间不要用「今天没收到 DM」当活着的证据。
- **数据就绪契约（2026-12-14 事故后）**：`volagent.run()` 的一切身份都来自面板的 `data_as_of = panel["date"].max()` —— `payload["as_of"]`、`StockData/vol/<as_of>.json`、`_runs/<as_of>_vol.json`、freshness 全绑它，`attributed_day` 只是审计字段。`cmd_vol_signal --guard` 把 `last_closed_trading_day()` 当 `expect_day` 传进去：`data_readiness()` 在 `universe_size < min_universe`（默认 400）或 `as_of < expect_day` 时拒绝，且拒绝**不占幂等槽**。幂等是 `archive_exists or (marker_exists and not timeguard.bypassed())`，key 为 `as_of`；`STOCKLAB_SKIP_GUARD=1` 的手动 dispatch 绕得过 marker、绕不过已提交档案。详见 `references/incidents.md` 第 9 条。
- **补历史 archives 只能让生产 CI 跑**：本地 `StockData/daily` 起点 2021-01，本地 `vol-signal` 会给偏高的 `tiers 315 / 0.8984`；生产全量快照口径是 `187 / 0.861`。发现 `vol/` 缺某天档案时，顺序是「推代码 → 恢复被污染的档案 → 删脏 marker → dispatch `vol-move-monitor.yml`」，不要用本地错误口径档案填空。
- **停机状态（2026-12-31 用户要求）**：`PUT /actions/workflows/445380896/disable` 把 workflow 置为 `disabled_manually`（cron 与 `workflow_dispatch` 都不再触发，文件保留以便一键恢复），同时 13:45 CST 兜底 automation `edfa8086-cec8-4900-8e00-f0e48cbeb01e` 保持 PAUSED，避免它把停掉的 workflow 重新 dispatch。同期 `slack.enabled` 改回 `true`，让停机只有一个控制点。**恢复顺序**：先确认 `slack.enabled` 是否要重新关掉 → `PUT /actions/workflows/445380896/enable` → 需要兜底再把 automation 置 ACTIVE。恢复后第一次 run 会按收盘 +8h 契约补当日档案，可能出现告警并走 Slack 投递链路。

## 语义速查（用户反复追问的口径）

- **数据源（2026-12-04 起）**：日线不再自抓。`sync-data` 在**收盘 +8h**（16:00 ET + 8h = 次日 00:00 ET；EDT `11 4` / EST `17 5` UTC，`* * 2-6`）以**固定 commit SHA** 镜像 `water80email/stock-data-usa`：`snapshot/daily_prices.zip` 只补本地最后一根 bar 之后的历史缺口（`adjusted_close`→`adj_close`，空值回退 `close`，无 volume），`data/daily/YYYY-MM-DD.csv` 按日期 upsert 增量。快照**不覆盖**已有本地 bar（保住已注册策略的历史复权口径）。`StockData/_sync/state.json` 记录快照 blob SHA 与已读 session，重复跑是 no-op。`sources.py` 只剩 signal 运行时需要的 `fetch_today_bar` / `fetch_nasdaq_quote`。
- **趋势暂停窗口（2026-12-04 起，取代旧 earnings blackout）**：配置 `config/settings.yaml` → `trend_suspension`（`enabled` / `research_aware` / `circuit_breaker` / `earnings`）。窗口内**停止全部趋势分析**：`signals.evaluate_entry()` 把 `sig_arr[mask]=0.0`，已有趋势在窗口前最后一根 bar 结束；窗口后第一根方向 bar 因 `prev=0` 成为 `is_new=True`、`trend_start` 重置到该 bar、`trend_target_price` 重新锚定 → 是**新趋势不是续接**。两类窗口合并：① 财报（per symbol）前 1 交易日 + 当天 + 后 1 交易日；② 全市场熔断（所有 symbol）熔断日 + `days_after=1` 交易日，由 `circuit_breaker.py` 用 **SPY 日线 low / 前收** 在 `-7% / -13% / -20%` 三级阈值（strictest-first）保守检测（日线看不到 15:25 ET 截止，近失如 2025-04-10 low -7.16% 也判 Level 1；误报只会**缩短**趋势不会凭空造一个）。真实熔断在 2020-03，早于数据集起点 2021-01-04 → 主要防未来 bar，`sync-data` 追加 SPY 后自动生效。`info()` 熔断优先于财报；`blackout` 字段保留兼容，新增 `suspension` 字段与 payload `trend_suspension` 健康块。研究层用**同一个 mask**：`score_events()` 剔除窗口内 trigger，`labeling.forward_labels()/days_to_move(blocked=)` 在下一个暂停 bar 截断 forward path（窗口前触及阈值仍算 hit，窗口后才触及不算）；`blocked=None` 完全复现旧口径（A/B 用）。日历/SPY 缺失 → 该来源窗口为空、`mask()` 返回 None，fail-open 不阻断流水线；`earnings_blackout.research_aware` 是 legacy fallback。全量重跑后注册表 19 active → **10 active / 33 watch**（RIOT OOS 81.2%→77.8%），看板新增「趋势暂停窗口」卡片。财报日历刷新是 `sync-data` 里独立一步（`cli calendar`），不是行情抓取。
- **波动 agent（2026-12-08 起）**：`stocklab/volagent.py`，预测「某票 5 个交易日内动 ±15%」的**幅度**（方向不预测）。配置 `settings.yaml: vol_agent`。关键点：① 校准（isotonic，训练块后 35%，与拟合段隔一个 embargo）是概率能当门槛用的前提，原始概率在 p>0.5 处过信（预测 0.96 实际 0.83）；② 规则固定 `alert_floor=0.90`，不做 OOS 阈值搜索（搜过，精度反降）；③ `min_symbol_base_rate=0.20` 拒绝几乎不动的票；④ 相关性去重（|ρ|≥0.9 视为同一注，SOXL/SOXS）；⑤ 候选池（546 只，2026-12-08 清掉 6 只死标的后）由 `sync-data.target_symbols()` 抓取但**不入库**（46MB），所以 agent 必须跟 `sync-data` 跑在同一个 job 里（现为 `vol-move-monitor.yml`）—— 独立 job 从干净 checkout 起步只有 43 只受监控股，会静默换模型。⑥ **`focus` 白名单只限制「谁可以被告警」，不限制训练集**：11 只票只有几百行，喂不出模型。产出的 `tiers` 描述规则本身（全池），`focus_tiers` 描述白名单内的实际投递，`n_called<40` 时 DM 明确写 `unmeasured`，不编数字。**实测（生产同源快照 2016-12~2026-11、554 只、5 折）：290 次告警 / 86.2% 命中 / Wilson 下界 81.8% / 基准率 11.4%（lift 7.5×）/ 每交易日 0.19 次 —— 未达 90%；门槛曲线 0.94 见顶 89.0%，90% 不可达**。⚠️ 别用本地 `StockData/daily`（起点 2021-01）复算，折边界不同会得到偏高的 93.1%，必须用上游快照重建面板（`build_panel(..., frames=)`）。归档 `StockData/vol/<day>.json`（不放 `signals/`，否则 evolution 会当 stance 档案扫）。
- **速度类别**（配置驱动、strictest-first）：TURBO ±11% ≤5d >90%；RAPID ±15% ≤15d >90%；FAST ±15% ≤21d >80%；SLOW ±15% 22–33d >80%；其余未分类。
- **Slack 投递总开关（2026-12-30 加入，12-31 恢复为 true）**：`config/settings.yaml: slack.enabled` → `slack.enabled(settings)`；为 False 时 `volagent.run` 与 `signals.run` 都不调 `ensure_dm/post_message`，档案仍写 `slack.skipped = disabled_in_settings`（告警照常归档）。**2026-12-31 用户要求「改回后把 workflow 和监控也一起停掉」**：配置已改回 `true`，停机改为在调度层单点控制 —— 见流程 7 的「停机状态」。判断「为什么没收到 Slack」时先看 workflow 是否 disabled，再看这个开关。
- **Slack DM 七要素**（硬性）：symbol、bullish/bearish、start date、expected end date、trading days、success rate、target price。
- **目标价（两种，勿混淆）**：`trend_target_price` = `trend_start_price × (1 ± 类别幅度)`（TURBO ±11%，其余 ±15%），锚定起始 bar、趋势期间固定，是 Slack 核心行 `target ... (from start)` 与看板「目标价」列用的那个；`target_price` = 当日现价 ×(1 ± 15%)，是滚动止盈位，Slack 标 `rolling target ... (from now)`。旧信号档案没有 `trend_target_price`，由起始价现场推导。
- **成功率口径**：有速度类别取类别成功率，否则取 OOS precision；展示时注明来源。
- **Dashboard 新趋势**：只收 `active` 股、最新信号档案里仍成立、14 自然日回看，按 `(symbol, stance, trend_start)` 去重；用 `<script>` 标签而非 `fetch`，保证 `file://` 也能自动刷新。
- **guard**：不用 ±30min 硬窗口，判定「归属交易日 + session 最早时刻下界」；`(交易日, session)` marker 给双 DST cron 去重；cron 必须避开整点。`sync-data` 的 guard 只有下界（无上界），容忍 GitHub schedule 延迟。
- **补跑（2026-12-04 起）**：guard 只能容忍「**太晚**」；job 落在下界**之前**会绿色跳过且整天无信号（12-01/12-02/12-04 发生过）。`signal-catchup.yml` 在 ~19:47 ET（EDT `47 23 * * 1-5` / EST `53 0 * * 2-6` UTC）跑 `cli catch-up`：对 `last_closed_trading_day()`（凌晨归属前一交易日）检查 postclose 的 **marker 或已提交 postclose 档案**双证据，两者皆无才用 `signals.run(day=..., catch_up=True)` 补跑并写 marker；档案在、marker 丢 → 只 backfill marker 不重发 DM；marker 在、档案丢 → no-op。只补 postclose（preclose 是时效性提醒且 postclose 会独立重算 stance）。默认 `--days 1`，`--days N≤4` 仅手动补历史（会重发旧 DM）。三个 signal workflow 共用 `concurrency.group: stocklab-signal`，避免补跑与迟到正常 job 抢档案 / git push / Slack。

## 附带资源

- `references/incidents.md` — 八条事故复盘与关键坑（含 2026-12-04 趋势暂停窗口改造的兼容性坑）
- `references/api-recipes.md` — GitHub REST API 配方（ workflow / runs / jobs / logs / dispatch / contents / secrets），含日志下载的鉴权坑
- `scripts/ci_status.py` — 一键 CI 概览与日志过滤
- 项目长期记忆：`.workbuddy/memory/MEMORY.md`；每日流水账：`.workbuddy/memory/YYYY-MM-DD.md`
