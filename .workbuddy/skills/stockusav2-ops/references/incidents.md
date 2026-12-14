# 事故复盘与关键决策

从 `.workbuddy/memory/2026-11-10.md` ~ `2026-11-19.md` 提炼。排查同类问题前先读这里，避免重复推导。

> 注：文中出现的 `daily-ingest` 是当时的 workflow 名，2026-12-04 起已被 `sync-data`（收盘 +8h 镜像上游仓库 `water80email/stock-data-usa`）取代；事故根因与修复决策对现有调度依然适用。

## 1. signal job「全绿空跑」导致 6 个交易日无信号、无 Slack DM（11-12 ~ 11-18）

**症状**：用户发现 `StockData/signals/*.json` 只到 11-11，但 `daily-ingest` 每天照常提交数据；怀疑 signal workflow 停了。

**实测**：4 个 workflow 全是 `active`；11-12 起 21 次 schedule run **全部 success**；但 "Generate and send ..." 步骤耗时只有 0–2 秒。日志：

```
guard[preclose]: outside window 15:00 ET (now 19:49)
guard[postclose]: outside window 17:00 ET (now 22:31)
```

**根因链**：4 个 cron 都写在整点（`0 19/20/21/22 * * 1-5`）。GitHub 官方说明整点是高负载期，schedule 会延迟；实测晚 3–6 小时，有的跨过 UTC 日界（所以周六也出现 run）。执行时 ET 已是 19:49–23:24，而 `timeguard.guard()` 用 `in_window(target, tolerance_min=30)` 硬窗口；`cmd_signal` 在 guard 失败时 `return {"skipped": True}`，**退出码 0** → step / Commit / job 全绿，既不写信号文件也不调 Slack。Slack 链路本身是好的（11-11 手动跑 `slack=True` 成功，两个 secret 都在）。

**修复（方案 1，commit `a2396574`）**：
- cron 挪离整点：`7 19` / `17 20`（preclose）、`27 21` / `37 22`（postclose）
- guard 改为「交易归属日 + session 最早时刻下界」（preclose 14:30 / postclose 16:30 ET），去掉上界；新增 `trading_day_for_run()` 把延迟到周末/跨午夜的运行归属最近交易日，`_MAX_CATCHUP_DAYS=4` 防陈旧价格
- `signals/_runs/` 增加 `(交易日, session)` 幂等标记，给双 DST cron 去重；放子目录是为了不被 `evolution` 的信号日志扫描误读
- `signals.run(day=...)` 接受归属交易日；payload 增 `clock_et` / `schedule_lag_days` 供审计；顺手把原先固定 UTC-5 的日历统一到 `timeguard`（修掉夏季 1 小时漂移）
- 手动 dispatch 设 `STOCKLAB_SKIP_GUARD=1` 强制重跑并重写标记

**教训**：不要用「精确时钟窗口」去兜「不可靠的调度器」；用幂等标记决定「是否跑过」，用日历决定「算哪一天」。CI 的 `success` 不代表业务动作发生。

## 2. 33 交易日标签下 episode 计数失效（11-16）

标签改为 15% / 33 trading days 后，`batch.py` 合并 episode 只看间隔、不看方向；33 日窗口内 base rate ~97%，几乎所有 bar 被合并成 1 个 episode（MARA=1），高波动股被误杀，feasible 只有 140。

**修复**：「间隔 > horizon **或方向翻转**」即开启新 episode。修复后 MARA 160 / WDC 48 / MU 66，feasible 140 → 489，最终 30 active。

## 3. `timeguard` 两个假日边界错误（11-18）

为 Slack 六要素新增 `tradingcal.shift()` 时曾自写一份假日表，后发现 `timeguard.py` 早有 `market_holidays` / `is_trading_day`，改为复用并修掉两个真实 bug：
- 元旦逢周六时 NYSE **不在**前一个周五休市（其他周六假日才是），旧实现会把 12/31 误判为非交易日而跳过 CI
- Juneteenth 自 2022 才成为交易所假日，旧实现对 2021 也生效

**约定**：`timeguard.py` 是唯一日历来源。

## 4. `gh_push.py` 删除条目崩溃 / 误删仓库文件

GitHub Git Data API 的 tree 条目，删除文件必须给 `sha: None`；初版对 D 条目仍调 `read_bytes()` 导致崩溃。另有一次 `git add StockData/daily/` 误删 `LITE.csv` / `TWLO.csv`，从远端恢复。

**约定**：`diff --name-status` 分类 A/M/D；推送后核对输出里的 tree 文件数；删除敏感，先确认远端 sha。

## 5. 环境类坑（跨会话反复出现）

- `gh` CLI 未安装 → PAT + REST API
- `github.com` 本地代理 CONNECT 502 / schannel 断连，但 `api.github.com` 通 → `scripts/gh_push.py`
- 下载 job 日志时 Azure SAS 重定向**必须禁用自动重定向并去掉 Authorization 头**，否则 401
- Yahoo / Stooq 从该 IP 被 403 / JS proof-of-work 拦；Nasdaq `/quote/{sym}/info` 偶发 30s 卡顿 → 8 路并发 + 缓存
- Slack app `stocksignalworkbuddyv` 只有 `chat:write`；DM 曾因 Messages Tab 未开启返回 `messages_tab_disabled`（需 app owner 在 api.slack.com 开启，11-11 已解决）
- 后台启动器偶发 `Argument list too long` 导致批处理被跳过；重跑前用 `find ... -name "*.json" -delete` 清旧报告，dry-run 写出的 `quotes/*.json` 会阻塞 rebase

## 6. 数据疑点（未结案）

SLS 2026-11-17 单日 7.47 → 19.15（+156%），成交量 8M → 121M，OHLC 自洽，像真实消息面跳空；但 `quotes/SLS.json`（11-18 03:34 UTC 抓）仍显示 as_of 11-16 / last 7.47。该 bullish 信号由单日事件驱动，风险偏高，展示时不要当成稳定趋势。

## 7. guard 判「太早」后整天丢信号（12-01 / 12-02 / 12-04）

第 1 条事故修的是「job **太晚** + 硬窗口」；修完后还有反方向漏洞：GitHub 也会把 schedule 排到 session 下界**之前**。12-02 postclose job 日志：

```
guard[postclose]: too early for postclose: before 16:30 ET on 2026-12-02 (now 2026-12-02 12:48 ET)
```

`cmd_signal` 返回 `{"skipped": True}`、退出码 0 → job `success`、commit 步骤输出 `No signal changes.`，但 12-01 / 12-02 / 12-04 三个交易日既无 `signals/YYYY-MM-DD.json` 也无 Slack DM（远端 `_runs/` 里同样没有对应 marker，可与档案互相印证）。12-03 的 4 个 run 落在 15:08–16:45 ET，正常产出档案，所以缺口不是数据源问题。

**根因**：`guard()` 只有「拒绝」没有「重试」；marker 是在成功跑完之后才写的，被拒绝的 session 永久没有第二次机会。`_MAX_CATCHUP_DAYS` 只拦陈旧，不解决太早。

**修复（2026-12-04）**：
- `timeguard` 新增 `last_closed_trading_day()`（16:30 ET 为界；凌晨 / 周末 / 假日回退到上一个真正已收盘的交易日）与 `session_lower_bound()`；补跑归属日与 guard 用同一时钟语义，避免「周五凌晨 05:42 被归属到尚未开盘的周五」。
- 新增 `stocklab/catchup.py` + `cli catch-up`：对最近已收盘交易日检查 **marker 或已提交 postclose 档案**双证据，皆无才 `signals.run(day=..., catch_up=True)`；档案在 / marker 丢只 backfill marker（不重发 DM）；marker 在 / 档案丢 no-op。默认 `--days 1`，`--days N≤4` 仅手动补历史。只补 postclose（preclose 是时效性提醒，且 postclose 独立重算 stance）。
- 新增 `signal-catchup.yml`（EDT `47 23 * * 1-5` / EST `53 0 * * 2-6` UTC ≈ 19:47 ET），三个 signal workflow 共用 `concurrency.group: stocklab-signal`，补跑不会与迟到的正常 job 抢档案 / push / DM。
- `signals.run(catch_up=True)` 只给档案加 `catch_up: true` 审计字段，Slack 文案不变。

**约定**：诊断「绿色空跑」先看 guard 日志里的 `too early` 还是 `late`，方向决定是第 1 条还是本条；`ci_status.py` 的 `STEP_PREFIX` 已包含 `Replay skipped`。

## 8. 趋势暂停窗口改造的兼容性坑（2026-12-04）

用户把财报规则改成「窗口内停止**全部**趋势分析、窗口前结束、窗口后重启」，并新增全市场熔断窗口（SPY 阈值检测 + 强制终止/重置 + 立即全量重跑）。改造没有线上事故，但踩了 6 个本地坑，改同类代码前先看：

- **`pd.Timestamp` 是 `dt.date` 的子类**：`circuit_breaker._iso()` 直接 `str(pd.Timestamp(...))` 会返回 `2025-04-10T00:00:00`，`dt.date.fromisoformat()` 抛 `ValueError`。修：`str(pd.Timestamp(value).date())`。
- **默认 kwarg 打破旧 monkeypatch**：`suspension.info()` 无条件把 `days_before/days_after` 传给 `earnings.blackout_info()`，旧测试用 `lambda sym, day: ...` 两参数签名，`TypeError` 被 `try/except` 吞掉 → shadow signal 没被拦。修：`_earnings_kwargs()` 在默认值 `1/1` 时返回 `{}`。
- **flat 时丢了事件日期**：旧 `signals.evaluate_entry()` 只在 `direction != 0` 查 `next_earnings`，窗口内被强制 flat 后无法说明何时重启。修：只要 `day is not None` 就查。
- **别 mock `suspension.note`**：测试里 mock 成固定文案后，断言 `"circuit breaker" in note` 必然失败；保留真实 `suspension.note()`。旧 `test_earnings.py` 断言 `"blackout" in note` 要改成 `"trend suspended"`。
- **远端 `research_latest.json` 用 `r.json()` 解析 raw media 报 `JSONDecodeError`**：改用 `/contents` 的 JSON metadata + `base64.b64decode()` 再 `json.loads()`（见 `api-recipes.md` 坑 6）。
- **本地 config 漂移**：全量重跑前不拉回 `universe_auto.yaml` / `discovery_shadow.yaml` / `candidates_batch.yaml` / `settings.yaml`，会用旧 universe 把注册表从 43 条目倒退。REST 拉回后确认 `active_symbols=43` 与 registry keys 一致，再备份 registry 到 `/tmp/`。

**约定**：口径变更（旧「只抑制新趋势发布」→ 新「强制终止 + 重启」）必须**代码、测试、文档、skill、长期记忆一起改**；`stocklab/earnings.py` 的 docstring 也要同步，否则代码注释会继续描述已废弃的非对称语义。改风险窗口/标签后按 `SKILL.md` 流程 5 做全量重跑。

## 9. 波动 agent「降级池 + marker 日期错配」丢掉 2026-12-11（12-11 发现，12-14 修复）

**症状**：`StockData/daily` 已同步到 12-11，`StockData/vol/` 却停在 `2026-12-10.json`；12-10 档案被一个 `scored=47 / universe_size=47 / alerts=[MSTU 0.9167] / tiers 102 / 0.8922` 的降级模型覆盖，并真的发了 Slack DM；12-12 之后所有 schedule run 都是绿色空跑。

**根因（两个独立缺陷互相喂）**：
1. `sync-data` 在 12-11 21:57 UTC 的 run `48884163378` 里 `skipped=true`（上游 12-11 CSV 未到 22:54 UTC 才发布）。CI 是干净 checkout，跳过同步就只剩约 47 只 whitelisted frames；`vol-signal --guard` 照跑，拟合出一个**没人测量过的模型**，还用 `tiers 102/0.8922` 覆盖了同日 05:47 UTC 正常模型（`48723124674`，`scored=546 / alerts=[]`）写出的正确 12-10 档案。同一份 12-10 数据、两个模型、结论相反。
2. `cmd_vol_signal` 用 `last_closed_trading_day()`（日历归因日 12-11）查 `(day, "vol")` marker 并写 `_runs/2026-12-11_vol.json`，而 `volagent.run()` 用**数据实际** `as_of=2026-12-10` 命名档案。于是 12-12 的 run `49023959429` 明明已 `bootstrap=True` 拉齐全量 556 只 + 12-11 bar（`bars=1203096`），却被 `guard[vol]: already ran vol for trading day 2026-12-11` 挡掉 —— **脏 marker 吃掉了还没到的那根 bar 的幂等槽**，12-11 档案永远缺失。

**修复（2026-12-14，提交 `7d6f947` / 远端 `b5b070059a`）**：
- `volagent.MIN_UNIVERSE = 400` + `data_readiness(as_of, universe_size, cfg, expect_day)`：无条件拒绝 `degraded_universe`，`expect_day` 存在时拒绝 `stale_data`。拒绝时**不打分、不归档、不发 DM、不写 marker**（不占幂等槽）。
- `run(..., expect_day=None, guard=False)`：一切身份都来自 `data_as_of = panel["date"].max()`，`payload["as_of"]`、档案名、marker、freshness 全部绑定它；`attributed_day` 只作审计字段。
- 幂等改成 `archive_exists or (marker_exists and not timeguard.bypassed())`，key 为 `data_as_of`：已提交档案是硬证据，连 `STOCKLAB_SKIP_GUARD=1` 的手动 dispatch 也绕不过；scheduled run 仍靠 marker 去重。
- `cmd_vol_signal` 删掉日历 marker 提前 return，成功后 `store.mark_session_run(result["as_of"], "vol", ...)`。
- `tests/test_vol_readiness.py` 14 例锁死「拒绝无副作用」「按 as_of 幂等」「marker 用 as_of 不用日历日」。

**数据修复顺序（照抄即可）**：① 推送代码；② 从事故前 commit `7660add5b` 恢复被污染的 `StockData/vol/2026-12-10.json` 与 `_reports/vol_agent_latest.json`；③ REST DELETE 脏 `_runs/2026-12-11_vol.json`；④ dispatch `vol-move-monitor.yml` 让 **CI 自己**用全量快照补跑。run `49279667190` 结果：`as_of=2026-12-11 scored=546 alerts=0 tiers 187/0.861/wilson_lb 0.8041 focus_tiers 5/unmeasured`，无 DM；⑤ 拉回远端档案重建看板并推送。

**约定**：本地 `StockData/daily` 起点 2021-01，本地补跑会得到 `tiers 315 / 0.8984` 的高估口径 —— **绝不能推**。补历史一律让生产 CI 跑；`workflow_dispatch` 带 `STOCKLAB_SKIP_GUARD=1` 只绕过 marker，不再绕过已提交档案。诊断「绿色空跑」时除 guard 日志外，必须同时核 `vol/` 档案、`_runs/` marker 与 `_sync/state.json` 的 `bootstrap` / `sessions_done`。
