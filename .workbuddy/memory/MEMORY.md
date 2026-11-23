# StockUsaV2 — 项目长期记忆

> 精炼版长期笔记（每日流水账见 `.workbuddy/memory/YYYY-MM-DD.md`；可复用操作流程见项目级 skill `.workbuddy/skills/stockusav2-ops/`）。

## 项目定位
美股趋势信号研究 + 监控系统。工作区 `D:/Software/WorkBuddy/StockUsaV2`，远端 `rayhewei/stock-signal-workbuddy-v2`。
链路：候选池 → 策略研究/OOS → 合格股注册表 → 每日 signal → Slack DM → dashboard。
**LLM 只做策略研究与发现，日常信号由确定性代码生成**（不由 LLM 产出）。

## 关键路径
- 注册表 `config/strategy_registry.json`：`symbols[].status = active|watch`，含 `oos`、`category`
- 设置 `config/settings.yaml`：标签 15% / 33 交易日，embargo 33，`labeling.categories` 为配置驱动
- 候选池 `config/candidates_batch.yaml`（552 symbols）
- 数据 `StockData/daily/*.csv`；信号 `StockData/signals/YYYY-MM-DD.json`；幂等标记 `signals/_runs/`
- 生成 `scripts/build_dashboard.py` → `dashboard.html`、`dashboard_snapshot.json`、`dashboard_trends.js/.json`、`dashboard_site/`
- 推送 `scripts/gh_push.py`；PAT 在 `.gh_pat.tmp`（不入库）
- 时间与日历唯一来源 `stocklab/timeguard.py`（NYSE 假日算法生成）

## 环境与约定
- Python：`/c/Users/rayhe/.workbuddy/binaries/python/envs/default/Scripts/python`（含 numpy/pandas/scipy/requests/pytest）；系统 python 缺依赖
- `gh` CLI 未安装 → 查 CI 一律用 PAT + GitHub REST API
- `github.com` 走本地代理会 CONNECT 502，但 `api.github.com` 通 → **推送一律用 `scripts/gh_push.py --from HEAD~1`**（叠加到远端当前 HEAD、tree 校验不丢文件）
- 验证：`python -m pytest tests/ -q`、`python -m compileall -q stocklab/ scripts/`、`node --check`、无头 Chrome 在 `/c/Program Files/Google/Chrome/Application/chrome.exe`
- 用户偏好：中文输出；改完要推送到 GitHub 并如实说明验证范围

## 核心语义
- **Earnings blackout**：财报日前 1 交易日 + 当天 + 后 1 交易日；只抑制**新趋势发布**，不阻止已有趋势结束；研究层 mirror 同语义
- **速度类别**（配置驱动、strictest-first）：TURBO ±11% ≤5d >90%；RAPID ±15% ≤15d >90%；FAST ±15% ≤21d >80%；SLOW ±15% 22–33d >80%；其余未分类
- **趋势字段**：`trend_start` / `trend_days` / `expected_end` / `success_rate`（有类别取类别成功率，否则取 OOS precision）
- **目标价**（2026-11-23 新增）：`trend_target_price` = `trend_start_price × (1 ± 类别幅度)`（TURBO ±11%，其余 ±15%），锚定趋势起始 bar、整个趋势期间固定；与 `target_price`（从当日现价算的滚动止盈位，Slack 标 `rolling target ... (from now)`）不是同一个数；历史档案无该字段时由起始价现场推导
- **Slack DM 七要素**（硬性）：symbol、bullish/bearish、start date、expected end date、trading days、success rate、target price
- **Dashboard 趋势表**：7 列，目标价列显示固定目标 + 起始价/现价/距现价%/已达标
- **Dashboard 新趋势**：只收 `active` 股、最新信号档案里仍成立、14 自然日回看，按 `(symbol, stance, trend_start)` 去重；用 `<script>` 标签而非 fetch，保证 `file://` 也能自动刷新

## CI / 调度
- 4 个 workflow：`daily-ingest`（无 guard）、`evolve`（周日）、`signal-preclose`、`signal-postclose`
- cron 避开整点：preclose `7 19`/`17 20` UTC；postclose `27 21`/`37 22` UTC
- GitHub 整点 schedule 会延迟 3–6h → guard **不用** ±30min 硬窗口，改为「归属交易日 + session 最早时刻下界」；`(交易日, session)` marker 给双 DST cron 去重；手动 dispatch 强制重跑（`STOCKLAB_SKIP_GUARD=1`）
- 每轮 signal 跑完 CI 重建 dashboard 并一起提交

## 线上
- 分享链接 `https://wbapp-wlfcdioaa3bmizfofusjrs.app.workbuddy.host/?sharecode=QWQ4RQKNFS`
- `dashboard_site/` 是**静态上传快照**，线上要看新数据必须重新发布（发布为应用）；数据源 >36h 页面会提示「线上可能待重新发布」

## 状态（截至 2026-11-19）
- 30 active（29 批处理 + AAOI core）；4 类别中仅 FAST 1 只（RIOT）；测试 **81 passed**
- 待观察：11-19 scheduled run 是新 guard 首次实战；SLS 11-17 单日 +156%（量 8M→121M）为事件驱动信号，风险高

## 已发生过的事故（详见 skill references）
- 11-12～11-18 signal job 全绿空跑：整点 cron 延迟 + 硬窗口 guard 静默 return，导致 6 个交易日无信号、无 Slack DM
- 33d 标签下 episode 计数只看间隔不看方向，高波动股被误杀
- `timeguard` 两个假日边界错误（元旦逢周六、Juneteenth 起始年份）
- `gh_push.py` 删除条目崩溃（D 条目需 `sha: None`）
