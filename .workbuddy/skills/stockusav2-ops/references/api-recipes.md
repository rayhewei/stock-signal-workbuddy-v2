# GitHub REST API 配方（StockUsaV2）

`gh` CLI 未安装，且 `github.com` 经本地代理 CONNECT 502 / schannel 断连，但 `api.github.com` 正常。所有 CI 排查都走 REST API。PAT 在项目根 `.gh_pat.tmp`，**绝不写死到任何文件**。仓库 `rayhewei/stock-signal-workbuddy-v2`。

## 通用请求头

```python
import json, urllib.request
from pathlib import Path

pat = Path(".gh_pat.tmp").read_text().strip()
API = "https://api.github.com/repos/rayhewei/stock-signal-workbuddy-v2"
H = {
    "Authorization": f"Bearer {pat}",
    "Accept": "application/vnd.github+json",
    "User-Agent": "stocklab-check",
    "X-GitHub-Api-Version": "2022-11-28",
}
def get(path):
    with urllib.request.urlopen(urllib.request.Request(API + path, headers=H), timeout=60) as r:
        return json.load(r)
```

## 常用 endpoint

| 目的 | 路径 |
| --- | --- |
| workflow 启用状态与 id | `/actions/workflows` |
| 最近运行 | `/actions/runs?per_page=100` |
| 某次运行的 jobs / steps | `/actions/runs/{run_id}/jobs` |
| job 日志（302 到 Azure SAS） | `/actions/jobs/{job_id}/logs` |
| 手动触发 | `POST /actions/workflows/{workflow_id}/dispatches`，body `{"ref":"main"}` |
| 读远端文件 | `/contents/{path}?ref=main`（`content` 为 base64） |
| 远端 main 位置 | `/git/ref/heads/main` |
| 某 commit 详情 | `/git/commits/{sha}` |
| secrets 名称（不含值） | `/actions/secrets` |

## 坑 1：日志下载必须去掉 Authorization

`/actions/jobs/{id}/logs` 返回 302 到 Azure Blob SAS URL；带 `Authorization` 头访问会被 401。禁用自动重定向拿到 `Location`，再用**不带认证头**的请求取内容：

```python
import urllib.error, urllib.request

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

opener = urllib.request.build_opener(NoRedirect)
req = urllib.request.Request(f"{API}/actions/jobs/{job_id}/logs", headers=H)
try:
    with opener.open(req, timeout=60) as r:
        url = r.headers.get("Location")
except urllib.error.HTTPError as e:
    url = e.headers.get("Location")
with urllib.request.urlopen(
    urllib.request.Request(url, headers={"User-Agent": "stocklab-check"}), timeout=90
) as r:
    log = r.read().decode("utf-8", "replace")
```

## 坑 2：识别「全绿空跑」

`conclusion == "success"` 不代表业务动作发生。取 job 里名为 "Generate and ..." 的 step，用 `completed_at - started_at` 算耗时：0–2 秒基本可判定被 guard 提前 return。日志里找 `guard[...]`、`session=... slack=...`、`No signal changes.`。

```python
jobs = get(f"/actions/runs/{run_id}/jobs")["jobs"]
for j in jobs:
    for s in j["steps"]:
        if s["name"].startswith("Generate and"):
            a = dt.datetime.fromisoformat(s["started_at"].replace("Z", "+00:00"))
            b = dt.datetime.fromisoformat(s["completed_at"].replace("Z", "+00:00"))
            print((b - a).total_seconds())
```

## 坑 3：手动触发会绕过 guard

`workflow_dispatch` 由 workflow 里的 `STOCKLAB_SKIP_GUARD=1` 强制运行。它能验证代码在 CI 里跑通 + Slack 投递，但**不会检验新的 guard 逻辑**；guard 只能靠单测和下一次 scheduled run 验证。汇报时务必区分。

## 坑 4：推送前先确认远端位置

`git fetch` 常失败。用 `/git/ref/heads/main` 读远端 sha，用 `/git/commits/{sha}` 看最新 bot commit（`data: daily ingest YYYY-MM-DD`）。确认与本地改动文件无重叠后，用 `scripts/gh_push.py --from HEAD~1` 叠加推送，并核对输出的 tree 文件数。

## 坑 5：`workflow_dispatch` 的 inputs 值一律传字符串

`signal-catchup.yml` 的 `days` 声明为 `type: number`（UI 是数字框、防 shell 注入），但 REST `POST /actions/workflows/{id}/dispatches` 传 `{"inputs":{"days": 1}}` 会返回 **422 `Invalid value for input 'days'`**；改成 `{"inputs":{"days": "1"}}` 才是 204。boolean 同理传 `"true"`。省略 inputs 则走 workflow 默认值 / `${{ ... || 1 }}` fallback——这正是验证 schedule 事件路径的做法。

另：即使 catch-up 是 no-op，`build_dashboard.py` 仍会因 `generated_at` 时间戳变化产生一个 bot commit（只含 7 个 dashboard 产物），远端 HEAD 前进一步；属正常行为，不要误判成代码被覆盖（回读 `/commits/{sha}` 看 files 即可）。

## 已知 workflow id

`signal-postclose` 曾以 `413085475` 触发 dispatch；id 会变，用 `/actions/workflows` 按 `name` 现查更稳妥。`workflow_id` 也可以直接传文件名（如 `signal-catchup.yml`），比数字 id 稳定。

## 坑 6：读远端 JSON 别用 raw media + `r.json()`

`Accept: application/vnd.github.raw` 拿到的字节里若含 `NaN` / 非标准 JSON，`json.load()`（simplejson）会抛 `JSONDecodeError`（`StockData/_reports/research_latest.json` 实测）。读 JSON 一律走 `/contents/{path}?ref=main` 的元数据 + base64：

```python
import base64
meta = get(f"/contents/{path}?ref=main")
obj = json.loads(base64.b64decode(meta["content"]).decode("utf-8"))
```

raw media 只用于取纯字节（ZIP / CSV / 大文件），不用于 JSON。
