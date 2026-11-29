# Civitai 大师（astrbot_plugin_civitai_master）

Civitai 云端生图 + 模型收藏夹 + Buzz 经济自动化。基于 Civitai Orchestration API，生图全走云端，不占本地显卡。

## 状态

- **P0 + P1 已实现，本地测试全过**（2026-10-16）
  - 收藏夹：本地扫描 → SHA256 → `by-hash` 反查 civitai → 自动补全生态/URN/触发词（实测 70 文件 68 可用）
  - 云端生图：sdcpp 六生态（anima/illustrious/sdxl/sd1/pony/flux1/flux2），LoRA 叠加
    （实测 waiANIMA+绯英 = 13 Buzz / 35s；cottonanima 纯底模 = 11 Buzz / 28s）
  - Buzz：`/civ buzz` 三色余额（tRPC 实测 blue/green/yellow）+ 今日本地消耗统计
  - 自动点赞：`/civ autolike`，每日 UTC 0 点后定时一轮，50 赞上限 = 100 Blue Buzz/天
    （实测限量 2 赞 +4 Buzz，满额拦截正常）
  - **每日白拿（2026-11-04 新增）**：`/civ daily`，每 UTC 日自动一轮
    - `dailyBoost` 领每日助推 **+25**
    - `firstDailyFollow` **关注 3 个新面孔 → 立刻取关**，+10/人 = **+30**，关注列表不留痕
    - 搭配自动点赞 +100，免费额度 **155 Blue Buzz/天**（`firstDailyPost` 另 +25，须真发一张图，未做）
  - 新版本通知：`/civ notify` 定时轮询监控模型，出新版推送（需配 notify_umo）
  - LLM 工具（9 个，`civ_` 前缀）：`civ_generate_image`（`enable_draw=true` 才注册）/
    `civ_search_models` / `civ_get_model_detail` / `civ_manage_favorites` / `civ_get_buzz_balance` /
    `civ_list_base_models` / `civ_get_base_model_params` / `civ_list_loras` / `civ_get_lora_params`；
    开 `register_legacy_tool_aliases` 时另注册旧名（`search_civitai_models` 等）做过渡兼容
  - 调度器：自包含 asyncio loop（60s tick），autolike/notify/日报三路定时

## 前置条件

- **`civ_shared.py` / `civitai_api.py`（仓库自带，不再需要外部目录）**：`vendor/` 里放了一份快照，`netpool.py` 在导入期按「外部 `AutoCivitai`（`AUTOCIVITAI_DIR` 或自动探测）→ 仓库内 `vendor/`」的顺序加载，所以单独克隆本仓库就能起，不会再有 `No module named 'civ_shared'`。若你本地另有 `AutoCivitai` 目录（里面的 `civ_shared.py` 可能比这份快照新），它会被优先使用——那边的改动不必同步到本仓库也能生效；查找顺序是 `AUTOCIVITAI_DIR` → `<AstrBot 环境目录>/AutoCivitai` → `~/AutoCivitai` → `~/AstrBot/AutoCivitai`。
- Python 依赖：`aiohttp`、`requests`、`cryptography`（见 `requirements.txt`）、`pydantic`（AstrBot 自带）。`playwright` 只有 Civitai 登录自动化那条路径用到，没装不影响生图与收藏夹。

## 指令（统一 /civ 子指令入口）

| 指令 | 说明 |
|---|---|
| `/civ cf <底模名> <提示词> [参数]` | 云端生图（提交后每秒轮询，约 10-40s 出图）。参数 `--lora 名:权重 --neg 负词 --w --h --steps --cfg --seed --n`；配置 `enable_draw=false` 时不可用 |
| `/civ fav list [checkpoint\|lora]` | 收藏夹列表 |
| `/civ fav scan` | 重新扫描本地模型目录补全 |
| `/civ fav add <civitai_id>` | 按 civitai 模型 id 入藏 |
| `/civ fav remove <名称>` / `/civ fav note <名称> <备注>` / `/civ fav info <名称>` | 管理 |
| `/civ cloudfav rebuild` / `status` | 重建 / 查看收藏夹轻量索引（`cloud_favorites.json` + 逐条映射） |
| `/civ buzz` | 三色 Buzz 余额 + 今日/近 7 日消耗 |
| `/civ autolike on\|off\|now\|status` | 每日自动点赞领 Buzz |
| `/civ daily status\|now\|boost\|follows [n]\|clean\|on\|off` | 每日白拿：领助推 +25、关注 3 人（关注后立刻取关）+30 |
| `/civ notify add <名称\|id> \| remove \| list \| check` | 模型新版本通知 |

## 配置

`data/config/astrbot_plugin_civitai_master_config.json`：

- `enable_draw`：**是否启用画图**（默认开）。关闭后不向 bot 注入 LLM 工具，`/civ cf` 直接拒绝；
  收藏夹、`/civ buzz`、自动点赞、每日白拿、新版本通知不受影响
- `api_key`：Civitai API key（必填）
- `sd_models_root`：本地模型根目录
- `default_ecosystem` / `default_width` / `default_height` / `default_steps` / `default_cfg`
- `buzz_budget_per_job`：单次 Buzz 预算闸门（0=不限）
- `autolike_enabled` / `autolike_daily_limit`(50) / `autolike_delay`(1.5s) / `autolike_nsfw`
- `notify_umo`：通知推送目标（AstrBot 会话 umo，如 `aiocqhttp:GroupMessage:123`），留空只进日志
- `notify_check_interval_hours`(1) / `daily_report_hour`(9)
- `poll_interval_seconds`(2.0) / `poll_max_wait_seconds`(120)：生图任务轮询间隔与总超时。
  **别调大**：框架对单次工具调用有 150 秒硬超时，这项设过大会被框架直接掐断、用户只看到「卡住」
- `allow_nsfw_generation`（默认**开**）：只控制「允不允许发起 NSFW 意图」，**不参与余额判定**
- `enable_readonly_tools_when_draw_off`（默认**开**）：`enable_draw=false` 时仍注册 7 个只读工具
- `cloud_favorites_file`：轻量索引文件名（留空 = `cloud_favorites.json`）
- `login_service_url`：Civitai 登录服务地址（AutoCivitai app.py，默认 `http://127.0.0.1:8600`）

### NSFW 提交口径（v6.2）

默认路径**不声明成熟内容** —— 不声明成熟内容时平台不拦，blue 照样结算，出图分级由平台判
（实测：`allowMatureContent:false` + `nsfwLevel:"pg"` + `currencies:["blue"]` → 202 成功扣 2 blue）。
只有显式 `allow_mature_content=true` 才算「声明成熟」，那条路要 Yellow；余额不足时**只做提示**
（改用默认路径可继续出图），本地不预检余额、不阻止重试。`allow_nsfw_generation=false` 拒绝的是
「NSFW 意图」，跟余额无关。

### LLM 工具注册矩阵

| `enable_draw` | `enable_readonly_tools_when_draw_off` | 注册结果 |
|---|---|---|
| false | false | 0 个 `civ_*` |
| false | true（默认） | 只读 7 个：`civ_search_models` / `civ_get_model_detail` / `civ_get_buzz_balance` / `civ_list_base_models` / `civ_get_base_model_params` / `civ_list_loras` / `civ_get_lora_params`（+3 只读别名） |
| true | 任意 | 9 个规范名（+5 兼容别名） |

`civ_generate_image` 与 `civ_manage_favorites`（add/remove 会写收藏）在这两档都不注册。

## 数据

- 收藏夹（v2，id 为唯一标识）：`data/plugin_data/astrbot_plugin_civitai_master/favorites.json`
  - `models` 区：key = `model_id@version_id`（如 `953201@1067184`），有 civitai 记录的模型
  - `local_only` 区：key = 本地文件名，无 civitai 记录的本地模型（cloud_ready=false）
  - 条目字段：name（civitai 名）/ local_name（本地文件名）/ type / ecosystem / model_id /
    version_id / air_urn / trigger_words / local_path / file_hash / note（备注）/ use_count
  - 旧版 list 结构自动迁移；v1 数据备份在 `favorites_v1_backup.json`
- 收藏夹轻量索引（**派生文件，可随时重建**）：`cloud_favorites.json` + `cloud_favorites.mapping.json`
  - 只读 `favorites.json` 生成，两份带同一个源指纹（源文件 SHA256）；原始收藏是唯一真源
  - 写入成功后自动重建；也可 `/civ cloudfav rebuild` 手动重建
- 收藏夹页：`pages/favorites/index.html`（Dashboard → Civitai 大师 → 收藏夹）
  - 只做收藏的增/删/改/查，**不读写任何配置**；配置走 AstrBot「插件配置」页
  - 五条业务端点：`GET /web/favorites`、`GET /web/favorites/detail`、
    `POST /web/favorites/add`、`POST /web/favorites/note`、`POST /web/favorites/remove`
  - 身份只认 Dashboard 登录；Open API key（`api_key:` 前缀）一律 403；`revision` 过期返 409
- 已赞记录：`liked_images.json`（按 UTC 日期，防重复/防 toggle 反赞）- 关注领分账：`followed_users.json`（`seen` = 已拿过奖励的对方 id，永久去重；
  `farm` = 本插件刷过分的 id，用于清理取关残留；`by_day` = 按 UTC 日的记录）
- 用量：`usage.json`（近 30 天）｜调度状态：`state.json`｜监控列表：`notify_watch.json`
- 临时图：`temp/`

## 技术要点（实测结论）

- **Buzz 日额度全按 UTC 日**（北京 08:00 换日）：点赞 50、关注 3、助推 1，超了不给，
  且重复提交不会吃掉当天额度（账本判重后把额度还回来）。调度器必须用 UTC 日期判断换日
  （2026-11-04 修：原来用本地日期，00:00~08:00 这段会把前一天的额度当新一天用）。
- **`firstDailyFollow` 的真相**（`src/server/rewards/active/firstDailyFollow.reward.ts`）：
  - 发奖只在 `if (following)` 那一支：`user.controller.ts` 的 `toggleFollowUserHandler`
    在「变成已关注」时 `apply()`；**取消关注不回收** → 关注→立刻取关，Buzz 保留。
  - 账本幂等键 `firstDailyFollow:<对方id>-<我id>-<我id>` **永不过期**，官方 tooltip
    明写 "If you unfollow and follow the same person, you will not get this reward again."
    → 同一个人一辈子只给一次，本地 `seen` 必须永久去重。
  - 硬额度：`awardAmount 10 / cap 30` = 每天前 3 个新面孔。
  - `dailyBoost` 同理：`claimDailyBoostReward` 每 UTC 日 +25；`firstDailyPost` +25
    但要求 `isPublished && !isScheduled` —— 必须真发一张图（草稿不给），故默认不做。
- **别用 `asyncio.to_thread`**（2026-11-04 踩爆）：AstrBot 的默认执行器会被其他插件里
  未设超时的 civitai/DNS 调用占满，占满后本插件的 `to_thread` 永远排队 —— 事件循环还活着
  （`/status` 110ms 回），日志却一片安静，看起来像「链跑一半卡死」。本插件所有外部 HTTP
  一律走 `netpool.to_thread`（自建 8 线程池）。
- **点赞/onboarding 门禁**：原来只信 MCP `mcp.civitai.com` 的 whoami，那台机器连不上时
  整个自动点赞被硬拦（11-02~11-04 连续三天白丢 100 Buzz/天）。现在主路径是 tRPC
  `user.getSelfStatus`（同一份 onboarding 数据），MCP 兜底，两者都挂则放行并告警。
- 生图端点：`POST https://orchestration.civitai.com/v2/consumer/workflows`（wait=0 提交 + 每秒轮询），
  body `{"steps":[{"$type":"imageGen","input":{...}}]}`（$type 单键）
- **图片下载必须走 GetBlob**：`GET /v2/consumer/blobs/{id}` + Bearer 认证 = 原图；
  workflow 返回的签名 `url`/`previewUrl` 是**模糊预览版**（实测 44KB vs 187KB，4 倍差距）！
  与账号浏览级别无关，插件优先 GetBlob、失败回退签名 URL
- **civitai.red 的 orchestration 被 Cloudflare 拦截**，生成只能走 com；by-hash/详情/图流走 red
- **HTTP 层全部 requests + asyncio.to_thread**：AstrBot 事件循环内 aiohttp 实测不可靠
  （首条 yield 后 await aiohttp 会导致后续 yield 丢失），requests 经 civitai_api.py 大量验证
- by-hash 只认 **SHA256 full hex**（CRC32 404）；civitai.red 偶发 TLS 风控，余额查询已加重试
  （点赞/生图不重试：toggle 幂等、重复扣费）
- AIR URN：`urn:air:<eco>:<checkpoint|lora>:civitai:<modelId>@<versionId>`
- **云端生态白名单**：sdcpp 引擎仅支持 `sd1/sdxl/anima/flux1/flux2`
  （实测 `illustrious`/`pony` 提交 400: No derived type found for discriminator value；
  伪装 sdxl 也执行失败）。illustrious 底模/LoRA 请走本地 Forge Neo。
  插件提交前校验生态白名单 + LoRA/底模生态一致性，失败自动拒绝不烧 Buzz
  （workflow 执行失败其实会退款 credit，但预检省去等待）
- 价格实测：anima/illustrious/sdxl 1024²/25步 = 11 Buzz，LoRA +2/个；whatif 参数未生效，预算闸门靠预估公式
- 点赞：`POST /api/trpc/reaction.toggle`，返回 created(+2)/removed；**com 与 red 共享反应状态，固定用 com**
- 余额：`GET /api/trpc/buzz.getBuzzAccount?batch=1&input={"json":{}}`（非官方，有降级）
- 前置：账号完成 onboarding（Buzz 步 recaptcha 须浏览器手动过一次）
- 指令路径实测（CCN Debug Bridge）：群聊发 `/civ buzz` 指令链路完整通；
  私聊路径（friend_message_needs_wake_prefix=False）不剥 `/` 前缀，行为待真机确认

## 文件

```
main.py          入口 + 唯一指令 /civ（子命令 cf / fav / cloudfav / buzz / autolike / daily / notify）
civitai_client.py Civitai API 薄客户端（civ_shared 的转发层：hash 反查 / 详情 / 搜索 / 下载 / SHA256；main.py、llm_tools.py、model_params.py、model_search.py、notify.py、web_favorites.py 都经它）
cloud.py         Orchestration API 封装（submit/poll/download/extract + format_task_summary）
favorites.py     收藏夹 CRUD + 本地扫描 + hash 反查填充
cloud_favorites.py 收藏夹轻量索引（cloud_favorites.json + 映射，纯只读重建）
model_params.py  推荐参数解析（description / images.meta → 可传参数）
web_favorites.py 收藏夹页五条业务端点（Dashboard 身份 + 严格 v2 写路径）
pages/favorites/index.html 收藏夹页
model_search.py  by-hash / 模型详情 / 搜索桥接（复用 AutoCivitai civitai_api）
buzz.py          三色余额查询（tRPC）
autolike.py      自动点赞（图流 + reaction.toggle + 限速 + 断点续领）
daily.py         每日白拿（dailyBoost 领取 + 关注 3 人→立刻取关 +30）
netpool.py       插件自建 HTTP 线程池（别用 asyncio.to_thread）+ civ_shared 加载（外部 AutoCivitai 优先、vendor/ 兜底）
vendor/civ_shared.py  vendored 快照：统一契约（线程池 / 收藏夹 / 下载 / 生态映射），外部 AutoCivitai 不在时用它
vendor/civitai_api.py vendored 快照：Civitai 原生 API 封装（civ_shared 的 ensure_civitai_api 会加载它）
notify.py        模型新版本监控轮询
usage.py         用量统计
scheduler.py     定时调度（白拿链/autolike/notify/日报，UTC 日对齐 + 失败重试）
llm_tools.py     function calling 工具（9 个规范名 + 5 个兼容别名）
_conf_schema.json 配置项定义（30 项）
```

## 已知事项

- LLM 工具需 AstrBot 环境（pydantic）；本地 venv 测试已装 pydantic + aiohttp
- `whatif=true` 未生效（直接执行），预算闸门用本地预估公式（误差 ±2 Buzz）
- Robin/银狼两个本地 LoRA 无 civitai 记录（cloud_ready=false），疑为本地自炼
