# 灰度缺陷检测 · 共享内存两槽交接（含进程重启恢复）

固定尺寸的 8 位灰度 PNG 从网页提交，FastAPI 接单，NumPy 跑一个**固定权重**的
检测模型产出缺陷掩膜；掩膜写入两个共享内存槽，由本机复核进程领取后读取。

**重启恢复（本次新增）**：每个槽的共享内存段尾部带有一份校验过的状态记录
（状态、原结果号、原 `claim_token`、摘要、期限、统计）。推理 API 进程重启后，
只要 Linux IPC 命名空间（`/dev/shm` 段）还在，启动时逐条核对“记录 vs 槽内字节”：

- 期限内的 `published` → 按**原结果号**重新出现在网页/接口，可照常领取；
- 已 `held` 的掩膜 → 保留**原 `claim_token`**，复核进程可接着慢读，并凭原 token 释放；
- 过期未领 / 摘要不符（损坏）/ 残留 `reserved`（写入中断）/ 记录头损坏 → 清空对应槽并在网页给出丢弃原因；
- 已成功释放的结果写入 durable `free` 记录，重启后不会重新出现；
- 恢复是启动时同步完成的：恢复出的空槽立刻可接单，无需等待旧掩膜读完。

## 需求对照

| 需求 | 实现 |
| --- | --- |
| 网页提交固定尺寸灰度图 | `GET /` 演示页；`POST /api/inspect` 只接受 64×64、mode `L` 的 PNG |
| FastAPI 接单 | `app/main.py` |
| NumPy 固定权重模型 | `app/model.py`，3×3 高通卷积 + 固定阈值，无训练/无持久化 |
| 两个共享内存槽 | `app/slots.py`，容量 2 的 `/dev/shm/<prefix>-<i>` 段 |
| 本机复核进程 | `app/reviewer.py`，轮询结果 → 领取 → 直读 SHM 慢读 → 校验摘要 → 凭 token 释放（带重试） |
| 网页按结果号试读、可放慢 | `GET /api/results/{id}/stream?token=..&chunk_size=..&delay_ms=..`；页面另有“按结果号领取”输入框与每槽“领取慢读”按钮 |
| 发布后限期内只能领一次 | `published` 状态 + wall-clock `expires_at`；二次领取 409 |
| 过期未领则腾出槽位 | 状态变更与后台 sweeper 惰性回收；**重启时**也按持久化期限核对并丢弃 |
| 已领掩膜跨期限仍原样读完 | `held` 不受发布期限约束；重启后凭持久化原 token 恢复，摘要校验字节一致 |
| 读完或断开即释放 | 流式响应 `finally` 中 `release`，断开也会走到；复核进程 `finally` 释放且失败重试 |
| 迟到释放不影响新结果 | 释放同时匹配 `result_id` 与 `claim_token`（代际校验），旧 token 空操作 |
| 慢读有空槽继续接单、满槽重试且不跑模型 | 先 `reserve()` 再推理；无空槽 429 `slots_full`，模型不执行 |
| 模型出错归还槽位 | 异常时 `abort()`；`reserve` 已持久化 `reserved` 标记，进程崩溃则重启按“写入中断”清槽 |
| **API 重启后按原结果号领取期限内掩膜** | 段尾记录持久化 + 启动对账（`SlotManager._recover_slot`），结果号/token 不变 |
| **已领取掩膜重启后可接着读、凭原 token 释放** | `held` 记录（含原 token、wall 时间线）随段恢复；`release` 识别原 token；复核释放重试覆盖重启窗口 |
| **各槽留存可恢复状态和摘要，启动核对记录与字节** | 每段 `[mask 4096 B][record header 4096 B]`，JSON 记录带 sha256 校验与载荷摘要 |
| **过期未领/损坏/写入中断 → 清槽** | 分别归因 `expired_unclaimed` / `content_corrupt` / `write_interrupted` / `header_corrupt`，清零并写 free 记录 |
| **已释放结果不能重现** | 释放先写 durable `free` 记录再清零载荷；重启只恢复 free，原 id 永久不可查 |
| **恢复后空槽即可接单** | 启动对账为同步短操作；丢弃/释放立即回到 free，`publish` 可直接占用 |
| **网页显示各槽恢复结果和丢弃原因** | `/api/state` 与 `GET /api/recovery` 返回 `recovery[]`；页面第 3 区渲染徽章 + 中文原因 |
| Docker Compose 启动网页 + 复核进程 | `docker-compose.yml`（api + reviewer 共享 IPC 命名空间） |
| **保留 IPC 命名空间的进程重启办法** | 镜像 CMD 为 `docker/entrypoint.sh` 监督循环；`scripts/restart_api.sh` 只重启容器内 uvicorn 进程 |

## 槽位状态机

```
free --reserve--> reserved --commit--> published --claim--> held
  ^                  |                   |                   |
  |                abort          过期未领回收            release
  +------------------+--------------------+-------------------+
        (held 若长期无读取，由 idle 回收器兜底；每次读取刷新计时)
```

- **reserve 先行**：满槽时在推理之前返回 429，保证“满槽不跑模型”。
- **reserve 即落记录**：`reserved` 头写入段尾；若进程在推理/写入期间死亡，
  下次启动判定为 `write_interrupted` 并清槽。
- **commit 以记录为提交点**：先把 4096 字节掩膜写入段首（偏移 0，老的
  payload-only 读取方不受影响），再写带 sha256 摘要的 `published` 头。
- **published**：只能领一次且在期限内；运行期过期由惰性回收/sweeper 清理；
  跨重启的过期由启动对账清理（wall clock 比较）。
- **held**：跨过发布期限仍然可读；重启后用记录里的**原 token** 恢复，
  只在读完/断开/显式释放/空闲回收时归还。
- **释放 durability**：`release`/回收先把段尾头改成 `free`（无结果身份），
  再清零载荷；因此一旦释放成功，重启也不会让旧结果复活。
- **迟到释放**：token 代际校验使旧 claim 的释放成为 no-op。
- **兜底**：`held` 长时间无读取（默认 120 s，`none` 关闭）视为读者已死并回收；
  每次 HTTP 流式读取刷新计时，正常慢读不会被误杀。

## 持久化布局与启动对账

每个段文件 `/dev/shm/<MASK_SHM_PREFIX>-<i>`（默认前缀 `gsbmask`）大小为
`width*height + 4096`：

```
偏移 0                         偏移 4096                 段尾
+-----------------------------+--------------------------+
| mask payload (uint8, 0/255) | header region (4096 B)   |
+-----------------------------+--------------------------+
                              | 64 B 定长前缀            |
                              |  magic "GSBSLOT1"        |
                              |  version / json_len      |
                              |  sha256(JSON 记录)       |
                              +--------------------------+
                              | JSON 记录（状态/id/token/|
                              |  digest/wall 期限/stats）|
                              +--------------------------+
```

- 段通过原生 `open("/dev/shm", O_RDWR)` + `mmap` 打开，**不经过**
  `multiprocessing.resource_tracker`，所以 API 被 `SIGKILL` 不会触发段被
  资源跟踪器自动 unlink。
- 启动时对每个已存在的段：校验 magic/版本/长度/记录 sha256 → 解析 JSON →
  重算载荷 sha256 与记录 `digest` 比对 → 按状态与 wall-clock 期限决定恢复或丢弃。
- 对账结果逐项进入 `SlotManager.recovery_report()`，并通过 `/api/state` 的
  `recovery` 字段与 `GET /api/recovery` 暴露；同时写入事件流
  （`recovery_new_slot / recovery_free / recovery_published / recovery_held /
  recovery_discarded`）。

| 启动所见 | 结果 `outcome` | 处理 / `reason` |
| --- | --- | --- |
| 段不存在（新建） | `new_free` | 写 free 头，空槽可用 |
| 有效 `free` 记录 | `recovered_free` | 防御性清零载荷，空槽可用 |
| 有效 `published`，摘要相符，未过期 | `recovered_published` | 恢复原 `result_id` 与剩余期限，可领取 |
| 有效 `published`，已过 wall 期限 | `discarded` / `expired_unclaimed` | 清零 + free 头 |
| 有效 `held`，摘要相符 | `recovered_held` | 恢复原 `result_id` + 原 `claim_token` |
| 载荷 sha256 不符 | `discarded` / `content_corrupt` | 清零 + free 头 |
| 残留 `reserved` | `discarded` / `write_interrupted` | 清零 + free 头 |
| 头 magic/校验/JSON 损坏或状态未知 | `discarded` / `header_corrupt` | 清零 + free 头 |
| 段大小与当前几何不符（如旧版 4096 B 段） | 重建为 `new_free` | 不兼容旧段删除重建 |

> 恢复保证的边界：记录与字节都在该 Linux IPC 命名空间的 `/dev/shm` 里。
> 仅重启 API **进程**（或同容器内监督重启）即可恢复；若容器被重建
> （`docker compose restart/down/up` 中容器重建、宿主机重启、IPC 命名空间
> 销毁），`/dev/shm` 随之消失，启动时只会得到全新空槽——这正是题目约定的
> “只要 IPC 命名空间还在”。

## 运行

### Docker Compose（网页 + 复核进程）

```bash
docker compose up --build
# 网页： http://localhost:8000/
```

`api` 与 `reviewer` 通过 `ipc: shareable` / `ipc: service:api` 共享 IPC
命名空间，复核进程能打开 `/dev/shm/gsbmask-0` 与 `gsbmask-1`。

镜像的默认 `CMD` 是 [`docker/entrypoint.sh`](docker/entrypoint.sh)：一个
`while true` 监督循环，以前台子进程方式运行 uvicorn，退出后 1 s 重启。
`reviewer` 服务用自己的 `command` 覆盖该 CMD，直接运行复核进程。

#### 保留 IPC 命名空间的 API 重启办法

关键：**只重启容器里的 uvicorn 进程，不要重启/重建容器**。

```bash
# 优雅重启（SIGTERM；uvicorn 走完 lifespan，段与记录保留）
scripts/restart_api.sh

# 模拟进程异常退出（SIGKILL；监督循环 1 s 后拉起新 API）
scripts/restart_api.sh --kill
```

脚本通过容器内 `/run/gsb-uvicorn.pid`（由 entrypoint 写入）给 uvicorn 发信号，
然后轮询 `http://localhost:8000/health`，并打印容器内尚存的
`/dev/shm/gsbmask-*` 段。也可以手动执行等价命令：

```bash
docker compose exec -T api /bin/sh -c 'kill -TERM $(cat /run/gsb-uvicorn.pid)'
# 异常退出：
docker compose exec -T api /bin/sh -c 'kill -9  $(cat /run/gsb-uvicorn.pid)'
```

> 不要用 `docker compose restart api` / `docker restart gsb-demo-api-1`
> 来验证恢复：那会停止并重新创建容器、重建 IPC 命名空间，`/dev/shm` 段不保留。
> `docker compose up -d --build` 重建镜像/容器同理。

重启后打开网页第 3 区即可看到每个槽的 `已恢复·待领取 / 已恢复·领取中 /
已丢弃·原因`；在第 2 区输入重启前的原结果号（或点槽位上的“领取慢读”）即可继续。

### 本机直接跑（同样验证进程重启恢复）

```bash
pip install -r requirements.txt
# 终端 A：用监督循环启动 API（PID 文件写到 /tmp，便于按 PID 重启）
MASK_SHM_PREFIX=gsbdemo MASK_TTL_SECONDS=8 MASK_UNLINK_ON_CLOSE=0 \
  GSB_UVICORN_PIDFILE=/tmp/gsb-uvicorn.pid \
  sh docker/entrypoint.sh
# 终端 B：复核进程
MASK_SHM_PREFIX=gsbdemo python -m app.reviewer --base-url http://127.0.0.1:8000 \
    --chunk 512 --delay-ms 200
```

保留 IPC 的进程重启：

```bash
kill -TERM "$(cat /tmp/gsb-uvicorn.pid)"   # 优雅
kill -9   "$(cat /tmp/gsb-uvicorn.pid)"     # 异常退出
```

普通一次性启动（不使用监督循环）也可以：

```bash
MASK_TTL_SECONDS=8 MASK_SHM_PREFIX=gsbdemo uvicorn app.main:app --port 8000
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/inspect` | 上传 PNG，返回 `result_id` / `slot` / `digest` / `stats` |
| GET | `/api/results` | 当前可领取的结果（含重启恢复的 `published`） |
| GET | `/api/results/{id}` | 单个结果状态（重启后原 id 可查） |
| POST | `/api/results/{id}/claim` | 领取一次，返回 `claim_token` 与段名 |
| GET | `/api/results/{id}/stream` | 按块慢读（`chunk_size`、`delay_ms`） |
| GET | `/api/results/{id}/mask` | 整张读取（仍算一次领取，读完自动释放） |
| POST | `/api/results/{id}/release` | 释放，body：`{"claim_token": "..."}`（原 token 跨重启有效） |
| GET | `/api/state` | 槽位状态、**`recovery[]` 恢复报告**、事件、模型运行次数 |
| GET | `/api/recovery` | 仅返回各槽启动恢复结果与丢弃原因 |
| GET | `/health` | 健康检查 |

错误码：`invalid_image`(400)、`payload_too_large`(413)、`slots_full`(429)、
`model_failed`(500)、`already_claimed`/`claim_not_held`(409)、
`not_claimable`/`expired`(410)、`unknown_result`(404)。

`recovery[]` 每项：`{slot, segment, outcome, reason, result_id, digest, detail,
expires_in?}`，`outcome` 取值见上表。

## 配置

| 环境变量 | 默认 | 含义 |
| --- | --- | --- |
| `MASK_WIDTH` / `MASK_HEIGHT` | 64 / 64 | 固定尺寸（决定载荷字节数与段布局） |
| `MASK_TTL_SECONDS` | 10 | 发布后领取期限（wall clock 持久化，跨重启生效） |
| `MASK_SLOT_CAPACITY` | 2 | 槽位数量 |
| `MASK_SHM_PREFIX` | 随机 | 共享内存段前缀（API 与复核进程须一致；重启须沿用） |
| `CLAIM_IDLE_TIMEOUT_SECONDS` | 120 | 已领但无读取的回收时限，`none` 关闭 |
| `MAX_UPLOAD_BYTES` | 1 MiB | 上传上限 |
| `SLOT_SWEEP_INTERVAL` | 0.25 | 后台扫描间隔（秒） |
| `MASK_UNLINK_ON_CLOSE` | `false` | 进程退出是否 unlink 段；产品/Compose 为 `0`（保留供恢复），测试/e2e 设 `1` 清理 |
| `GSB_UVICORN_PIDFILE` | `/run/gsb-uvicorn.pid` | 监督入口写 uvicorn PID 的位置 |
| `PORT`（仅 entrypoint） | 8000 | 监督循环内 uvicorn 监听端口 |

## 测试与自测

```bash
python -m pytest tests -q                 # 40 个单元/接口/恢复测试
python -m scripts.e2e_demo               # 真 uvicorn + HTTP 的既有端到端自测
python -m scripts.restart_recovery_demo  # 新增：真进程 SIGKILL/SIGTERM 重启恢复自测
```

- `tests/test_slots.py`（10）：状态机、领取一次、跨期限、满槽、迟到释放、
  错 token、abort、清零等。
- `tests/test_api.py`（13）：HTTP 全链路、尺寸/模式校验、慢读跨期限、
  满槽不跑模型、模型失败归还、过期回收、断开释放、空闲回收等。
- `tests/test_imaging_and_model.py`（6）：PNG 严格校验与模型确定性。
- `tests/test_recovery.py`（11，新增）：原结果号恢复、**原 token 跨重启
  读取与释放**、过期丢弃、载荷损坏丢弃、`reserved` 写入中断丢弃、
  头损坏丢弃、释放后不重现、held 占槽时空槽立即接单、旧版小尺寸段重建、
  以及 TestClient 双 app 重启下 `/api/recovery` + 原 token HTTP 释放。

`scripts/restart_recovery_demo.py` 的做法（全部真实进程，非 mock）：

1. 用仓库里的 `docker/entrypoint.sh` 监督循环拉起 uvicorn（固定前缀
   `gsbrec`、TTL 60 s、关闭空闲回收），等价于 Compose api 容器的 CMD；
2. 启动**真实的 `python -m app.reviewer`**（chunk 256、每块 180 ms），
   等 `claimed` 事件后读了若干块，对 uvicorn PID 发 **SIGKILL**，
   监督循环 1 s 后原位拉起新 API（IPC/`/dev/shm` 不变）；
3. 复核进程继续直读段字节至 4096 B，摘要 `OK`，并用**原 token** 释放
   （释放重试桥接重启窗口）；新 API 的恢复报告为 slot0 `recovered_held`
   且结果号一致，释放后 `free=2`；
4. 第二轮：上传两个结果占满两槽，直接改写 slot1 载荷一个字节制造损坏，
   对 uvicorn 发 **SIGTERM**（与 `scripts/restart_api.sh` 同机制）后重启；
5. 新 API 对账：完好结果在 `/api/results` 以**原 id** 列出，领取 200、
   整表读取摘要一致；损坏槽 `discarded/content_corrupt`，原结果领取
   410 `not_claimable`、查询 404；最终两槽皆空。

## 本次实测结果（交付环境，2026-12-01）

- `python -m pytest tests -q` → **40 passed**，运行后 `/dev/shm` 无残留段。
- `python -m scripts.e2e_demo` → **E2E: PASS**：慢读 4096/4096 B、摘要一致、
  读前已过期限（8 块、3.35 s）；两槽占满后第三次提交 429 `slots_full`，
  模型运行数 3→3 未增加；过期后 `free=2`、迟到领取 410；模型故障 500 且
  两槽 `free`。
- `python -m scripts.restart_recovery_demo` → **RESTART RECOVERY E2E: PASS（15/15）**。
  关键实测输出：
  - 复核进程：`[reviewer] f3463565 OK bytes=4096 defects=24 (64x64)`，
    `release released=True (attempt 1)`，退出码 0；
  - 崩溃重启后恢复报告：`slot0 recovered_held result=f3463565…`（digest 与发布一致）、
    `slot1 recovered_free`；复核释放后 `free_after_release=2`；
  - 损坏轮：`intact listed=True claim=200 digest_ok=True mask_ok=True`；
    `recovery intact=recovered_published`、`corrupt=discarded/content_corrupt`
    （detail：`payload sha256 does not match the record digest`）；
    `corrupt_claim=410:not_claimable`、`corrupt_lookup=404`、`free=2`。
- 静态核对：`node --check` 抽取的页面脚本通过；`bash -n scripts/restart_api.sh`、
  `sh -n docker/entrypoint.sh` 通过；`docker-compose.yml` 可被 YAML 解析；
  全部 Python 文件 `py_compile` 通过；真实 uvicorn 冒烟 `/health`、
  `/api/recovery`、`/`（200，含新控件）正常。

## 改动文件

- `app/slots.py`：段布局加 4096 B 校验记录头；原生 `/dev/shm`+mmap 段；
  每次迁移持久化；启动对账与 `recovery_report()`；`close(unlink=...)`。
- `app/main.py`：注入 wall clock / `unlink_on_close`；`/api/state` 带 `recovery`；
  新增 `GET /api/recovery`。
- `app/config.py`：新增 `MASK_UNLINK_ON_CLOSE` 与布尔解析。
- `app/reviewer.py`：释放带原 token 的重试循环与参数。
- `app/static/index.html`：恢复面板、丢弃原因、按结果号领取、每槽领取按钮、中文事件标签。
- `docker/entrypoint.sh`（新）：容器内 uvicorn 监督重启循环（保 IPC）。
- `scripts/restart_api.sh`（新）：Compose 内只重启 API 进程的助手（支持 `--kill`）。
- `scripts/restart_recovery_demo.py`（新）：真进程重启恢复自测。
- `docker-compose.yml` / `Dockerfile`：接入监督 CMD、新环境变量、复核释放重试参数。
- `tests/test_recovery.py`（新，11 测试）；`tests/test_api.py`、`scripts/e2e_demo.py`
  测试设置默认清理段。

## 已知限制 / 未完成项

- **恢复依赖同一 IPC 命名空间与 `/dev/shm` 段**（题目约定的边界）。容器重建、
  `docker compose restart`（重建命名空间）、宿主机重启后段不保留，此时以空槽启动；
  未实现跨命名空间的 JSON/卷日志兜底。若以后需要“容器重建也恢复”，可把记录
  复制到挂载卷（但掩膜字节仍需另行持久化或重算）。
- **单进程/单 worker 假设不变**：槽内锁是进程内 `threading.Lock`，且段名固定；
  `uvicorn --workers >1` 或多副本会竞争同名段。恢复解决的是“同一进程角色重启”，
  不是多实例协调；横向扩展需要独立协调层。
- **本交付沙箱没有 Docker 守护进程/CLI**，因此未实际执行 `docker compose up`
  与 `scripts/restart_api.sh` 的容器内路径；Compose/Dockerfile 仅做了 YAML/ shell
  语法与配置核对。等价机制已在宿主机用**同一个 `docker/entrypoint.sh` 脚本**、
  真实 uvicorn 子进程、真实复核进程和 SIGKILL/SIGTERM 完整验证（见上）。
  在有 Docker 的环境建议补跑：`docker compose up --build` → 提交/领取 →
  `scripts/restart_api.sh --kill` → 网页按原结果号验证。
- 复核进程自身若在任务中途退出并重启，其内存 `seen` 不保留，且 `held` 结果不在
  `/api/results` 列表中，不会自动续领；本次保证的是 **API 重启后原 claim/token
  仍有效、在跑的复核进程能读完并释放**，释放失败已有重试。
- 未做鉴权与 TLS；仅面向本机/受信网络演示。
- 前端 JS 仅通过 `node --check` 语法检查与接口级逻辑覆盖，未做浏览器自动化
  （页面交互逻辑与后端接口均由 pytest/自测脚本间接验证）。
