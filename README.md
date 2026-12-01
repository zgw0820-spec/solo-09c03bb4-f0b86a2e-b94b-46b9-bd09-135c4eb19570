# 灰度缺陷检测 · 共享内存两槽交接演示

固定尺寸的 8 位灰度 PNG 从网页提交，FastAPI 接单，NumPy 跑一个**固定权重**的
检测模型产出缺陷掩膜；掩膜写入两个共享内存槽，由本机复核进程领取后读取。

## 需求对照

| 需求 | 实现 |
| --- | --- |
| 网页提交固定尺寸灰度图 | `GET /` 演示页；`POST /api/inspect` 只接受 64×64、mode `L` 的 PNG |
| FastAPI 接单 | `app/main.py` |
| NumPy 固定权重模型 | `app/model.py`，3×3 高通卷积 + 固定阈值，无训练/无持久化 |
| 两个共享内存槽 | `app/slots.py`，启动时创建容量 2 的命名段 |
| 本机复核进程 | `app/reviewer.py`，轮询结果 → 领取 → 慢读 → 校验摘要 → 释放 |
| 网页按结果号试读、可放慢 | `GET /api/results/{id}/stream?token=..&chunk_size=..&delay_ms=..` |
| 发布后限期内只能领一次 | `published` 状态 + `expires_at`；二次领取 409 |
| 过期未领则腾出槽位 | 每次状态变更与后台 sweeper 惰性回收 |
| 已领掩膜跨期限仍原样读完 | `held` 状态不受 `expires_at` 约束，摘要可校验字节完全一致 |
| 读完或断开即释放 | 流式响应的 `finally` 中 `release`，断开也会走到 |
| 迟到释放不影响新结果 | 释放需同时匹配 `result_id` 与 `claim_token`，否则 no-op |
| 慢读有空槽继续接单、满槽重试且不跑模型 | 先 `reserve()` 再推理；无空槽返回 429 `slots_full`，模型不执行 |
| 模型出错归还槽位 | 异常时 `abort()`，槽位回到 free |
| Docker Compose 启动网页 + 复核进程 | `docker-compose.yml`（api + reviewer 共享 IPC 命名空间） |

## 槽位状态机

```
free --reserve--> reserved --commit--> published --claim--> held
  ^                  |                    |                   |
  |                abort          过期未领回收            release
  +------------------+--------------------+-------------------+
```

- **reserve 先行**：满槽时在推理之前就返回 429，保证“满槽不跑模型”。
- **published**：只能领一次，且必须在 `expires_at` 前；过期由惰性回收或 sweeper 清空并写零。
- **held**：跨过发布期限仍然可读；只在读完/断开/显式释放时归还。
- **迟到释放**：用 `claim_token` 做代际校验，旧 token 的释放是空操作。
- **兜底**：`held` 若长时间无任何读取（默认 120 s，可关），视为读者已死并回收，
  避免进程崩溃永久占槽；每次读取都会刷新该计时，正常慢读不会被误杀。

## 运行

### Docker Compose

```bash
docker compose up --build
# 网页： http://localhost:8000/
```

`api` 与 `reviewer` 通过 `ipc: shareable` / `ipc: service:api` 共享 IPC 命名空间，
因此复核进程能看到 `/dev/shm/gsbmask-0` 与 `gsbmask-1`。

### 本机直接跑

```bash
pip install -r requirements.txt
MASK_TTL_SECONDS=8 MASK_SHM_PREFIX=gsbdemo uvicorn app.main:app --port 8000
# 另开终端：
MASK_SHM_PREFIX=gsbdemo python -m app.reviewer --base-url http://127.0.0.1:8000 \
    --chunk 512 --delay-ms 200
```

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/inspect` | 上传 PNG，返回 `result_id` / `slot` / `digest` / `stats` |
| GET | `/api/results` | 当前可领取的结果 |
| GET | `/api/results/{id}` | 单个结果状态 |
| POST | `/api/results/{id}/claim` | 领取一次，返回 `claim_token` 与段名 |
| GET | `/api/results/{id}/stream` | 按块慢读（`chunk_size`、`delay_ms`） |
| GET | `/api/results/{id}/mask` | 整张读取（仍算一次领取） |
| POST | `/api/results/{id}/release` | 释放，body：`{"claim_token": "..."}` |
| GET | `/api/state` | 槽位状态、事件、模型运行次数 |

错误码：`invalid_image`(400)、`payload_too_large`(413)、`slots_full`(429)、
`model_failed`(500)、`already_claimed`/`claim_not_held`(409)、`not_claimable`(410)。

## 配置

| 环境变量 | 默认 | 含义 |
| --- | --- | --- |
| `MASK_WIDTH` / `MASK_HEIGHT` | 64 / 64 | 固定尺寸 |
| `MASK_TTL_SECONDS` | 10 | 发布后领取期限 |
| `MASK_SLOT_CAPACITY` | 2 | 槽位数量 |
| `MASK_SHM_PREFIX` | 随机 | 共享内存段前缀（API 与复核进程须一致） |
| `CLAIM_IDLE_TIMEOUT_SECONDS` | 120 | 已领但无读取的回收时限，`none` 关闭 |
| `MAX_UPLOAD_BYTES` | 1 MiB | 上传上限 |

## 测试

```bash
python -m pytest tests -q          # 29 个单元/接口测试
python -m scripts.e2e_demo         # 真 uvicorn + HTTP 的端到端自测
```

`tests/test_api.py` 覆盖：发布→领取→流式读取、尺寸/模式校验、跨期限慢读、
满槽 429 且模型未运行、模型失败归还槽位、过期回收、迟到释放不影响新结果、
断开连接释放、错误 token、空闲已领回收。

## 已知限制 / 未完成项

- 领取状态保存在 **API 进程内存**（`SlotManager`）；API 重启后已发布结果丢失，
  但共享内存段会重新初始化为空槽，不会留下脏数据。
- 单进程假设：槽位锁是进程内 `threading.Lock`，多 worker（`uvicorn --workers >1`）
  会各自创建同名段而互相冲突，当前只支持单 worker；横向扩展需要独立的协调层。
- 复核进程的失败重试：`--max-results` 只用于演示/测试；生产需外部监督
  （`restart: unless-stopped` 只在进程退出时生效）。
- 未做鉴权与 TLS；仅面向本机/受信网络的演示。
- 没有前端端到端自动化测试（页面 JS 只做了语法检查），仅通过接口测试覆盖逻辑。
