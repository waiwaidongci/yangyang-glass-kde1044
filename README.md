# 玻璃吹管口径双峰巡查

小型传统机器学习后端。留出选择高斯 KDE 带宽、模态和公差质量。提供台账校验与导入、参数校验与同步计算、结果复核和 CSV 导出。完整业务口径见 [BUSINESS.md](BUSINESS.md)。

## 本地运行

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19347/api/health
curl -fsS http://127.0.0.1:19347/api/spec
```

API 默认监听 `127.0.0.1:19347`。接口文档在 `/api/docs`，机器可读规范在 `/api/openapi.json`。数据保存在 SQLite 具名卷中，`docker compose down` 后仍可使用。服务首次启动会装载模拟业务数据。

| 本地演示账号 | 口令 | 权限 |
|---|---|---|
| `analyst@demo.local` | `Demo-2611!` | 导入数据、运行计算、核对结果 |
| `admin@demo.local` | `Demo-2611!` | 分析员权限及结果复核 |
| `viewer@demo.local` | `Demo-2611!` | 查阅来源、已批准的结果并导出 CSV |

## API 工作流

1. `POST /api/auth/login` 接收带 `email`、`password` 的 JSON。后续业务请求通过 `Authorization: Bearer <access_token>` 鉴权。
2. `GET /api/spec` 查看 CSV 列、参数和结果口径。`GET /api/datasets` 查找演示台账，或用 `POST /api/datasets` 提交带 `name`、`csv` 的 JSON。
3. `POST /api/runs` 提交 `dataset_id`、`label` 和可选的 `settings`。响应包含运行 ID 及最终状态。`GET /api/runs/{id}` 返回业务指标、表格或失败原因。
4. 负责人调用 `POST /api/runs/{id}/review`，提交 `decision`（`approved` 或 `rejected`）和 `note`。批准后可通过 `GET /api/runs/{id}/export/{table_key}` 下载业务表。表名和字段从运行结果取得。
5. 跨批盲验使用 `POST /api/blind-scores` 提交 `run_id` 与另一批 `rows/records/csv`（也可传 `blind_dataset_id`）。服务用原运行入选带宽和拟合核中心计算平均对数密度，并按测件编号构建跨批场次等价图；与原运行 fit/holdout 场次连通时返回 `independent=false` 且不能签发。
6. 负责人调用 `POST /api/blind-scores/{id}/sign` 签发。晚到记录可通过 `POST /api/blind/records` 或 `POST /api/blind-scores/{id}/records` 补录；若形成到原运行场次的直接或传递连接，已签分数、签发时间和依据仍保留在 `signed_score`/`signed_basis`/`archive`，结果变为 `withdrawn` 并从交班移除。
7. `GET /api/handover`（等价路径包括 `/api/blind/handover`、`/api/blind-scores/handover`、`/api/handovers/current`）在 IMMEDIATE 事务中重新对账，只返回当前仍独立的已签盲验结果；`/api/handover/export` 下载对应 CSV。补录与签发由进程锁和 SQLite `BEGIN IMMEDIATE` 串行化。

## 代码与配置

- `backend/src/domain` 实现数据规范、模拟样本和业务算法。
- `backend/src/services` 与 `backend/src/models` 实现台账、计算、用户权限和复核记录。
- `backend/src/routes`、`schemas` 和 `controllers` 提供 FastAPI 接口与输入输出约束。
- `backend/migrations` 和 `backend/scripts` 提供 SQLite 初始化和可重复执行的演示数据装载。

可在 `.env` 中配置 `BACKEND_PORT`、`SEED_DEMO` 和 `JWT_SECRET`。演示账号、默认签名密钥及模拟台账用于本地验证。启用演示数据也可执行 `docker compose exec -T backend python -m scripts.seed_demo`。
