# velo-docker

把上游 `sf-stav/veloGB10` 的預編譯 release 重包成 Docker image，推送到 GHCR。首版只支援單機，不支援 TP。

## 用法

```bash
docker run -d --name velo --gpus all -p 9000:9000 \
  -v ~/models:/models:ro \
  ghcr.io/<owner>/velo-docker:latest \
  --server --model-dir /models/<model> --port 9000 --max-batch 1
```

說明：

- image 內是上游 tarball 原樣解包，`WORKDIR /opt/velogb10`，`ENTRYPOINT ["./gb10_inference"]`，直接把 server 參數接在後面
- 模型不進 image，用 `-v` 掛載
- 一定要加 `--gpus all`，`libcuda.so.1` 由 host driver 提供
- `--runtime nvidia` 只選 runtime，沒有 device request 就不會注入 driver libs，容器會噴 `libcuda.so.1: cannot open shared object file`。Compose 用 `gpus: all`，不要用舊寫法 `runtime: nvidia`
- 測 GPU 要覆蓋 entrypoint：`docker run --rm --gpus all --entrypoint nvidia-smi <image>`。直接接 `nvidia-smi` 會被當成 `gb10_inference` 的參數
- 只開 `9000`，TP 的 `29500` 首版不支援
- `--kv-cache q4k` 從 v0.7.9 起已在上游，v0.8.1 一樣支援；q8 是預設。容器內不要用 `--update`，image 也沒有 `curl`；開機版號檢查用 `--no-update-check` 關掉
- 自訂 chat template 用 `--chat-template <path>`，不用再覆寫 HF cache 裡的 blob
- `--model-dir` 用 HF repo id 時必須寫成 `--model-dir <id>` 兩個參數，`--model-dir=<id>` 不會觸發解析。`--hf-cache` 要指到含 `models--*` 的 `hub` 目錄
- `--gpu-wait=hybrid` 從 v0.8.0 起已覆蓋 EXL3 的 stream wait，v0.8.1 補完剩下的三個點；`velogb10_gpu_wait_hybrid_waits_total` 應該大於 0

## 目前 profile（v0.8.1）

`docker-compose.yml` 跑的是 Qwen3.8-Flash-Next EXL3 3.05、8 lanes x 1M、共用 15 GB KV pool：

| 設定 | 值 | 原因 |
|---|---|---|
| `--kv-pool` | `lazy` | `full` 會把 8 x 1M 全部映射，開不起來 |
| `--kv-pool-gb` | 13 | q4k 約 11.6 KB/token；1M 佔 11.65 GB，idle lane 只留約 60 MB floor |
| `--fit-floor-gb` | 5 | 不能低於 `--mem-watchdog-gb` 的預設 5 |
| `--max-seq-len` | 1048571 | 262144 x YaRN 4，必須跟 `--rope-yarn-factor=4.0` 成對 |
| `--prefix-pool-gb` | 0 | 跨 lane 的 prompt 還原交給 kv-spill，省 4 GiB |
| `--prefix-ckpt-mem-gb` | 0 | 同上，省 2 GiB |
| `--kv-spill` | `/spill` | 掛 `./velo-spill`，不是寫進 container layer |
| `--lane-reserve` | 20 | 正常結束後保留 lane 20s，同一個對話回來直接命中 prefix |
| `--next-turn-prefill` | `on` | 閒置時先把回覆按下一輪格式 prefill 進 lane；會自動開 `--turn-resume`，每 lane 多一份 recurrent state |
| `--copy-span-lanes` | `on` | 2–4 個請求忙碌時，複製型請求自己跑 copy 輪；不佔裝置記憶體，greedy 不變 |
| `--copy-span-prefill` | `on` | 複製段落用 chunked prefill 驗證，near-tie 輸出可能不同；複製的文字本身不變 |

`velo-spill/` 已加進 `.gitignore`。容器是 root，snapshot 檔會是 root 擁有；換模型或換 `--kv-cache` 格式時先清空再開。

## 驗證

```bash
curl -s localhost:8888/metrics | grep -E 'velogb10_kv_vmm_(mode|fallback|pool_bytes|mapped_bytes|evictions_total|length_ends_total)'
curl -s localhost:8888/metrics | grep -E 'velogb10_kv_positions_(used|capacity)|velogb10_max_batch'
curl -s localhost:8888/metrics | grep -E 'velogb10_kv_spill|velogb10_prefix_pool|velogb10_lane_reserve_waiting'
curl -s localhost:8888/metrics | grep -E 'velogb10_copy_span_lanes_state|velogb10_copy_span_prefill_fallback|velogb10_turn_resume|velogb10_next_turn'
```

- `velogb10_kv_vmm_mode` 必須是 `lazy`，`velogb10_kv_vmm_fallback` 必須是 0。fallback 代表 pool 沒生效，8 條 1M 會退回固定配置
- `velogb10_kv_vmm_pool_bytes` = 13000000000，`velogb10_kv_positions_capacity` = 8 x 1048571 = 8388568
- `velogb10_lane_reserve_waiting` 長期大於 0 代表 20s 留太久或 lane 不夠
- `velogb10_copy_span_lanes_state` 必須是 `1`；`2`（copy arm 沒開）、`3`（`--lane-order fcfs`）、`4`（`--max-batch 1`）、`5`（非 EXL3 server）都是 asked 但跑不起來，boot 行會寫原因
- `velogb10_copy_span_prefill_fallback_total{reason="priced_out"}` 一直增加是正常，代表定價判斷它不划算
- `--next-turn-prefill` 的 recurrent state 沒空間時，boot 行會寫一行原因並自動關閉，不會拒絕啟動

## tag

- `v0.8.x`：對應上游 release tag，目前 compose 釘在 `v0.8.1`
- `latest`：上游最新版
- `v0.7.8-q4k`：舊的自建 q4k image，v0.7.9 起已由上游取代，只留作 rollback

## CI

`.github/workflows/sync-and-push.yml` 每天 UTC 02:00 查上游最新版，GHCR 已有就跳過，沒有就下載、驗 SHA、建 `linux/arm64`、推送。舊版回補用 Actions 頁的 Run workflow 手填 `version`。

## 本地建置

```bash
scripts/fetch-velo.sh v0.8.1 ./.fetch
rm -rf ./velogb10 && mv ./.fetch/velogb10 ./velogb10
docker build -t velo-docker:v0.8.1 .
docker run --rm --gpus all velo-docker:v0.8.1 --help | head -20
```

## 容量

v0.7.5+ 的 EMB1 tarball 把 kernels 嵌進 binary，沒有外部 PTX，binary 會比舊版大；v0.8.1 的 binary 是 507MB，壓縮後 tarball 103MB（v0.7.9 是 420MB / 81MB）。v0.7.4 以前是 binary 約 30MB 加 PTX 約 60MB。CUDA runtime 依賴約 900MB，其中 `libcublasLt` 一個就佔 600MB。這是正確執行的下限，砍不掉。base 沒用整套 `nvidia/cuda:runtime`，只拷 `cudart`、`cublas`、`cublasLt`、`curand`、`nvrtc`，省下約 1GB 用不到的 `cufft`、`cusolver`、`cusparse`。
