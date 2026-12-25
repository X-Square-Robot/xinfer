# Performance

English | [简体中文](performance.zh-CN.md)

Single-accelerator measurements from `benchmarks/performance.py` using the production robot request format (three camera views per request). Single-request P50 and fleet-load figures come from separate runs.

<table>
  <thead>
    <tr>
      <th scope="col" rowspan="2">Model</th>
      <th scope="col" rowspan="2">Precision and stages</th>
      <th scope="col" rowspan="2">Accelerator</th>
      <th scope="col">Single-request latency</th>
      <th scope="col" colspan="3">Closed-loop fleet serving</th>
    </tr>
    <tr>
      <th scope="col">P50</th>
      <th scope="col">Capacity (robots)</th>
      <th scope="col">Server P50 / P95 at capacity</th>
      <th scope="col">Peak throughput</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>RTX 5090</td>
      <td>20.1 ms</td>
      <td>14</td>
      <td>85 / 107 ms</td>
      <td>81.3 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>MXFP8 vision and prefill</td>
      <td>RTX 5090</td>
      <td>15.1 ms</td>
      <td>25</td>
      <td>67 / 88 ms</td>
      <td>141.0 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Ascend 950DT</td>
      <td>23.7 ms</td>
      <td>14</td>
      <td>85 / 138 ms</td>
      <td>79.8 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>MXFP8 (1×128) vision and prefill</td>
      <td>Ascend 950DT</td>
      <td>21.0 ms</td>
      <td>17</td>
      <td>79 / 119 ms</td>
      <td>95.7 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>Calibrated Per-Tensor Static HiFP8 (all linear stages + Cube Attn)</td>
      <td>Ascend 950DT</td>
      <td>18.0 ms</td>
      <td>20</td>
      <td>66 / 129 ms</td>
      <td>111.9 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>BF16</td>
      <td>Ascend 950DT</td>
      <td>45.2 ms</td>
      <td>6</td>
      <td>154 / 166 ms</td>
      <td>33.4 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>MXFP8 (1×128) vision and prefill</td>
      <td>Ascend 950DT</td>
      <td>32.4 ms</td>
      <td>9</td>
      <td>92 / 131 ms</td>
      <td>50.0 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-0.5</td>
      <td>Calibrated Per-Tensor Static HiFP8 (all linear stages)</td>
      <td>Ascend 950DT</td>
      <td>30.4 ms</td>
      <td>10</td>
      <td>85 / 111 ms</td>
      <td>58.6 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Jetson AGX Thor</td>
      <td>TBD</td>
      <td colspan="3">TBD</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>NVFP4 vision and prefill</td>
      <td>RTX 5090</td>
      <td>TBD</td>
      <td colspan="3">TBD</td>
    </tr>
  </tbody>
</table>

Capacity and server P50 / P95 describe the same robot count. Peak throughput is the highest steady-state request completion rate across all tested robot counts and rounds.

## Measurement protocol

- **Single-request P50** measures in-process latency from a serialized request to its response. It includes image decoding and resizing, model inference, and output processing.
- **Robots per accelerator**, **server P50 / P95**, and **peak throughput** report closed-loop serving load. See the [benchmark protocol](benchmark.md#performance-table) for the capacity rule and aggregation.

## RTX 5090

The two single-request P50s were measured on November 21, 2026 on one idle RTX 5090 with SM120 kernel revision `4a62de1`, PyTorch 2.10.0+cu130, and FlashAttention 2.8.3.post1. Camera views were decoded and resized on the GPU. The single-request input set contained 216 recorded requests with three camera JPEGs each.

The BF16 fleet figures are from the November 13 run on SM120 kernel revision `7336b0d`. The MXFP8 fleet figures are from the November 17 run on revision `f4cdb84`. Both used synthetic robot observations with real-time chunking. The [MXFP8 preset](models/wall_oss_1_0_nano_design.md#mxfp8) quantizes selected vision and prefill linear layers and keeps the action stage in BF16.

## Ascend 950DT

Measured on Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, PyTorch 2.10.0 with TorchNPU and `xinfer_kernels_ascend.so`) with the recipes under [examples/ascend/](../examples/ascend/) and Calibrated Per-Tensor Static HiFP8 checkpoints (`tools/quantize_hifp8.py`: 1D MSE weight scales, tapered-headroom balanced Output-MSE static activation scales, and gated algebraic SwiGLU balancing). Single-request P50 figures in the table use NPU DVPP decoding and resizing (`image_preprocess_device="gpu"`) over all 216 recorded requests for WALL-OSS-1.0-Nano (`18.0 ms` HiFP8 / `18.4 ms` MXFP8 / `21.1 ms` BF16 on the default 50-run subset inside `benchmarks/performance.py`) and 50 runs of `flow` + `rtc` for WALL-OSS-0.5 (`H=16, M_vit=2112, P=768`; `29.5 ms` HiFP8 / `33.1 ms` MXFP8 / `44.8 ms` BF16 inside `benchmarks/performance.py`). With CPU image preprocessing (`image_preprocess_device="cpu"`), single-request P50 is 38.4 ms (BF16), 37.5 ms (MXFP8), and 35.8 ms (HiFP8) for WALL-OSS-1.0-Nano, and 46.6 ms (BF16), 34.2 ms (MXFP8), and 32.8 ms (HiFP8) for WALL-OSS-0.5. Closed-loop capacity runs use DVPP image preprocessing (`"image_preprocess_device":"gpu"`, matching `examples/ascend/*.env`) and synthetic RTC observations over 8 rounds of 80 requests per robot (first 20 excluded); WALL-OSS-0.5 BF16 reports linear zero-underflow serving capacity, whereas optimized MXFP8 reaches a bounded 1.5× knee at 9 robots (50.0 req/s) and Calibrated Per-Tensor Static HiFP8 reaches a bounded 1.5× knee at 10 robots, sustains zero underflow through 11 robots, and peaks at 58.6 req/s. See the [Ascend guide](ascend950dt.md), [HiFP8 guide](hifp8.md), and [Ascend 950DT HiFP8 report](ascend950dt_hifp8_report.md) for build, recipe, and `msprof` details.

## Unified Real-Time Scheduler

`xinfer-serve` defaults to the unified DAG-RTOS scheduler (`--scheduler realtime`) backed by 10 live-calibrated pure Schema v2 JSON profiles under `xinfer/profiles/scheduler/`, while `--scheduler fifo` executes through the exact same `DispatchKernel`. See the [real-time scheduler guide](realtime_scheduler.md) for full FIFO vs DAG-RTOS latency, mixed-criticality, bursty overload, CPU overhead, and hardware `ScheduleTrace` alignment benchmarks across RTX 5090 (`sm120`) and Ascend 950DT (`bf16`, `mxfp8`, and Calibrated Per-Tensor Static HiFP8).
