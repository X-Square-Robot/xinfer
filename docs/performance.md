# Performance

English | [简体中文](performance.zh-CN.md)

Single-accelerator measurements for WALL-OSS-1.0-Nano from `benchmarks/performance.py` using the production robot request format (three camera views per request). Single-request P50 and fleet-load figures come from separate runs.

<table>
  <thead>
    <tr>
      <th scope="col" rowspan="2">Model</th>
      <th scope="col" rowspan="2">Precision and stages</th>
      <th scope="col" rowspan="2">Accelerator</th>
      <th scope="col">Single-request latency</th>
      <th scope="col" colspan="3">Closed-loop fleet serving (FIFO)</th>
      <th scope="col">Real-time scheduler</th>
    </tr>
    <tr>
      <th scope="col">P50</th>
      <th scope="col">Capacity (robots)</th>
      <th scope="col">Server P50 / P95 at capacity</th>
      <th scope="col">Peak throughput</th>
      <th scope="col">Capacity · Server P50 / P95 · Peak</th>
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
      <td>15 · 102 / 124 ms · 87.5 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>MXFP8 vision and prefill</td>
      <td>RTX 5090</td>
      <td>15.1 ms</td>
      <td>25</td>
      <td>67 / 88 ms</td>
      <td>141.0 req/s</td>
      <td>28 · 116 / 146 ms · 153.2 req/s</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td><a href="https://github.com/X-Square-Robot/xinfer/pull/33">Ascend 950DT</a></td>
      <td>20.6 ms</td>
      <td>15</td>
      <td>129 / 163 ms</td>
      <td>83.9 req/s</td>
      <td>—</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>BF16</td>
      <td>Jetson AGX Thor</td>
      <td>TBD</td>
      <td colspan="4">TBD</td>
    </tr>
    <tr>
      <td>WALL-OSS-1.0-Nano</td>
      <td>NVFP4 vision and prefill</td>
      <td>RTX 5090</td>
      <td>TBD</td>
      <td colspan="4">TBD</td>
    </tr>
  </tbody>
</table>

Capacity and server P50 / P95 describe the same robot count. Peak throughput is the highest steady-state request completion rate across all tested robot counts and rounds. The **Real-time scheduler** column (`--scheduler realtime`, zero modifications to `xinfer/ops/`) reports exclusive RTX 5090 closed-loop 180 ms RTC results from `benchmarks/robot_load.py` (at matched 25 robots MXFP8 lowers Server P95 from `183` to `152 ms`; WALL-OSS-0.5 BF16 reaches `4 · 91 / 114 ms · 22.1 req/s` with `0.0%` deadline miss vs. FIFO `11.9%`); see the [real-time scheduler](realtime_scheduler.md) guide.

## Measurement protocol

- **Single-request P50** measures in-process latency from a serialized request to its response. It includes image decoding and resizing, model inference, and output processing.
- **Robots per accelerator**, **server P50 / P95**, and **peak throughput** report closed-loop serving load. See the [benchmark protocol](benchmark.md#performance-table) for the capacity rule and aggregation.

## RTX 5090

The two single-request P50s were measured on November 21, 2026 on one idle RTX 5090 with SM120 kernel revision `4a62de1`, PyTorch 2.10.0+cu130, and FlashAttention 2.8.3.post1. Camera views were decoded and resized on the GPU. The single-request input set contained 216 recorded requests with three camera JPEGs each.

The BF16 fleet figures are from the November 13 run on SM120 kernel revision `7336b0d`. The MXFP8 fleet figures are from the November 17 run on revision `f4cdb84`. Both used synthetic robot observations with real-time chunking. The [MXFP8 preset](models/wall_oss_1_0_nano_design.md#mxfp8) quantizes selected vision and prefill linear layers and keeps the action stage in BF16.

## Ascend 950DT

Public build artifacts and reproduction steps for this BF16 measurement are **TBD**. See the [Ascend guide](ascend950dt.md) for device setup and operator configuration. In-tree Ascend kernels are tracked in [PR #33](https://github.com/X-Square-Robot/xinfer/pull/33).
