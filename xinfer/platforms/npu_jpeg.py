"""CANN DVPP V2 JPEG decoding and hardware VPC color conversion for Ascend NPUs.

CANN DVPP V2 exposes JPEGD through its ``vdec_*`` channel APIs and planar RGB conversion
through ``vpc_*``. ``NpuJpegDecoder`` implements the shared ``jpeg_decoder_for`` contract
(mirroring ``CudaJpegDecoder`` in ``platforms/cuda.py``), owning codec buffers, persistent
channels, and session lifetime behind the platform boundary.
"""

from __future__ import annotations

from collections import deque
import ctypes
import functools
import importlib
import io
from threading import Lock
import types
import warnings

import torch
import torch.nn.functional as F

_MEDIA_APIS = (
    "sys_init", "sys_exit", "dvpp_get_image_info", "dvpp_malloc", "dvpp_free",
    "vdec_create_chn", "vdec_destroy_chn", "vdec_set_jpegd_precision_mode", "vdec_start_recv_stream",
    "vdec_stop_recv_stream", "vdec_send_stream", "vdec_get_frame", "vdec_release_frame",
)


def load_npu_media():
    """Return Python ACL when it exposes the required media and runtime bindings."""
    try:
        acl = importlib.import_module("acl")
    except (ImportError, OSError):
        return None
    media = getattr(acl, "himpi", None)
    runtime = getattr(acl, "rt", None)
    if callable(getattr(runtime, "memcpy", None)) and all(
        callable(getattr(media, name, None)) for name in _MEDIA_APIS
    ):
        return acl
    return None


def npu_device_images_available() -> bool:
    """Whether the installed Python ACL exposes the required DVPP V2 bindings."""
    return load_npu_media() is not None


# CANN's hi_payload_type, hi_vdec_send_mode, hi_pixel_format and aclrtMemcpyKind.
_JPEG = 26
_SEND_FRAME = 1
_ALIGN_UP = 1
_SOURCE_FORMAT = 10000
_HOST_TO_DEVICE = 1
_DEVICE_TO_DEVICE = 3
_CHANNEL_EXISTS = 0xA0058004
_FORMAT_UNSUPPORTED = 0xA0058008
_RGB_PLANAR = 69  # HI_PIXEL_FORMAT_RGB_888_PLANAR (CHW uint8)
_VPC_APIS = ("vpc_sys_create_chn", "vpc_destroy_chn", "vpc_convert_color", "vpc_get_process_result")
_MAX_INFLIGHT = 2
_MAX_CHANNELS = 16
_POOL_ALIGN = 1 << 16  # 64 KiB minimum DVPP buffer pool granularity
_MAX_POOL_BYTES = 64 << 20  # 64 MiB per-decoder idle DVPP pool cap
_TIMEOUT_MS = 3000
_MEDIA_LOCK = Lock()
_MEDIA_USERS: dict[torch.device, int] = {}


def _check(status, operation):
    if status != 0:
        raise RuntimeError(f"CANN JPEGD {operation} failed (0x{status & 0xFFFFFFFF:08x})")


def _call(operation, *args):
    _check(operation(*args), operation.__name__)


@functools.lru_cache(maxsize=1)
def _nogil_vpc_wait():
    """Bind ``hi_mpi_vpc_get_process_result`` via ``ctypes.CDLL`` so VPC waits release the GIL."""
    try:
        lib = ctypes.CDLL("libacl_dvpp_mpi.so")
        fn = lib.hi_mpi_vpc_get_process_result
        fn.argtypes = (ctypes.c_int32, ctypes.c_uint32, ctypes.c_int32)
        fn.restype = ctypes.c_int32
        return fn
    except (OSError, AttributeError):
        return None


# hi_pixel_format: the chroma subsampling factors (height, width) and order.
_CHROMA = {
    1: (2, 2, False), 2: (2, 2, True),        # YUV/YVU420SP
    3: (1, 2, False), 4: (1, 2, True),        # YUV/YVU422SP
    5: (1, 1, False), 6: (1, 1, True),        # YUV/YVU444SP
    1000: (2, 1, False), 1001: (2, 1, True),  # YUV/YVU440SP
}


def _rgb(luma: torch.Tensor, chroma: torch.Tensor | None, pixel_format: int) -> torch.Tensor:
    """Unpack a cropped Y plane and interleaved chroma plane as CHW uint8 RGB."""
    if chroma is None:
        return luma.expand(3, -1, -1).contiguous()
    height, width = luma.shape
    step_h, step_w, vu_order = _CHROMA[pixel_format]
    chroma_h = (height + step_h - 1) // step_h
    chroma_w = (width + step_w - 1) // step_w
    uv = chroma[:chroma_h, :2 * chroma_w].reshape(chroma_h, chroma_w, 2).permute(2, 0, 1).float()
    if (step_h, step_w) != (1, 1):
        uv = F.interpolate(uv[None], size=(chroma_h * step_h, chroma_w * step_w),
                           mode="bilinear", align_corners=False)[0, :, :height, :width]
    u, v = uv[1 if vu_order else 0] - 128, uv[0 if vu_order else 1] - 128
    y = luma.float()
    rgb = torch.stack((y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u))
    return rgb.add_(0.5).floor_().clamp_(0, 255).to(torch.uint8)


class NpuJpegDecoder:
    """Batch JPEG decode with CANN DVPP V2 persistent VDEC channels and hardware VPC color conversion.

    Mirrors ``CudaJpegDecoder`` (``platforms/cuda.py``): decodes a request's camera wave concurrently on
    cached hardware VDEC channels, converts YUV planes directly to planar CHW uint8 RGB in DVPP VPC
    hardware (zero AI Core vector kernels on even dimensions; falls back to ``_rgb`` on odd dimensions or
    grayscale), copies asynchronously on the caller's NPU stream, and recycles DVPP buffers behind completion
    events so the caller never waits.
    """

    def __init__(self, device: torch.device):
        self.acl = load_npu_media()
        if self.acl is None:
            raise RuntimeError('DeviceImage inputs (image_preprocess_device "gpu") need CANN Python '
                               'ACL with DVPP V2 JPEGD on NPU')
        device = torch.device(device)
        if device.index is None:
            current_dev = getattr(getattr(torch, "npu", None), "current_device", None)
            device = torch.device(device.type, current_dev() if callable(current_dev) else 0)
        self.device = device
        self._lock = Lock()
        self._leased = False
        self._closed = False
        self._channels: dict[tuple[int, int], tuple[int, int]] = {}  # (w, h) -> (chn, stream_buf_size)
        self._vpc_channel: int | None = None
        self._vpc_probed = False
        self._free: dict[int, list[int]] = {}  # bucket_bytes -> reusable DVPP addresses
        self._free_bytes = 0
        self._copying: list[tuple[object, list[tuple[int, int]]]] = []  # (event, [(bucket, addr), ...])

    def __call__(self, jpegs):
        with self._lock:
            if self._closed:
                raise RuntimeError("CANN JPEGD decoder is closed")
            with torch.npu.device(self.device):
                if not self._leased:
                    with _MEDIA_LOCK:
                        users = _MEDIA_USERS.get(self.device, 0)
                        # Repeated sys_init/sys_exit cycles exhaust HDC descriptors on CANN 9.1.1.
                        if users == 0:
                            _call(self.acl.himpi.sys_init)
                        _MEDIA_USERS[self.device] = users + 1
                    self._leased = True
                return self._decode_batch([jpeg.contiguous() for jpeg in jpegs])

    def close(self) -> None:
        """Release channels, pooled DVPP buffers, and this decoder's shared DVPP lease."""
        with self._lock:
            self._closed = True
            if not self._leased:
                return
            self._leased = False
            first_error = None
            try:
                with torch.npu.device(self.device):
                    for event, bufs in self._copying:
                        try:
                            event.synchronize()
                        except Exception as exc:
                            if first_error is None:
                                first_error = exc
                        for _, addr in bufs:
                            self._free_raw_quiet(addr)
                    self._copying.clear()
                    for addrs in self._free.values():
                        for addr in addrs:
                            self._free_raw_quiet(addr)
                    self._free.clear()
                    self._free_bytes = 0
                    for key in list(self._channels):
                        self._drop_channel_quiet(key)
                    if self._vpc_channel is not None:
                        chn, self._vpc_channel = self._vpc_channel, None
                        try:
                            self.acl.himpi.vpc_destroy_chn(chn)
                        except Exception as exc:
                            if first_error is None:
                                first_error = exc
                    self._vpc_probed = False
            finally:
                with _MEDIA_LOCK:
                    users = _MEDIA_USERS[self.device] - 1
                    if users:
                        _MEDIA_USERS[self.device] = users
                    else:
                        del _MEDIA_USERS[self.device]
                        with torch.npu.device(self.device):
                            _call(self.acl.himpi.sys_exit)
            if first_error is not None:
                raise first_error

    def _decode_on_host(self, jpeg):
        # JPEGD only supports a subset of JPEG profiles and dimensions.
        import numpy as np
        from PIL import Image

        with Image.open(io.BytesIO(jpeg.numpy().tobytes())) as image:
            rgb = torch.from_numpy(np.array(image.convert("RGB")))
        warnings.warn("CANN JPEGD does not support this JPEG; decoded on the CPU before NPU resize", stacklevel=2)
        return rgb.permute(2, 0, 1).contiguous().to(self.device)

    @staticmethod
    def _bucket_size(nbytes: int) -> int:
        if nbytes <= (1 << 20):
            return max((nbytes + _POOL_ALIGN - 1) & ~(_POOL_ALIGN - 1), _POOL_ALIGN)
        step = max(_POOL_ALIGN, 1 << ((nbytes - 1).bit_length() - 3))
        return (nbytes + step - 1) & ~(step - 1)

    @staticmethod
    def _stream_buf_cap(width: int, height: int, size: int) -> int:
        floor_bytes = max(width * height * 2, _POOL_ALIGN)
        return floor_bytes if size <= floor_bytes else (1 << (size - 1).bit_length())

    def _reclaim_copying(self) -> None:
        still_copying = []
        for event, bufs in self._copying:
            if event.query():
                for bucket, addr in bufs:
                    self._return_buf(bucket, addr)
            else:
                still_copying.append((event, bufs))
        self._copying = still_copying

    def _alloc_buf(self, nbytes: int) -> tuple[int, int]:
        bucket = self._bucket_size(nbytes)
        pool = self._free.get(bucket)
        if pool:
            addr = pool.pop()
            self._free_bytes -= bucket
            if not pool:
                del self._free[bucket]
            return bucket, addr
        addr, status = self.acl.himpi.dvpp_malloc(self.device.index, bucket)
        _check(status, "dvpp_malloc")
        return bucket, addr

    def _return_buf(self, bucket: int, addr: int) -> None:
        if bucket > _MAX_POOL_BYTES:
            self._free_raw_quiet(addr)
            return
        while self._free_bytes + bucket > _MAX_POOL_BYTES and self._free:
            evict_bucket = next(iter(self._free))
            pool = self._free[evict_bucket]
            old_addr = pool.pop(0)
            self._free_bytes -= evict_bucket
            if not pool:
                del self._free[evict_bucket]
            self._free_raw_quiet(old_addr)
        self._free.setdefault(bucket, []).append(addr)
        self._free_bytes += bucket

    def _free_raw_quiet(self, addr: int) -> None:
        try:
            self.acl.himpi.dvpp_free(addr)
        except Exception:
            pass

    def _open_channel(self, attrs):
        for channel in range(256):
            status = self.acl.himpi.vdec_create_chn(channel, attrs)
            if status & 0xFFFFFFFF != _CHANNEL_EXISTS:
                _check(status, "vdec_create_chn")
                return channel
        raise RuntimeError("no CANN JPEGD channel is available")

    def _get_channel(self, key: tuple[int, int], min_size: int, inflight: dict) -> tuple[int, int]:
        entry = self._channels.pop(key, None)
        if entry is not None:
            if entry[1] >= min_size:
                self._channels[key] = entry
                return entry
            self._channels[key] = entry
            self._drop_channel_quiet(key)
        while len(self._channels) >= _MAX_CHANNELS:
            idle = next((k for k in self._channels if not inflight.get(k)), None)
            if idle is None:
                break
            self._drop_channel_quiet(idle)
        width, height = key
        stream_buf_size = self._stream_buf_cap(width, height, min_size)
        media = self.acl.himpi
        attrs = dict(type=_JPEG, mode=_SEND_FRAME, pic_width=width, pic_height=height,
                     stream_buf_size=stream_buf_size, frame_buf_size=0, frame_buf_cnt=0)
        channel = self._open_channel(attrs)
        try:
            # Keep an odd final row or column in a subsampled JPEG.
            _call(media.vdec_set_jpegd_precision_mode, channel, _ALIGN_UP)
            _call(media.vdec_start_recv_stream, channel)
        except Exception:
            try:
                media.vdec_destroy_chn(channel)
            except Exception:
                pass
            raise
        entry = (channel, stream_buf_size)
        self._channels[key] = entry
        return entry

    def _drop_channel_quiet(self, key: tuple[int, int]) -> None:
        entry = self._channels.pop(key, None)
        if entry is None:
            return
        channel = entry[0]
        media = self.acl.himpi
        try:
            media.vdec_stop_recv_stream(channel)
        except Exception:
            pass
        try:
            media.vdec_destroy_chn(channel)
        except Exception:
            pass
    def _ensure_vpc(self) -> int | None:
        if not self._vpc_probed:
            self._vpc_probed = True
            media = self.acl.himpi
            if all(callable(getattr(media, name, None)) for name in _VPC_APIS):
                channel, status = media.vpc_sys_create_chn({})
                if status == 0:
                    self._vpc_channel = channel
        return self._vpc_channel

    def _wait_vpc(self, vpc: int, task_id: int) -> int:
        wait_fn = self.acl.himpi.vpc_get_process_result
        if isinstance(wait_fn, types.BuiltinFunctionType):
            nogil = _nogil_vpc_wait()
            if nogil is not None:
                return int(nogil(int(vpc), int(task_id), _TIMEOUT_MS))
        return wait_fn(vpc, task_id, _TIMEOUT_MS)

    def _copy_d2d(self, dst: torch.Tensor, src_addr: int, nbytes: int, stream) -> bool:
        runtime = self.acl.rt
        memcpy_async = getattr(runtime, "memcpy_async", None)
        if callable(memcpy_async) and stream is not None:
            _call(memcpy_async, dst.data_ptr(), nbytes, src_addr, nbytes,
                  _DEVICE_TO_DEVICE, stream.npu_stream)
            return True
        _call(runtime.memcpy, dst.data_ptr(), nbytes, src_addr, nbytes, _DEVICE_TO_DEVICE)
        return False

    def _submit_or_convert_rgb(
        self,
        index: int,
        view,
        out_buf: tuple[int, int],
        out_size: int,
        height: int,
        width: int,
        stream,
        async_bufs: list[tuple[int, int]],
        vpc_pending: deque,
    ) -> torch.Tensor | None:
        out_bucket, output = out_buf
        fmt, addresses = view["pixel_format"], view["virt_addr"]
        height_stride, width_stride = view["height_stride"][0], view["width_stride"][0]
        luma_size = height_stride * width_stride
        if addresses[0] != output or height > height_stride or width > width_stride or luma_size > out_size:
            self._return_buf(out_bucket, output)
            raise RuntimeError("unexpected CANN JPEGD luma buffer layout")

        vpc = self._ensure_vpc()
        if vpc is not None and fmt in _CHROMA:
            ws_rgb = (width + 15) & ~15
            hs_rgb = (height + 1) & ~1
            rgb_bytes = 3 * ws_rgb * hs_rgb
            rgb_buf = self._alloc_buf(rgb_bytes)
            src_pic = dict(
                picture_width=width, picture_height=height,
                picture_width_stride=width_stride, picture_height_stride=height_stride,
                picture_buffer_size=out_size, picture_address=output, picture_format=fmt,
            )
            dst_pic = dict(
                picture_width=width, picture_height=height,
                picture_width_stride=ws_rgb, picture_height_stride=hs_rgb,
                picture_buffer_size=rgb_bytes, picture_address=rgb_buf[1], picture_format=_RGB_PLANAR,
            )
            task_id, status = self.acl.himpi.vpc_convert_color(vpc, src_pic, dst_pic, 0)
            if status == 0:
                vpc_pending.append(dict(
                    index=index, vpc=vpc, task_id=task_id, out_buf=out_buf, rgb_buf=rgb_buf,
                    rgb_bytes=rgb_bytes, height=height, width=width, hs_rgb=hs_rgb, ws_rgb=ws_rgb,
                ))
                return None
            # Odd dimensions or unsupported subsampling: recycle RGB scratch and fall back to _rgb().
            self._return_buf(*rgb_buf)

        chroma_meta = None
        if fmt != 0:  # non-grayscale: validate pixel format and chroma plane layout before D2D copy
            if fmt not in _CHROMA:
                self._return_buf(out_bucket, output)
                raise RuntimeError(f"unsupported CANN JPEGD pixel format {fmt}")
            step_h, step_w, _ = _CHROMA[fmt]
            chroma_height = (height + step_h - 1) // step_h
            chroma_width = 2 * ((width + step_w - 1) // step_w)
            chroma_stride = view["width_stride"][1]
            # JPEGD uses one contiguous output allocation. On 950DT the binding only fills the first address.
            start = addresses[1] - output if addresses[1] else luma_size
            end = start + chroma_height * chroma_stride
            if start < luma_size or chroma_width > chroma_stride or end > out_size:
                self._return_buf(out_bucket, output)
                raise RuntimeError("unexpected CANN JPEGD chroma buffer layout")
            chroma_meta = (start, end, chroma_height, chroma_stride)

        data = torch.empty(out_size, dtype=torch.uint8, device=self.device)
        try:
            if self._copy_d2d(data, output, out_size, stream):
                async_bufs.append(out_buf)
            else:
                self._return_buf(out_bucket, output)
        except Exception:
            self._free_raw_quiet(output)
            raise
        luma = data[:luma_size].view(height_stride, width_stride)[:height, :width]
        if chroma_meta is None:
            return _rgb(luma, None, fmt)
        start, end, chroma_height, chroma_stride = chroma_meta
        return _rgb(luma, data[start:end].view(chroma_height, chroma_stride), fmt)

    def _finish_vpc_job(self, job: dict, stream, async_bufs: list[tuple[int, int]]) -> torch.Tensor:
        out_buf, rgb_buf = job["out_buf"], job["rgb_buf"]
        wait_status = self._wait_vpc(job["vpc"], job["task_id"])
        if wait_status != 0:
            self._free_raw_quiet(rgb_buf[1])
            self._free_raw_quiet(out_buf[1])
            _check(wait_status, "vpc_get_process_result")
        # VPC finished reading YUV; return VDEC output buffer to pool immediately.
        self._return_buf(*out_buf)
        hs_rgb, ws_rgb = job["hs_rgb"], job["ws_rgb"]
        height, width = job["height"], job["width"]
        raw = torch.empty((3, hs_rgb, ws_rgb), dtype=torch.uint8, device=self.device)
        try:
            if self._copy_d2d(raw, rgb_buf[1], job["rgb_bytes"], stream):
                async_bufs.append(rgb_buf)
            else:
                self._return_buf(*rgb_buf)
        except Exception:
            self._free_raw_quiet(rgb_buf[1])
            raise
        return raw if (hs_rgb == height and ws_rgb == width) else raw[:, :height, :width].contiguous()

    def _decode_batch(self, jpegs):
        if not jpegs:
            return []
        self._reclaim_copying()
        stream = torch.npu.current_stream(self.device)
        media, runtime = self.acl.himpi, self.acl.rt
        results: list[torch.Tensor | None] = [None] * len(jpegs)
        inflight: dict[tuple[int, int], deque] = {}
        inflight_bytes: dict[tuple[int, int], int] = {}
        vpc_pending: deque[dict] = deque()
        async_bufs: list[tuple[int, int]] = []

        def drain_one(key: tuple[int, int]) -> None:
            item = inflight[key].popleft()
            inflight_bytes[key] -= item["size"]
            channel = self._channels[key][0]
            frame, _, _, status = media.vdec_get_frame(channel, _TIMEOUT_MS)
            if status != 0:
                self._drop_channel_quiet(key)
                self._free_raw_quiet(item["src_buf"][1])
                self._free_raw_quiet(item["out_buf"][1])
                _check(status, "vdec_get_frame")
            self._return_buf(*item["src_buf"])
            try:
                view = frame["v_frame"]
                if view["frame_flag"] != 0:
                    self._return_buf(*item["out_buf"])
                    raise RuntimeError(f"CANN JPEGD rejected an image (frame_flag={view['frame_flag']})")
                rgb = self._submit_or_convert_rgb(
                    item["index"], view, item["out_buf"], item["out_size"],
                    item["height"], item["width"], stream, async_bufs, vpc_pending,
                )
                if rgb is not None:
                    results[item["index"]] = rgb
            finally:
                _call(media.vdec_release_frame, channel, frame)

        try:
            for index, jpeg in enumerate(jpegs):
                if jpeg.device.type != "cpu" or jpeg.dtype != torch.uint8 or jpeg.ndim != 1 or not jpeg.numel():
                    raise ValueError("CANN JPEGD needs a nonempty one-dimensional CPU uint8 tensor")
                size = jpeg.numel()
                stream_desc = dict(end_of_frame=1, end_of_stream=0, need_display=1, pts=0,
                                   len=size, addr=jpeg.data_ptr())
                info, status = media.dvpp_get_image_info(_JPEG, stream_desc)
                if status & 0xFFFFFFFF == _FORMAT_UNSUPPORTED:
                    results[index] = self._decode_on_host(jpeg)
                    continue
                _check(status, "dvpp_get_image_info")
                width, height = info["width"], info["height"]
                if not (32 <= width <= 16384 and 32 <= height <= 16384):
                    results[index] = self._decode_on_host(jpeg)
                    continue
                key = (width, height)
                queue_k = inflight.setdefault(key, deque())
                existing = self._channels.get(key)
                if existing is not None and size > existing[1]:
                    while queue_k:
                        drain_one(key)
                    self._drop_channel_quiet(key)
                    existing = None
                cap = existing[1] if existing is not None else self._stream_buf_cap(width, height, size)
                # Pre-send per-channel FIFO flow control: drain oldest frame on THIS channel before overflowing.
                while queue_k and (len(queue_k) >= _MAX_INFLIGHT or inflight_bytes.get(key, 0) + size > cap):
                    drain_one(key)
                channel, _ = self._get_channel(key, size, inflight)
                src_buf = self._alloc_buf(size)
                out_size = info["img_buf_size"]
                out_buf = None
                try:
                    _call(runtime.memcpy, src_buf[1], size, jpeg.data_ptr(), size, _HOST_TO_DEVICE)
                    out_buf = self._alloc_buf(out_size)
                    stream_desc["addr"] = src_buf[1]
                    picture = dict(
                        width=width, height=height,
                        width_stride=info["width_stride"], height_stride=info["height_stride"],
                        pixel_format=_SOURCE_FORMAT, vir_addr=out_buf[1], buffer_size=out_size,
                    )
                    _call(media.vdec_send_stream, channel, stream_desc, picture, _TIMEOUT_MS)
                except Exception:
                    self._drop_channel_quiet(key)
                    self._free_raw_quiet(src_buf[1])
                    if out_buf is not None:
                        self._free_raw_quiet(out_buf[1])
                    raise
                queue_k.append(dict(
                    index=index, size=size, height=height, width=width,
                    out_size=out_size, src_buf=src_buf, out_buf=out_buf,
                ))
                inflight_bytes[key] = inflight_bytes.get(key, 0) + size

            for key, queue_k in list(inflight.items()):
                while queue_k:
                    drain_one(key)
            while vpc_pending:
                job = vpc_pending.popleft()
                results[job["index"]] = self._finish_vpc_job(job, stream, async_bufs)
        finally:
            for key, queue_k in list(inflight.items()):
                if queue_k:
                    self._drop_channel_quiet(key)
                    while queue_k:
                        abandoned = queue_k.popleft()
                        self._free_raw_quiet(abandoned["src_buf"][1])
                        self._free_raw_quiet(abandoned["out_buf"][1])
            while vpc_pending:
                abandoned_vpc = vpc_pending.popleft()
                try:
                    self._wait_vpc(abandoned_vpc["vpc"], abandoned_vpc["task_id"])
                except Exception:
                    pass
                self._free_raw_quiet(abandoned_vpc["rgb_buf"][1])
                self._free_raw_quiet(abandoned_vpc["out_buf"][1])
            if async_bufs:
                copied = torch.npu.Event()
                copied.record(stream)
                self._copying.append((copied, async_bufs))

        return results
