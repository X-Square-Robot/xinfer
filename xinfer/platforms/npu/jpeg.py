"""CANN DVPP V2 JPEG decoding and hardware VPC color conversion for Ascend NPUs.

CANN DVPP V2 exposes JPEGD through its ``vdec_*`` channel APIs and planar RGB conversion
through ``vpc_*``. ``NpuJpegDecoder`` implements the shared ``jpeg_decoder_for`` contract
(mirroring ``CudaJpegDecoder`` in ``platforms/cuda/jpeg.py``), owning codec buffers, persistent
channels, and session lifetime behind the platform boundary.
"""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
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

    Decode camera views on cached VDEC channels. The host waits for frame and VPC completion.
    Only the final device copy is asynchronous. An event protects its source until the caller's
    current stream has consumed it. Unsupported color conversions fall back to _rgb().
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
        # Keep submitted work reachable across failures, including a failed teardown.
        self._inflight: dict[tuple[int, int], deque] = {}
        self._vpc_pending: deque[dict] = deque()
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

    def _close_vpc(self) -> None:
        if self._vpc_channel is not None:
            _call(self.acl.himpi.vpc_destroy_chn, self._vpc_channel)
            self._vpc_channel = None
            self._vpc_probed = False
        # A timed-out wait does not cancel a VPC task. Only a successful channel
        # teardown lets us discard outstanding jobs without their completion result.
        while self._vpc_pending:
            job = self._vpc_pending.popleft()
            self._return_buf(*job["rgb_buf"])
            self._return_buf(*job["out_buf"])

    def _discard_unfinished(self) -> None:
        """Recover a failed batch before reusing its channels or releasing the DVPP lease."""
        if self._vpc_pending:
            self._close_vpc()
        for key, queue in self._inflight.items():
            if queue:
                self._drop_channel(key)
                while queue:
                    item = queue.popleft()
                    self._return_buf(*item["src_buf"])
                    self._return_buf(*item["out_buf"])
        self._inflight.clear()

    def close(self) -> None:
        """Release resources once. Failed synchronization or teardown can be retried by close()."""
        with self._lock:
            self._closed = True
            if not self._leased:
                return
            with torch.npu.device(self.device):
                self._discard_unfinished()
                self._close_vpc()
                for key in list(self._channels):
                    self._drop_channel(key)
                while self._copying:
                    event, bufs = self._copying[-1]
                    event.synchronize()
                    self._copying.pop()
                    for buf in bufs:
                        self._return_buf(*buf)
                for addrs in self._free.values():
                    while addrs:
                        _call(self.acl.himpi.dvpp_free, addrs[-1])
                        addrs.pop()
                self._free.clear()
                self._free_bytes = 0
                self._leased = False
                with _MEDIA_LOCK:
                    users = _MEDIA_USERS[self.device] - 1
                    if users:
                        _MEDIA_USERS[self.device] = users
                    else:
                        del _MEDIA_USERS[self.device]
                        _call(self.acl.himpi.sys_exit)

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
        # Query before moving anything so an exception cannot put a buffer in both lists.
        done = [event.query() for event, _ in self._copying]
        previous = self._copying
        self._copying = [entry for entry, ready in zip(previous, done) if not ready]
        for (_, bufs), ready in zip(previous, done):
            if ready:
                for buf in bufs:
                    self._return_buf(*buf)

    def _track_copies(self, stream, bufs) -> None:
        try:
            copied = torch.npu.Event()
            copied.record(stream)
        except Exception:
            # The stream itself can be queried/synchronized if recording failed.
            self._copying.append((stream, bufs))
            stream.synchronize()
            self._copying.pop()
            for buf in bufs:
                self._return_buf(*buf)
            raise
        self._copying.append((copied, bufs))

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

    def _get_channel(self, key: tuple[int, int], min_size: int, drain_one) -> tuple[int, int]:
        if key in self._channels:
            entry = self._channels.pop(key)
            self._channels[key] = entry
            return entry
        if len(self._channels) >= _MAX_CHANNELS:
            # Prefer an idle channel. If every resolution is active, drain the
            # oldest one before opening its replacement, even within one batch.
            victim = next((k for k in self._channels if not self._inflight.get(k)), next(iter(self._channels)))
            while self._inflight.get(victim):
                drain_one(victim)
            self._drop_channel(victim)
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

    def _drop_channel(self, key: tuple[int, int]) -> None:
        channel = self._channels[key][0]
        media = self.acl.himpi
        # A retry may find an already stopped channel. Destruction must succeed
        # before the caller releases any frame still owned by VDEC.
        media.vdec_stop_recv_stream(channel)
        _call(media.vdec_destroy_chn, channel)
        del self._channels[key]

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
        frame_buffers: ExitStack,
    ) -> torch.Tensor | None:
        output = out_buf[1]
        fmt, addresses = view["pixel_format"], view["virt_addr"]
        height_stride, width_stride = view["height_stride"][0], view["width_stride"][0]
        luma_size = height_stride * width_stride
        if addresses[0] != output or height > height_stride or width > width_stride or luma_size > out_size:
            raise RuntimeError("unexpected CANN JPEGD luma buffer layout")

        vpc = self._ensure_vpc()
        if vpc is not None and fmt in _CHROMA:
            ws_rgb = (width + 15) & ~15
            hs_rgb = (height + 1) & ~1
            rgb_bytes = 3 * ws_rgb * hs_rgb
            with ExitStack() as scratch:
                rgb_buf = self._alloc_buf(rgb_bytes)
                scratch.callback(self._return_buf, *rgb_buf)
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
                    self._vpc_pending.append(dict(
                        index=index, vpc=vpc, task_id=task_id, out_buf=out_buf, rgb_buf=rgb_buf,
                        rgb_bytes=rgb_bytes, height=height, width=width, hs_rgb=hs_rgb, ws_rgb=ws_rgb,
                    ))
                    scratch.pop_all()
                    frame_buffers.pop_all()
                    return None
                # Unsupported conversion. Return scratch and convert the original image below.

        chroma_meta = None
        if fmt != 0:  # non-grayscale: validate pixel format and chroma plane layout before D2D copy
            if fmt not in _CHROMA:
                raise RuntimeError(f"unsupported CANN JPEGD pixel format {fmt}")
            step_h, step_w, _ = _CHROMA[fmt]
            chroma_height = (height + step_h - 1) // step_h
            chroma_width = 2 * ((width + step_w - 1) // step_w)
            chroma_stride = view["width_stride"][1]
            # JPEGD uses one contiguous output allocation. On 950DT the binding only fills the first address.
            start = addresses[1] - output if addresses[1] else luma_size
            end = start + chroma_height * chroma_stride
            if start < luma_size or chroma_width > chroma_stride or end > out_size:
                raise RuntimeError("unexpected CANN JPEGD chroma buffer layout")
            chroma_meta = (start, end, chroma_height, chroma_stride)

        data = torch.empty(out_size, dtype=torch.uint8, device=self.device)
        if self._copy_d2d(data, output, out_size, stream):
            async_bufs.append(out_buf)
            frame_buffers.pop_all()
        luma = data[:luma_size].view(height_stride, width_stride)[:height, :width]
        if chroma_meta is None:
            return _rgb(luma, None, fmt)
        start, end, chroma_height, chroma_stride = chroma_meta
        return _rgb(luma, data[start:end].view(chroma_height, chroma_stride), fmt)

    def _finish_vpc_job(self, job: dict, stream, async_bufs: list[tuple[int, int]]) -> torch.Tensor:
        _check(self._wait_vpc(job["vpc"], job["task_id"]), "vpc_get_process_result")
        # Leave the job queued on any wait failure. After success its RGB buffer
        # belongs to this scope until the copy takes ownership.
        self._vpc_pending.popleft()
        with ExitStack() as buffers:
            rgb_buf = job["rgb_buf"]
            buffers.callback(self._return_buf, *rgb_buf)
            self._return_buf(*job["out_buf"])
            hs_rgb, ws_rgb = job["hs_rgb"], job["ws_rgb"]
            height, width = job["height"], job["width"]
            raw = torch.empty((3, hs_rgb, ws_rgb), dtype=torch.uint8, device=self.device)
            if self._copy_d2d(raw, rgb_buf[1], job["rgb_bytes"], stream):
                async_bufs.append(rgb_buf)
                buffers.pop_all()
        return raw if (hs_rgb == height and ws_rgb == width) else raw[:, :height, :width].contiguous()

    def _decode_batch(self, jpegs):
        if not jpegs:
            return []
        self._discard_unfinished()
        self._reclaim_copying()
        stream = torch.npu.current_stream(self.device)
        media, runtime = self.acl.himpi, self.acl.rt
        results: list[torch.Tensor | None] = [None] * len(jpegs)
        inflight = self._inflight
        inflight_bytes: dict[tuple[int, int], int] = {}
        async_bufs: list[tuple[int, int]] = []

        def drain_one(key: tuple[int, int]) -> None:
            channel = self._channels[key][0]
            frame, _, _, status = media.vdec_get_frame(channel, _TIMEOUT_MS)
            _check(status, "vdec_get_frame")
            item = inflight[key].popleft()
            inflight_bytes[key] -= item["size"]
            with ExitStack() as buffers:
                buffers.callback(self._return_buf, *item["out_buf"])
                try:
                    self._return_buf(*item["src_buf"])
                    view = frame["v_frame"]
                    if view["frame_flag"] != 0:
                        raise RuntimeError(f"CANN JPEGD rejected an image (frame_flag={view['frame_flag']})")
                    rgb = self._submit_or_convert_rgb(
                        item["index"], view, item["out_buf"], item["out_size"],
                        item["height"], item["width"], stream, async_bufs, buffers,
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
                    self._drop_channel(key)
                    existing = None
                cap = existing[1] if existing is not None else self._stream_buf_cap(width, height, size)
                # Pre-send per-channel FIFO flow control: drain oldest frame on THIS channel before overflowing.
                while queue_k and (len(queue_k) >= _MAX_INFLIGHT or inflight_bytes.get(key, 0) + size > cap):
                    drain_one(key)
                channel, _ = self._get_channel(key, size, drain_one)
                with ExitStack() as buffers:
                    src_buf = self._alloc_buf(size)
                    buffers.callback(self._return_buf, *src_buf)
                    _call(runtime.memcpy, src_buf[1], size, jpeg.data_ptr(), size, _HOST_TO_DEVICE)
                    out_size = info["img_buf_size"]
                    out_buf = self._alloc_buf(out_size)
                    buffers.callback(self._return_buf, *out_buf)
                    stream_desc["addr"] = src_buf[1]
                    picture = dict(
                        width=width, height=height,
                        width_stride=info["width_stride"], height_stride=info["height_stride"],
                        pixel_format=_SOURCE_FORMAT, vir_addr=out_buf[1], buffer_size=out_size,
                    )
                    # On submission errors, conservatively tear the channel down
                    # before either buffer can be reused.
                    queue_k.append(dict(
                        index=index, size=size, height=height, width=width,
                        out_size=out_size, src_buf=src_buf, out_buf=out_buf,
                    ))
                    buffers.pop_all()
                    _call(media.vdec_send_stream, channel, stream_desc, picture, _TIMEOUT_MS)
                inflight_bytes[key] = inflight_bytes.get(key, 0) + size

            for key, queue_k in list(inflight.items()):
                while queue_k:
                    drain_one(key)
            inflight.clear()
            while self._vpc_pending:
                job = self._vpc_pending[0]
                results[job["index"]] = self._finish_vpc_job(job, stream, async_bufs)
        except Exception as error:
            try:
                self._discard_unfinished()
            except Exception as cleanup_error:
                # Report the original operation. Queues whose teardown failed
                # remain owned by the decoder for the next call or close().
                raise error from cleanup_error
            raise
        finally:
            if async_bufs:
                self._track_copies(stream, async_bufs)

        return results
