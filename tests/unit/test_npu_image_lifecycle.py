"""DVPP session, channel, VPC, and buffer-pool lifecycle without an NPU or Python ACL."""

from collections import deque
from contextlib import contextmanager
import ctypes
from types import SimpleNamespace

import pytest
import torch

from xinfer.platforms import npu_jpeg as npu_images


@pytest.fixture
def media(monkeypatch):
    state = SimpleNamespace(device=None, calls=[], init_status=0, exit_status=0)

    @contextmanager
    def device_context(device):
        previous = state.device
        state.device = device
        try:
            yield
        finally:
            state.device = previous

    def sys_init():
        state.calls.append(("init", state.device))
        return state.init_status

    def sys_exit():
        state.calls.append(("exit", state.device))
        return state.exit_status

    acl = SimpleNamespace(himpi=SimpleNamespace(sys_init=sys_init, sys_exit=sys_exit))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=device_context), raising=False)
    monkeypatch.setattr(npu_images, "load_npu_media", lambda: acl)
    monkeypatch.setattr(npu_images, "_MEDIA_USERS", {})
    monkeypatch.setattr(npu_images.NpuJpegDecoder, "_decode_batch", lambda self, jpegs: list(jpegs))
    return state


def test_dvpp_session_is_lazy_shared_per_device_and_closed_once(media):
    device, other_device = torch.device("cpu:0"), torch.device("cpu:1")
    a = npu_images.NpuJpegDecoder(device)
    b = npu_images.NpuJpegDecoder(device)
    c = npu_images.NpuJpegDecoder(other_device)
    unused = npu_images.NpuJpegDecoder(device)
    unused.close()
    assert media.calls == []

    jpeg = torch.ones(1, dtype=torch.uint8)
    for _ in range(3):
        assert torch.equal(a([jpeg])[0], jpeg)
    assert media.calls == [("init", device)]

    b([jpeg])
    c([jpeg])
    a.close()
    a.close()
    with pytest.raises(RuntimeError, match="decoder is closed"):
        a([jpeg])
    b([jpeg])
    assert media.calls == [("init", device), ("init", other_device)]

    b.close()
    c.close()
    assert media.calls == [("init", device), ("init", other_device), ("exit", device), ("exit", other_device)]
    assert not npu_images._MEDIA_USERS


def test_failed_dvpp_initialization_or_close_does_not_leave_a_lease(media):
    device = torch.device("cpu:0")
    jpeg = torch.ones(1, dtype=torch.uint8)
    decode = npu_images.NpuJpegDecoder(device)

    media.init_status = 1
    with pytest.raises(RuntimeError, match="sys_init failed"):
        decode([jpeg])
    assert not npu_images._MEDIA_USERS

    media.init_status = 0
    decode([jpeg])
    media.exit_status = 1
    with pytest.raises(RuntimeError, match="sys_exit failed"):
        decode.close()
    assert not npu_images._MEDIA_USERS

    media.exit_status = 0
    another = npu_images.NpuJpegDecoder(device)
    another([jpeg])
    another.close()
    assert media.calls == [("init", device), ("init", device), ("exit", device), ("init", device), ("exit", device)]


def test_batch_wave_flow_control_channel_autogrow_vpc_fallback_and_async_pool(monkeypatch):
    """Verify VDEC channel reuse/auto-grow, pre-send FIFO drain, VPC timeout/fallback, and Event pool recycling."""
    events = []
    live_allocs: dict[int, ctypes.Array] = {}
    active_chns: dict[int, dict] = {}
    queues: dict[int, deque] = {}
    info_map: dict[int, tuple[int, int, int]] = {}  # len -> (w, h, fmt)
    stats = SimpleNamespace(
        vdec_created=0, vpc_events=[], vpc_waits=[], max_inflight_seen=0, next_addr=0x100000, task=10
    )

    class FakeEvent:
        def __init__(self):
            self.done = False
            events.append(self)

        def record(self, _stream):
            pass

        def query(self):
            return self.done

        def synchronize(self):
            self.done = True

    @contextmanager
    def device_ctx(_dev):
        yield

    def dvpp_malloc(_idx, size):
        addr = stats.next_addr
        stats.next_addr += size + 4096
        live_allocs[addr] = (ctypes.c_uint8 * size)()
        return addr, 0

    def dvpp_free(addr):
        assert addr in live_allocs, f"double or invalid dvpp_free({addr:#x})"
        del live_allocs[addr]
        return 0

    def dvpp_get_image_info(_kind, desc):
        w, h, _ = info_map[desc["len"]]
        ws = (w + 63) & ~63
        hs = (h + 15) & ~15
        return dict(width=w, height=h, width_stride=ws, height_stride=hs, img_buf_size=ws * hs * 3 // 2), 0

    def vdec_create_chn(chn, attrs):
        if chn in active_chns:
            return npu_images._CHANNEL_EXISTS
        active_chns[chn] = dict(attrs)
        queues[chn] = deque()
        stats.vdec_created += 1
        return 0

    def vdec_destroy_chn(chn):
        active_chns.pop(chn)
        queues.pop(chn)
        return 0

    def vdec_send_stream(chn, desc, pic, timeout):
        assert timeout == npu_images._TIMEOUT_MS
        q = queues[chn]
        assert len(q) < npu_images._MAX_INFLIGHT
        used = sum(item[0] for item in q) + desc["len"]
        assert used <= active_chns[chn]["stream_buf_size"]
        _, _, fmt = info_map[desc["len"]]
        buf = live_allocs[pic["vir_addr"]]
        ctypes.memset(ctypes.addressof(buf), 128, pic["buffer_size"])
        q.append((desc["len"], dict(v_frame=dict(
            frame_flag=0, pixel_format=fmt, virt_addr=[pic["vir_addr"], 0],
            width_stride=[pic["width_stride"], pic["width_stride"]],
            height_stride=[pic["height_stride"], pic["height_stride"] // 2],
        ))))
        stats.max_inflight_seen = max(stats.max_inflight_seen, len(q))
        return 0

    def vdec_get_frame(chn, timeout):
        assert timeout == npu_images._TIMEOUT_MS
        _, frame = queues[chn].popleft()
        return frame, 0, 0, 0

    def vpc_convert_color(_vpc, src, dst, _flag):
        if src["picture_width"] % 2 or src["picture_height"] % 2:
            return 0, 1  # odd size -> trigger _rgb() fallback
        buf = live_allocs[dst["picture_address"]]
        ctypes.memset(ctypes.addressof(buf), 77, dst["picture_buffer_size"])
        stats.task += 1
        stats.vpc_events.append(("submit", stats.task))
        return stats.task, 0

    def vpc_get_process_result(_vpc, task_id, timeout):
        stats.vpc_events.append(("wait", task_id))
        stats.vpc_waits.append(timeout)
        return 0

    def memcpy_async(dst_ptr, dst_max, src_ptr, count, kind, _stream):
        assert kind == npu_images._DEVICE_TO_DEVICE and dst_max >= count
        src_arr = live_allocs[src_ptr]
        ctypes.memmove(dst_ptr, ctypes.addressof(src_arr), count)
        return 0

    def memcpy(dst_ptr, dst_max, src_ptr, count, kind):
        if kind == npu_images._HOST_TO_DEVICE:
            dst_arr = live_allocs[dst_ptr]
            ctypes.memmove(ctypes.addressof(dst_arr), src_ptr, count)
        else:
            memcpy_async(dst_ptr, dst_max, src_ptr, count, kind, None)
        return 0

    himpi = SimpleNamespace(
        sys_init=lambda: 0, sys_exit=lambda: 0, dvpp_malloc=dvpp_malloc, dvpp_free=dvpp_free,
        dvpp_get_image_info=dvpp_get_image_info, vdec_create_chn=vdec_create_chn,
        vdec_destroy_chn=vdec_destroy_chn, vdec_set_jpegd_precision_mode=lambda c, m: 0,
        vdec_start_recv_stream=lambda c: 0, vdec_stop_recv_stream=lambda c: 0,
        vdec_send_stream=vdec_send_stream, vdec_get_frame=vdec_get_frame,
        vdec_release_frame=lambda c, f: 0, vpc_sys_create_chn=lambda a: (7, 0),
        vpc_destroy_chn=lambda c: 0, vpc_convert_color=vpc_convert_color,
        vpc_get_process_result=vpc_get_process_result,
    )
    acl = SimpleNamespace(himpi=himpi, rt=SimpleNamespace(memcpy=memcpy, memcpy_async=memcpy_async))
    fake_stream = SimpleNamespace(npu_stream=99)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        device=device_ctx, current_stream=lambda d: fake_stream, Event=FakeEvent,
    ), raising=False)
    monkeypatch.setattr(npu_images, "load_npu_media", lambda: acl)
    monkeypatch.setattr(npu_images, "_MEDIA_USERS", {})

    dec = npu_images.NpuJpegDecoder(torch.device("cpu:0"))
    # High-entropy 64x64 JPEGs (size > w*h = 4096) with distinct byte lengths share ONE channel without leak,
    # and 3 frames in one wave exercise pre-send FIFO drain (_MAX_INFLIGHT = 2); 63x63 exercises _rgb() fallback.
    for sz in (5000, 5200, 5400):
        info_map[sz] = (64, 64, 1)
    info_map[4800] = (63, 63, 1)
    wave1 = [torch.ones(sz, dtype=torch.uint8) for sz in (5000, 5200, 5400, 4800)]
    out1 = dec(wave1)
    assert [tuple(t.shape) for t in out1] == [(3, 64, 64), (3, 64, 64), (3, 64, 64), (3, 63, 63)]
    assert int(out1[0][0, 0, 0]) == 77 and int(out1[3][0, 0, 0]) == 128
    assert stats.vdec_created == 2  # only (64, 64) and (63, 63)
    assert stats.max_inflight_seen == 2
    assert stats.vpc_waits == [npu_images._TIMEOUT_MS] * 3
    # All 3 VPC tasks are submitted concurrently before the first vpc_get_process_result wait!
    assert stats.vpc_events == [
        ("submit", 11), ("submit", 12), ("submit", 13),
        ("wait", 11), ("wait", 12), ("wait", 13),
    ]

    # Oversized 64x64 JPEG (> 64 KiB floor) auto-grows the (64, 64) channel; completed Event recycles pool.
    events[-1].done = True
    info_map[90000] = (64, 64, 1)
    out2 = dec([torch.ones(90000, dtype=torch.uint8)])
    assert tuple(out2[0].shape) == (3, 64, 64)
    assert len(active_chns) == 2 and dec._channels[(64, 64)][1] >= 90000

    dec.close()
    assert not active_chns and not live_allocs
