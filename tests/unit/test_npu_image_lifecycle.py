"""DVPP session, channel, VPC, and buffer-pool lifecycle without an NPU or Python ACL."""

from collections import deque
from contextlib import contextmanager
import ctypes
from itertools import repeat
from types import SimpleNamespace

import pytest
import torch

from xinfer.platforms.npu import jpeg as npu_images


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


@pytest.fixture
def dvpp(monkeypatch):
    """Track DVPP buffers from allocation until VDEC, VPC and async copies finish using them."""
    events = []
    copies = []
    pending_vpc = {}
    errors = []
    live_allocs: dict[int, ctypes.Array] = {}
    active_chns: dict[int, dict] = {}
    queues: dict[int, deque] = {}
    info_map: dict[int, tuple[int, int, int]] = {}  # len -> (w, h, fmt)
    stats = SimpleNamespace(
        vdec_created=0, max_channels=0, vpc_events=[], vpc_waits=[], max_inflight_seen=0,
        next_addr=0x100000, task=10, allocations=0, fail_allocation=None, wait_statuses=iter(()), stream_syncs=0,
    )

    def jpeg(size=5000, width=64, height=64, fmt=1):
        info_map[size] = (width, height, fmt)
        return torch.ones(size, dtype=torch.uint8)

    def check_idle(addr):
        # The decoder suppresses cleanup exceptions. Record violations outside the mocked API.
        if addr not in live_allocs:
            errors.append(f"invalid or duplicate DVPP address {addr:#x}")
        if any(addr in pair for queue in queues.values() for _, pair, _ in queue):
            errors.append(f"VDEC still owns {addr:#x}")
        if any(addr in pair for pair in pending_vpc.values()):
            errors.append(f"VPC still owns {addr:#x}")
        if addr in copies or any(not event.done and addr in event.buffers for event in events):
            errors.append(f"async copy still owns {addr:#x}")

    class FakeEvent:
        def __init__(self):
            self.done = False
            self.buffers = []
            events.append(self)

        def record(self, _stream):
            self.buffers = copies.copy()
            copies.clear()

        def query(self):
            return self.done

        def synchronize(self):
            self.done = True

    def synchronize_stream():
        stats.stream_syncs += 1
        for event in events:
            event.done = True
        copies.clear()

    @contextmanager
    def device_ctx(_dev):
        yield

    def dvpp_malloc(_idx, size):
        stats.allocations += 1
        if stats.allocations == stats.fail_allocation:
            return 0, 1
        addr = stats.next_addr
        stats.next_addr += size + 4096
        live_allocs[addr] = (ctypes.c_uint8 * size)()
        return addr, 0

    def dvpp_free(addr):
        check_idle(addr)
        live_allocs.pop(addr, None)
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
        stats.max_channels = max(stats.max_channels, len(active_chns))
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
        check_idle(pic["vir_addr"])
        buf = live_allocs[pic["vir_addr"]]
        ctypes.memset(ctypes.addressof(buf), 128, pic["buffer_size"])
        frame = dict(v_frame=dict(
            frame_flag=0, pixel_format=fmt, virt_addr=[pic["vir_addr"], 0],
            width_stride=[pic["width_stride"], pic["width_stride"]],
            height_stride=[pic["height_stride"], pic["height_stride"] // 2],
        ))
        q.append((desc["len"], (desc["addr"], pic["vir_addr"]), frame))
        stats.max_inflight_seen = max(stats.max_inflight_seen, len(q))
        return 0

    def vdec_get_frame(chn, timeout):
        assert timeout == npu_images._TIMEOUT_MS
        _, _, frame = queues[chn].popleft()
        return frame, 0, 0, 0

    def vpc_convert_color(_vpc, src, dst, _flag):
        if src["picture_width"] % 2 or src["picture_height"] % 2:
            return 0, 1  # odd size -> trigger _rgb() fallback
        check_idle(src["picture_address"])
        check_idle(dst["picture_address"])
        buf = live_allocs[dst["picture_address"]]
        ctypes.memset(ctypes.addressof(buf), 77, dst["picture_buffer_size"])
        stats.task += 1
        pending_vpc[stats.task] = (src["picture_address"], dst["picture_address"])
        stats.vpc_events.append(("submit", stats.task))
        return stats.task, 0

    def vpc_get_process_result(_vpc, task_id, timeout):
        stats.vpc_events.append(("wait", task_id))
        stats.vpc_waits.append(timeout)
        status = next(stats.wait_statuses, 0)
        if status:
            return status
        del pending_vpc[task_id]
        return 0

    def vpc_destroy_chn(_vpc):
        pending_vpc.clear()
        return 0

    def memcpy_async(dst_ptr, dst_max, src_ptr, count, kind, _stream):
        assert kind == npu_images._DEVICE_TO_DEVICE and dst_max >= count
        check_idle(src_ptr)
        copies.append(src_ptr)
        src_arr = live_allocs[src_ptr]
        ctypes.memmove(dst_ptr, ctypes.addressof(src_arr), count)
        return 0

    def memcpy(dst_ptr, dst_max, src_ptr, count, kind):
        if kind == npu_images._HOST_TO_DEVICE:
            check_idle(dst_ptr)
            dst_arr = live_allocs[dst_ptr]
            ctypes.memmove(ctypes.addressof(dst_arr), src_ptr, count)
        else:
            check_idle(src_ptr)
            ctypes.memmove(dst_ptr, ctypes.addressof(live_allocs[src_ptr]), count)
        return 0

    himpi = SimpleNamespace(
        sys_init=lambda: 0, sys_exit=lambda: 0, dvpp_malloc=dvpp_malloc, dvpp_free=dvpp_free,
        dvpp_get_image_info=dvpp_get_image_info, vdec_create_chn=vdec_create_chn,
        vdec_destroy_chn=vdec_destroy_chn, vdec_set_jpegd_precision_mode=lambda c, m: 0,
        vdec_start_recv_stream=lambda c: 0, vdec_stop_recv_stream=lambda c: 0,
        vdec_send_stream=vdec_send_stream, vdec_get_frame=vdec_get_frame,
        vdec_release_frame=lambda c, f: 0, vpc_sys_create_chn=lambda a: (7, 0),
        vpc_destroy_chn=vpc_destroy_chn, vpc_convert_color=vpc_convert_color,
        vpc_get_process_result=vpc_get_process_result,
    )
    acl = SimpleNamespace(himpi=himpi, rt=SimpleNamespace(memcpy=memcpy, memcpy_async=memcpy_async))
    fake_stream = SimpleNamespace(npu_stream=99, synchronize=synchronize_stream)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        device=device_ctx, current_stream=lambda d: fake_stream, Event=FakeEvent,
    ), raising=False)
    monkeypatch.setattr(npu_images, "load_npu_media", lambda: acl)
    monkeypatch.setattr(npu_images, "_MEDIA_USERS", {})

    dec = npu_images.NpuJpegDecoder(torch.device("cpu:0"))
    return_buf = dec._return_buf

    def checked_return_buf(bucket, addr):
        check_idle(addr)
        return_buf(bucket, addr)

    monkeypatch.setattr(dec, "_return_buf", checked_return_buf)
    yield SimpleNamespace(dec=dec, jpeg=jpeg, media=himpi, events=events, stats=stats, channels=active_chns)
    dec.close()
    assert not errors
    assert not queues and not pending_vpc and not copies
    assert not active_chns and not live_allocs
    assert not npu_images._MEDIA_USERS


def test_batch_wave_flow_control_channel_autogrow_vpc_fallback_and_async_pool(dvpp):
    dec, stats = dvpp.dec, dvpp.stats
    # High-entropy 64x64 JPEGs (size > w*h = 4096) with distinct byte lengths share ONE channel without leak,
    # and 3 frames in one wave exercise pre-send FIFO drain (_MAX_INFLIGHT = 2); 63x63 exercises _rgb() fallback.
    wave1 = [dvpp.jpeg(sz) for sz in (5000, 5200, 5400)] + [dvpp.jpeg(4800, 63, 63)]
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
    dvpp.events[-1].done = True
    out2 = dec([dvpp.jpeg(90000)])
    assert tuple(out2[0].shape) == (3, 64, 64)
    assert len(dvpp.channels) == 2 and dec._channels[(64, 64)][1] >= 90000


@pytest.mark.parametrize("allocation", [1, 2, 3], ids=["jpeg", "yuv", "rgb"])
def test_allocation_failure_releases_buffers_and_allows_retry(dvpp, allocation):
    # Distinct pool buckets for compressed input, YUV and RGB force all three allocations.
    jpeg = dvpp.jpeg(width=256, height=256)
    dvpp.stats.fail_allocation = allocation
    with pytest.raises(RuntimeError, match="dvpp_malloc"):
        dvpp.dec([jpeg])
    assert dvpp.dec([jpeg])[0].shape == (3, 256, 256)


def test_vdec_get_frame_exception_tears_down_channel_before_free(dvpp, monkeypatch):
    def fail_get_frame(*args):
        raise RuntimeError("VDEC failed to return a frame")

    with monkeypatch.context() as patch:
        patch.setattr(dvpp.media, "vdec_get_frame", fail_get_frame)
        with pytest.raises(RuntimeError, match="VDEC failed to return a frame"):
            dvpp.dec([dvpp.jpeg(), dvpp.jpeg()])
    assert dvpp.dec([dvpp.jpeg()])[0].shape == (3, 64, 64)
    assert dvpp.stats.vdec_created == 2  # The retry must use a fresh channel.


def test_vpc_submit_exception_releases_current_frame_and_drains_earlier_jobs(dvpp, monkeypatch):
    submit = dvpp.media.vpc_convert_color

    def fail_second_submit(*args):
        if dvpp.stats.vpc_events:
            raise RuntimeError("VPC submit failed")
        return submit(*args)

    with monkeypatch.context() as patch:
        patch.setattr(dvpp.media, "vpc_convert_color", fail_second_submit)
        with pytest.raises(RuntimeError, match="VPC submit failed"):
            dvpp.dec([dvpp.jpeg(), dvpp.jpeg()])
    assert dvpp.dec([dvpp.jpeg()])[0].shape == (3, 64, 64)


@pytest.mark.parametrize("fmt", [0, 1], ids=["grayscale", "vpc"])
def test_tensor_allocation_failure_releases_decoded_image(dvpp, monkeypatch, fmt):
    jpeg = dvpp.jpeg(fmt=fmt)

    def out_of_memory(*args, **kwargs):
        raise RuntimeError("tensor allocation failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", out_of_memory)
        with pytest.raises(RuntimeError, match="tensor allocation failed"):
            dvpp.dec([jpeg])
    assert dvpp.dec([jpeg])[0].shape == (3, 64, 64)


def test_vpc_wait_failure_keeps_buffers_until_completion(dvpp):
    dvpp.stats.wait_statuses = iter([1, 0])
    with pytest.raises(RuntimeError, match="vpc_get_process_result"):
        dvpp.dec([dvpp.jpeg()])
    assert dvpp.dec([dvpp.jpeg()])[0].shape == (3, 64, 64)


def test_persistent_vpc_wait_failure_keeps_both_jobs_live_until_channel_teardown(dvpp):
    dvpp.stats.wait_statuses = repeat(1)
    with pytest.raises(RuntimeError, match="vpc_get_process_result"):
        dvpp.dec([dvpp.jpeg(), dvpp.jpeg()])
    assert [kind for kind, _ in dvpp.stats.vpc_events].count("submit") == 2
    dvpp.dec.close()


@pytest.mark.parametrize("raises", [False, True], ids=["status", "exception"])
def test_close_retries_failed_vpc_teardown_before_freeing_buffers(dvpp, monkeypatch, raises):
    def fail_destroy(_channel):
        if raises:
            raise RuntimeError("VPC destroy failed")
        return 1

    dvpp.stats.wait_statuses = repeat(1)
    with monkeypatch.context() as patch:
        patch.setattr(dvpp.media, "vpc_destroy_chn", fail_destroy)
        with pytest.raises(RuntimeError, match="vpc_get_process_result"):
            dvpp.dec([dvpp.jpeg()])
        with pytest.raises(RuntimeError):
            dvpp.dec.close()
    dvpp.dec.close()


def test_copy_event_record_failure_synchronizes_stream_and_propagates(dvpp, monkeypatch):
    def fail_record(self, stream):
        raise RuntimeError("event record failed")

    with monkeypatch.context() as patch:
        patch.setattr(torch.npu.Event, "record", fail_record)
        with pytest.raises(RuntimeError, match="event record failed"):
            dvpp.dec([dvpp.jpeg()])
    assert dvpp.stats.stream_syncs == 1
    assert dvpp.dec([dvpp.jpeg()])[0].shape == (3, 64, 64)


def test_partial_event_query_failure_does_not_recycle_buffer_twice(dvpp, monkeypatch):
    for _ in range(2):
        dvpp.dec([dvpp.jpeg()])
    first, second = dvpp.events
    first.done = True

    def query_error():
        raise RuntimeError("event query failed")

    monkeypatch.setattr(second, "query", query_error)
    with pytest.raises(RuntimeError, match="event query failed"):
        dvpp.dec([dvpp.jpeg()])
    dvpp.dec.close()


def test_mixed_resolution_batch_drains_active_channels_at_capacity(dvpp):
    widths = [64 + 2 * i for i in range(17)]
    images = [dvpp.jpeg(5000 + i, width) for i, width in enumerate(widths)]
    decoded = dvpp.dec(images)
    assert [tuple(t.shape) for t in decoded] == [(3, 64, width) for width in widths]
    assert dvpp.stats.max_channels <= npu_images._MAX_CHANNELS
