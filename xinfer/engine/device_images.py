"""``DeviceImage`` inputs decoded and resized on the device (``image_preprocess_device="gpu"``).

The engine runs ``DeviceImageDecoder`` on its device-image thread before a request's first stage, outside the CUDA
graphs (docs/engine.md). The views it produces have the shapes of the CPU path's views, so the graphs and their keys
are the same in both modes; the variable-length JPEG bytes never reach a graph. The pixels are not bitwise equal to
the CPU path's: the resize computes in FP32 instead of OpenCV's or Pillow's fixed point, and the decoded JPEGs differ
slightly from libjpeg-turbo's (nvImageCodec's by at most one level; CANN JPEGD's mostly around sharp chroma edges).
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
from typing import Any

import torch
import torch.nn.functional as F

from xinfer.engine.executor import _to_device
from xinfer.models.interface import DeviceImage
from xinfer.platforms.devices import jpeg_decoder_for


class DeviceImageDecoder:
    """Turns the ``DeviceImage`` inputs of one request into ``[h, w, 3]`` uint8 views on the device.

    The platform owns JPEG decoding and its stream ordering. Raw frames use the shared upload path;
    both kinds of image use the same resize steps.

    Args:
        device: the accelerator device.

    Raises:
        ValueError: ``device`` has no device-image decoder.
    """

    def __init__(self, device, *, max_num_cpu_threads: int = 2):
        kwargs = {}
        if max_num_cpu_threads != 2:
            try:
                params = inspect.signature(jpeg_decoder_for).parameters
            except (TypeError, ValueError):
                params = {}
            accepts_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            if accepts_kw or "max_num_cpu_threads" in params:
                kwargs["max_num_cpu_threads"] = int(max_num_cpu_threads)
        self._decode = jpeg_decoder_for(device, **kwargs)
        self.device = self._decode.device

    def close(self) -> None:
        """Release the platform decoder's resources on its owning thread."""
        self._decode.close()

    def decode_batch(self, inputs_list: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Decode and resize a batch of requests together in one platform JPEG submission."""
        if len(inputs_list) <= 1:
            return [self(inp) for inp in inputs_list]
        per_req = [{k: v for k, v in inp.items() if isinstance(v, DeviceImage)} for inp in inputs_list]
        jpeg_slots: list[tuple[int, str]] = []
        jpeg_bufs: list[torch.Tensor] = []
        for idx, imgs in enumerate(per_req):
            for name, img in imgs.items():
                if img.data.dim() == 1:
                    jpeg_slots.append((idx, name))
                    jpeg_bufs.append(img.data)
        decoded = dict(zip(jpeg_slots, self._decode(jpeg_bufs))) if jpeg_bufs else {}
        outs = [dict(inp) for inp in inputs_list]
        groups: dict[tuple, list[tuple[int, str, torch.Tensor]]] = {}
        for idx, imgs in enumerate(per_req):
            for name, img in imgs.items():
                view = (decoded[(idx, name)] if (idx, name) in decoded
                        else _to_device(img.data, self.device).permute(2, 0, 1))
                groups.setdefault((tuple(view.shape), view.dtype, img.sizes, img.resize), []).append((idx, name, view))
        for items in groups.values():
            img = per_req[items[0][0]][items[0][1]]
            if len(items) == 1:
                idx, name, view = items[0]
                outs[idx][name] = _resize(view, img)
            else:
                resized = _resize(torch.stack([v for _, _, v in items], dim=0), img)
                for (idx, name, _), out_view in zip(items, resized):
                    outs[idx][name] = out_view
        return outs

    def __call__(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """``inputs`` with every ``DeviceImage`` replaced by its view on the device; other values are kept.

        JPEG decode completes before the resize steps, which run on the caller's stream. Raw frames upload on that
        stream. JPEGs are submitted together to the platform decoder.
        """
        images = {name: value for name, value in inputs.items() if isinstance(value, DeviceImage)}
        jpegs = [name for name, image in images.items() if image.data.dim() == 1]
        decoded = {}
        if jpegs:
            decoded = dict(zip(jpegs, self._decode([images[name].data for name in jpegs])))
        out = dict(inputs)
        for name, image in images.items():
            view = decoded[name] if name in decoded else _to_device(image.data, self.device).permute(2, 0, 1)
            out[name] = _resize(view, image)
        return out


def _resize(view: torch.Tensor, image: DeviceImage) -> torch.Tensor:
    """``[3, H, W]`` (or ``[N, 3, H, W]``) uint8 → ``[h, w, 3]`` (or ``[N, h, w, 3]``) uint8."""
    batched = view.dim() == 4
    x = view if batched else view.unsqueeze(0)
    for (mode, antialias), size in zip(image.resize, image.sizes):
        if tuple(size) != tuple(x.shape[-2:]):
            x = F.interpolate(x.float(), size=tuple(size), mode=mode, antialias=antialias, align_corners=False)
            x = x.add_(0.5).floor_().clamp_(0, 255).to(torch.uint8)
    return x.permute(0, 2, 3, 1).contiguous() if batched else x[0].permute(1, 2, 0).contiguous()
