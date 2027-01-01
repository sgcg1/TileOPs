"""Windowed exact radix selector through the public Ascend interface.

This is a Vector-bound TopK selection operator on Ascend 950. The resident SIMD path
serves short rows that fit its histogram plan. Long single-row decode cases such as
``(B, S, S_kv, G) = (1, 1, 16384, 1)`` with ``K = 2048`` use the streaming SIMD
path, which emits candidates while scanning. The same streaming path serves long
single-group prefill rows such as ``(1, 32768, 65536, 1)`` with ``K = 1024`` or
``2048``. The radix path is the general fallback for supported FP32 score shapes.
All paths size their worker grid from the runtime Vector-core count, so the same code
can serve the 950DT validation device and other compatible Ascend SKUs without a
hard-coded core count.
"""

import torch

from tileops._kernels.ascend.attention.radix_select import topk_select_ascend
from tileops._kernels.ascend.attention.simd_select import (
    SIMD_WORKSPACE_LIMIT,
    simd_workspace_bytes,
    topk_select_simd,
)
from tileops._kernels.ascend.attention.streaming_select import (
    STREAMING_WORKSPACE_LIMIT,
    streaming_workspace_bytes,
    topk_select_streaming,
)
from tileops._kernels.attention.topk_select import TopKSelectCall, TopKSelectFwdInterface
from tileops._kernels.kernel_base import Entry, Kernel
from tileops.backend._registry import register_kernel_type


def _vector_core_count(device_index: int | None) -> int:
    """Return the live Vector-core count for the device serving this specialization."""
    from tilelang.carver.arch.driver import get_num_vector_cores

    if device_index is None:
        device_index = torch.npu.current_device()
    count = get_num_vector_cores(device_id=device_index)
    if not count:
        raise RuntimeError("cannot determine Ascend Vector-core count")
    return int(count)


def _vector_workers(rows: int, device_index: int | None) -> int:
    """Use at most one worker per available Vector core, with no empty workers."""
    return min(rows, _vector_core_count(device_index))


class AscendTopKSelectKernel(Kernel, TopKSelectFwdInterface):
    """Exact FP32 selection for the public batch/query/group input contract."""

    devices = frozenset({"npu"})
    general = True

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if call.dtype != torch.float32 or call.out_dtype != torch.int32:
            return "requires float32 scores and int32 output"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: TopKSelectCall) -> Entry:
        return call, lambda: cls(call)

    def __init__(self, call: TopKSelectCall):
        device_index = call.device.index if call.device is not None else None
        super().__init__(device_index=device_index)
        self.call = call
        self.rows = call.batch * call.seq_len * call.kv_group
        # Workers stride over all rows after matching the device's Vector-core capacity.
        self.program = (
            topk_select_ascend(
                self.rows,
                call.seq_len_kv,
                call.topk,
                _vector_workers(self.rows, self.device_index),
                call.kv_group,
            )
            if self.rows
            else None
        )

    def forward(self, index_score, starts, ends):
        call = self.call
        output = torch.empty(
            (call.batch, call.seq_len, call.kv_group, call.topk),
            dtype=torch.int32,
            device=index_score.device,
        )
        if self.program is not None:
            self.program(
                index_score.reshape(call.batch * call.seq_len, call.seq_len_kv, call.kv_group),
                starts.reshape(call.batch * call.seq_len),
                ends.reshape(call.batch * call.seq_len),
                output.reshape(self.rows, call.topk),
            )
        return output


class _AscendTopKSelectSIMDKernel(Kernel, TopKSelectFwdInterface):
    """Bind the public score, window and index tensors to a SIMD kernel."""

    devices = frozenset({"npu"})

    def _init_lane_ramp(self, call: TopKSelectCall) -> None:
        """Create lane ids once per specialization instead of once per call."""
        self.ramp = torch.arange(64, dtype=torch.int32, device=call.device)

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if call.dtype != torch.float32 or call.out_dtype != torch.int32:
            return "requires float32 scores and int32 output"
        return super().refusal(call)

    @classmethod
    def entry_for(cls, call: TopKSelectCall) -> Entry:
        return call, lambda: cls(call)

    def forward(self, index_score, starts, ends):
        call = self.call
        output = torch.empty(
            (call.batch, call.seq_len, call.kv_group, call.topk),
            dtype=torch.int32,
            device=index_score.device,
        )
        if self.program is not None:
            self.program(
                index_score.view(torch.uint32).reshape(
                    call.batch * call.seq_len, call.seq_len_kv * call.kv_group
                ),
                starts.reshape(call.batch * call.seq_len),
                ends.reshape(call.batch * call.seq_len),
                self.ramp.view(torch.uint32),
                output.view(torch.uint32).reshape(self.rows, call.topk),
            )
        return output


class AscendTopKSelectResidentKernel(_AscendTopKSelectSIMDKernel):
    """Select from rows held in the unified buffer."""

    preferred_over = frozenset({"ascend_streaming_early_emit"})

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if not 0 < call.topk <= call.seq_len_kv < 65536:
            return "resident uint16 histogram requires 0 < K <= N < 65536"
        if simd_workspace_bytes(call.seq_len_kv, call.topk, call.kv_group) > SIMD_WORKSPACE_LIMIT:
            return "resident SIMD plan exceeds its 96 KiB workspace budget"
        reason = super().refusal(call)
        if reason is not None:
            return reason
        # A single long decode row benefits from streaming's early candidate emission.
        if (
            call.kv_group == 1
            and call.batch * call.seq_len == 1
            and call.seq_len_kv >= 8192
            and call.topk >= 1024
            and streaming_workspace_bytes(call.topk) <= STREAMING_WORKSPACE_LIMIT
        ):
            return "long single-row decode uses early-emission SIMD"
        return None

    def __init__(self, call: TopKSelectCall):
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        device_index = call.device.index if call.device is not None else None
        super().__init__(device_index=device_index)
        self.call = call
        self._init_lane_ramp(call)
        self.rows = call.batch * call.seq_len * call.kv_group
        self.program = (
            topk_select_simd(
                self.rows,
                call.seq_len_kv,
                call.topk,
                call.kv_group,
                _vector_workers(self.rows, self.device_index),
            )
            if self.rows
            else None
        )


class AscendTopKSelectEarlyEmitKernel(_AscendTopKSelectSIMDKernel):
    """Stream long rows, emitting definitive indices during collection."""

    @classmethod
    def refusal(cls, call: TopKSelectCall) -> str | None:
        if not 0 < call.topk <= call.seq_len_kv < 2147483647:
            return "requires positive K <= N within int32 count range"
        if call.kv_group != 1:
            return "early output requires a contiguous single-group row"
        if streaming_workspace_bytes(call.topk) > STREAMING_WORKSPACE_LIMIT:
            return "early output buffers exceed 96 KiB"
        return super().refusal(call)

    def __init__(self, call: TopKSelectCall):
        reason = self.refusal(call)
        if reason is not None:
            raise ValueError(reason)
        device_index = call.device.index if call.device is not None else None
        super().__init__(device_index=device_index)
        self.call = call
        self._init_lane_ramp(call)
        self.rows = call.batch * call.seq_len
        self.workers = 0
        self.program = None
        self.full_window_program = None
        if self.rows:
            device_id = self.device_index
            if device_id is None:
                device_id = torch.npu.current_device()
            self.workers = _vector_workers(self.rows, device_id)
            self.program = topk_select_streaming(
                self.rows,
                call.seq_len_kv,
                call.topk,
                self.workers,
            )
            # Full-window decode avoids three bounds predicates. The generic
            # program remains available for dynamic or partial windows.
            if call.seq_len_kv % 64 == 0:
                self.full_window_program = topk_select_streaming(
                    self.rows,
                    call.seq_len_kv,
                    call.topk,
                    self.workers,
                    True,
                )

    def forward(self, index_score, starts, ends):
        call = self.call
        output = torch.empty(
            (call.batch, call.seq_len, call.kv_group, call.topk),
            dtype=torch.int32,
            device=index_score.device,
        )
        if self.program is not None:
            program = self.program
            if self.full_window_program is not None:
                start_values = starts.detach().cpu()
                end_values = ends.detach().cpu()
                full_window = bool(
                    torch.all(start_values == 0)
                    and torch.all(end_values == call.seq_len_kv)
                )
                if full_window:
                    program = self.full_window_program
            program(
                index_score.view(torch.uint32).reshape(
                    call.batch * call.seq_len, call.seq_len_kv * call.kv_group
                ),
                starts.reshape(call.batch * call.seq_len),
                ends.reshape(call.batch * call.seq_len),
                self.ramp.view(torch.uint32),
                output.view(torch.uint32).reshape(self.rows, call.topk),
            )
        return output


register_kernel_type("TopKSelectFwdOp", "ascend", AscendTopKSelectKernel)
register_kernel_type("TopKSelectFwdOp", "ascend_resident", AscendTopKSelectResidentKernel)
register_kernel_type(
    "TopKSelectFwdOp", "ascend_streaming_early_emit", AscendTopKSelectEarlyEmitKernel
)
