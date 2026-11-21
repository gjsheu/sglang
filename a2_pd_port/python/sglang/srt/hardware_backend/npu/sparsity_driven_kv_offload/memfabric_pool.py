"""TP-shared, page-aligned MF storage for fused NPU sparse KV."""

from __future__ import annotations

import ctypes
import socket

import logging
import torch


logger = logging.getLogger(__name__)


class MemFabricKVPool:
    """Own the MF allocations; non-owner ranks only wrap broadcast GVAs.

    CKV and KPE are separate allocations. Every exported base is 2 MiB aligned
    so PD registration cannot include pages belonging to another allocation.
    """

    alignment = 2 * 1024 * 1024
    supports_pd_export = True

    def __init__(self, *, tokens, layers, widths, dtype, device, group):
        if tokens <= 0 or tokens % 128 or layers <= 0 or tuple(widths) != (512, 64):
            raise ValueError("MF split KV requires page-aligned 512/64 MLA geometry")
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("MF split KV requires FP16 or BF16 storage")
        from memfabric_hybrid import offload

        self.offload = offload
        self.group = group
        self.rank = self.group.rank_in_group
        self._allocations = []
        sizes = [tokens * width * dtype.itemsize for width in widths]
        reserved = layers * sum(
            ((size + self.alignment - 1) // self.alignment + 1) * self.alignment
            for size in sizes
        )
        port = None
        if self.rank == 0:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
        port = self.group.broadcast_object(port)
        config = offload.OffloadConfig()
        config.device_id = torch.npu.current_device()
        config.reserve_size = reserved
        # A2: every rank needs its own device mapping of the shared DRAM pool,
        # so the VA window must be declared on all ranks (rank0 still owns the
        # allocation; others only import/map the same GVA).
        config.alloc_size = reserved
        config.world_size = self.group.world_size
        config.rank_id = self.rank
        config.scene = offload.Scene.SHARED
        config.store_url = f"tcp://127.0.0.1:{port}"
        result = offload.initialize(config)
        if result != 0:
            raise RuntimeError(f"Sparse KV MF initialization failed: {result}")
        self.group.barrier()
        self.buffers = []
        for width, size in zip(widths, sizes):
            component = []
            for _ in range(layers):
                tensor = None
                if self.rank == 0:
                    chunks = (size + self.alignment - 1) // self.alignment
                    # A2: allocate from the memfabric offload pool itself so the
                    # slices belong to the pool that carries the PCIe-TH device
                    # mapping (offload.get_dva only accepts pool memory).
                    _bytes = (chunks + 1) * self.alignment
                    try:
                        _ptr = int(offload.malloc(_bytes, 0))
                    except Exception:
                        _ptr = 0
                    if not hasattr(self, "_dbg_done"):
                        self._dbg_done = True
                        logger.info(
                            "[POOLDBG] malloc bytes=%d ptr=0x%x reserved=%d rank=%d dev=%s",
                            _bytes, _ptr, reserved, self.rank, torch.npu.current_device(),
                        )
                    if _ptr:
                        _buf = (ctypes.c_char * _bytes).from_address(_ptr)
                        raw = torch.frombuffer(_buf, dtype=torch.int8)
                    else:
                        raw = offload.empty(
                            [_bytes],
                            dtype=torch.int8,
                            pin_memory=True,
                        )
                    self._allocations.append(raw)
                    offset = (-raw.data_ptr()) % self.alignment
                    tensor = (
                        raw[offset : offset + size].view(dtype).view(-1, 128, 1, width)
                    )
                address = self.group.broadcast_object(
                    tensor.data_ptr() if tensor is not None else None
                )
                if tensor is None:
                    # MF SHARED provides the same GVA on every participant.
                    storage = (ctypes.c_uint16 * (size // 2)).from_address(address)
                    tensor = torch.frombuffer(storage, dtype=dtype).view(
                        -1, 128, 1, width
                    )
                component.append(tensor)
            self.buffers.append(component)
        # A2: the pool slices are host DRAM; expose the PCIe-TH device mapping
        # (see the memfabric A2 patch) so the fused AIV kernels can read them.
        self.dev_ptrs = []
        for component in self.buffers:
            devs = []
            for tensor in component:
                dev = tensor.data_ptr()
                try:
                    mapped = self.offload.get_dva(tensor.data_ptr())
                    if not hasattr(self, "_dbg_dva"):
                        self._dbg_dva = True
                        logger.info(
                            "[POOLDBG] get_dva(0x%x) -> 0x%x mapped=%s",
                            tensor.data_ptr(), int(mapped or 0), int(mapped or 0) != tensor.data_ptr(),
                        )
                    if mapped:
                        dev = int(mapped)
                except Exception:
                    pass
                devs.append(dev)
            self.dev_ptrs.append(devs)
        self._publish_fence = torch.zeros(1, dtype=torch.int32, device=device)

    def publish(self):
        # A device collective establishes stream ordering after TP0's D2H,
        # including graph replay. A CPU barrier would not order device writes.
        self.group.broadcast(self._publish_fence, src=0)

    def copy_rows(self, sources, destinations, source_rows, destination_rows, valid):
        """Enqueue byte-addressed MF sparse copies on the current NPU stream."""
        if source_rows.numel() == 0:
            return
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.row_metadata import (
            copy_rows_metadata,
        )

        src, dst, lengths, count = copy_rows_metadata(
            sources, destinations, source_rows, destination_rows, valid
        )
        result = self.offload.sparse_copy(src, dst, lengths, count, source_rows.device)
        if result not in (None, 0):
            raise RuntimeError(f"Sparse KV MF sparse_copy failed: {result}")
