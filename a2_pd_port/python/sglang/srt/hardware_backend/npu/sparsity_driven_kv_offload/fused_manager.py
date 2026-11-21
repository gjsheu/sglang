"""Sparsity-driven KV offload manager for the Ascend backend."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Union

import torch
from sgl_kernel_npu.sparsity_driven_kv_offload import unidex_copy_inplace
from sgl_kernel_npu.sparsity_driven_kv_offload.fused_shm import (
    create_fused_shm_tensor as create_shm_tensor,
)

from sglang.kernels.ops.attention.npu_copy_sfa import (
    fused_scatter_copy_sparse_flash_attention,
    load_copy_sfa_operator,
)
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.prefill_kv_plan import (
    make_fused_prefill_plan,
    prepare_prefill_gather_rows,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool, ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.memfabric_pool import (
        MemFabricKVPool,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


class ShmSplitKVPool:
    """Per-rank SHM storage with the same component copy contract as MF."""

    rank = 0
    # A2 cannot hand memfabric (hugetlb) pointers to the CopySFA AIV kernels:
    # they fault with ACL 507035.  When HISPARSE_A2_PD=1 the pool is allocated
    # through the kernel allocator (SysV shm + aclrtHostRegister, AIV-visible)
    # and exported to the PD transfer engine by pointer, so the received KV
    # lands in memory the kernels can read.
    supports_pd_export = False

    def __init__(self, *, shape, widths, layers, dtype, device_id, name):
        self.buffers = [[], []]
        self.dev_ptrs = [[], []]
        self._device_pointers = {}
        for component, width in enumerate(widths):
            for layer in range(layers):
                tensor, _, pointer = create_shm_tensor(
                    shape=(*shape[:-1], width),
                    dtype=dtype,
                    device_id=device_id,
                    name=f"{name}_component_{component}_layer_{layer}",
                )
                self.buffers[component].append(tensor)
                self.dev_ptrs[component].append(pointer)
                self._device_pointers[tensor.untyped_storage().data_ptr()] = pointer

    def publish(self):
        pass

    def _device_pointer(self, tensor):
        if tensor.device.type != "cpu":
            return None
        base = tensor.untyped_storage().data_ptr()
        pointer = self._device_pointers.get(base)
        return None if pointer is None else pointer + tensor.data_ptr() - base

    def copy_rows(self, sources, destinations, source_rows, destination_rows, valid):
        for source, destination in zip(sources, destinations):
            src_ptr = self._device_pointer(source)
            dst_ptr = self._device_pointer(destination)
            kwargs = {}
            if src_ptr is not None:
                kwargs["src_ptr"] = src_ptr
            if dst_ptr is not None:
                kwargs["dst_ptr"] = dst_ptr
            unidex_copy_inplace(
                source,
                destination,
                source_rows,
                destination_rows,
                valid,
                source.ndim - 2,
                destination.ndim - 2,
                block_dim=48,
                **kwargs,
            )


class FusedSparseKVCacheManager:
    host_pool: Optional[Union[MemFabricKVPool, ShmSplitKVPool]] = None

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        sparse_topk: int,
        paged_kv_cache: Optional[MLATokenToKVPool] = None,
        budget_plan=None,
    ) -> None:
        enable_memory_saver = False
        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )

        self.actual_request_rows = int(req_to_token_pool.req_to_token.shape[0])
        self.logical_max_context_len = int(req_to_token_pool.req_to_token.shape[1])
        self.req_to_token_pool = req_to_token_pool
        self.sparse_topk = int(sparse_topk)
        self.device = req_to_token_pool.device
        # EAGLE shares the target allocator's token IDs while owning a
        # separate draft KV pool. The allocator's pool is not the draft pool.
        if paged_kv_cache is None:
            paged_kv_cache = token_to_kv_pool_allocator.get_kvcache()
        self.paged_kv_cache = paged_kv_cache
        self.start_layer = paged_kv_cache.start_layer
        # MLA params
        self.head_num = 1
        self.kv_lora_rank = self.paged_kv_cache.kv_lora_rank
        self.qk_rope_head_dim = self.paged_kv_cache.qk_rope_head_dim
        # kv_cache_dim = kv_lora_rank + qk_rope_head_dim
        self.head_dim = (
            self.paged_kv_cache.kv_lora_rank + self.paged_kv_cache.qk_rope_head_dim
        )
        self.store_dtype = self.paged_kv_cache.store_dtype
        self.layer_num = self.paged_kv_cache.layer_num
        self.budget = budget_plan or getattr(
            paged_kv_cache, "sparse_kv_budget_plan", None
        )
        if self.budget is None:
            raise ValueError("Native KV pool has no sparse KV budget plan.")
        self.size = self.budget.request_rows
        self.batch_capacity = self.budget.batch_capacity
        self.max_context_len = self.budget.context_len
        self.max_query_width = self.budget.max_query_width
        self.host_token_capacity = self.budget.host_token_capacity
        self.device_cache_size = self.budget.cache_tokens
        logger.info(
            "Sparse KV per rank: K=%d C=%d, managed HBM=%.2f MiB, host KV=%.2f MiB, host_layout=paged_split",
            self.sparse_topk,
            self.device_cache_size,
            self.budget.managed_hbm_bytes / 1024**2,
            self.budget.host_kv_bytes / 1024**2,
        )
        logger.info(
            "Sparse KV prefill workspace: enabled=%s capacity_tokens=%d persistent_bytes=%d",
            bool(self.budget.prefill_workspace_tokens),
            self.budget.prefill_workspace_tokens,
            self.budget.prefill_workspace_bytes,
        )
        self.cache_capacity = self.device_cache_size
        self._copy_sfa_operator = load_copy_sfa_operator()

        # Allocate exactly the persistent shapes reserved by the plan.
        try:
            with memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
                for name, spec in self.budget.manager_buffers.items():
                    fill_value = (
                        -1
                        if name in ("device_slot_map", "resident_begin", "resident_end")
                        else None
                    )
                    value = (
                        [
                            spec.allocate(self.device, fill_value)
                            for _ in range(spec.count)
                        ]
                        if name
                        in ("device_kv_buffer", "device_rope_buffer", "device_slot_map")
                        else spec.allocate(self.device, fill_value)
                    )
                    setattr(self, name, value)
        except Exception as e:
            self._raise_buffer_allocation_error(name, e)

        # Host KV buffer
        # [bs, ctx_len, head_num, head_dim] for each layer
        # The padded slot 0 is used for writing dummy outputs from padded tokens.

        # Radix prefixes use native physical token IDs. Keep host payloads in that
        # same address space; request slots own only bounded HBM residency maps.
        host_kv_shape = self.budget.host_kv_spec.shape
        device_id = torch.npu.current_device()

        _env = __import__("os").environ
        # HISPARSE_A2_PD does not always survive into the scheduler subprocess, so
        # also derive the A2 path from the transfer protocol that is in use.
        _a2_pd = _env.get("HISPARSE_A2_PD") == "1" or _env.get("ASCEND_MF_TRANSFER_PROTOCOL") == "device_rdma"
        if get_disagg().disaggregation_mode == "decode" and not _a2_pd:
            from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.memfabric_pool import (
                MemFabricKVPool,
            )

            self.host_pool = MemFabricKVPool(
                tokens=self.host_token_capacity,
                layers=self.layer_num,
                widths=(self.kv_lora_rank, self.qk_rope_head_dim),
                dtype=self.store_dtype,
                device=self.device,
                group=get_parallel().attn_tp_group,
            )
            _pool_devs = getattr(self.host_pool, "dev_ptrs", None)
            if _pool_devs is None:
                _pool_devs = [
                    [x.data_ptr() for x in component]
                    for component in self.host_pool.buffers
                ]
            self.dev_ptr_list, self.rope_dev_ptr_list = _pool_devs[0], _pool_devs[1]
        else:
            _tokens = 1
            for _dim in host_kv_shape[:2]:
                _tokens *= int(_dim)
            _page_shape = (_tokens // 128, 128, host_kv_shape[2], int(host_kv_shape[-1]))
            self.host_pool = ShmSplitKVPool(
                shape=_page_shape,
                widths=(self.kv_lora_rank, self.qk_rope_head_dim),
                layers=self.layer_num,
                dtype=self.store_dtype,
                device_id=device_id,
                name=f"host_kv_pool_{id(paged_kv_cache)}_rank_{device_id}",
            )
            self.dev_ptr_list, self.rope_dev_ptr_list = self.host_pool.dev_ptrs
        logger.warning(
            "[ENTER_A2PD] flag=%r mode=%s pool=%s",
            __import__("os").environ.get("HISPARSE_A2_PD"),
            get_disagg().disaggregation_mode,
            type(self.host_pool).__name__,
        )
        if _a2_pd and get_disagg().disaggregation_mode == "decode":
            # A2: expose the kernel shm pool to memfabric and let it resolve the
            # PCIe-TH device mapping (RegisterMemory reuses the allocator's DVA).
            import os as _os

            from memfabric_hybrid import offload as _off

            ShmSplitKVPool.supports_pd_export = True
            self.host_pool.supports_pd_export = True
            try:
                # No offload pool is needed on A2: register_dva writes straight to
                # the memfabric VA manager that the PD transfer engine already
                # initialised in this process.
                _mapped = []
                for _ci, _comp in enumerate(self.host_pool.buffers):
                    _devs = []
                    for _li, _buf in enumerate(_comp):
                        _bytes = _buf.numel() * _buf.element_size()
                        _kernel_dva = int(self.host_pool.dev_ptrs[_ci][_li])
                        try:
                            _off.register_dva(_buf.data_ptr(), _bytes, _kernel_dva)
                        except Exception as _exc:
                            logger.warning(f"[MFREG] register_dva failed: {_exc}")
                        _devs.append(_kernel_dva)
                    _mapped.append(_devs)
                self.dev_ptr_list, self.rope_dev_ptr_list = _mapped[0], _mapped[1]
                logger.info(
                    "[MFREG] host=0x%x dev=0x%x mapped=%s",
                    self.host_pool.buffers[0][0].data_ptr(),
                    self.dev_ptr_list[0],
                    self.dev_ptr_list[0] != self.host_pool.buffers[0][0].data_ptr(),
                )
            except Exception as _exc:
                logger.warning(f"[MFREG] memfabric registration failed: {_exc}")
            # Prefer the DVA that memfabric recorded when the PD engine registered
            # this host pool (PR #1723: TransferEngine.get_dva).
            try:
                from sglang.srt.disaggregation.ascend.transfer_engine import (
                    DVA_REGISTRY,
                )

                if DVA_REGISTRY:
                    _mapped = [
                        [
                            int(DVA_REGISTRY.get(int(_b.data_ptr()), int(_b.data_ptr())))
                            for _b in _comp
                        ]
                        for _comp in self.host_pool.buffers
                    ]
                    self.dev_ptr_list = _mapped[0]
                    self.rope_dev_ptr_list = _mapped[1]
                    logger.info(
                        "[DEVMAP] registry host=0x%x dev=0x%x mapped=%s entries=%d",
                        self.host_pool.buffers[0][0].data_ptr(),
                        self.dev_ptr_list[0],
                        self.dev_ptr_list[0] != self.host_pool.buffers[0][0].data_ptr(),
                        len(DVA_REGISTRY),
                    )
            except Exception as _exc:
                logger.warning(f"[DEVMAP] registry lookup failed: {_exc}")
        self.host_k_buffer, self.host_v_buffer = self.host_pool.buffers
        # A2 PD: memfabric refuses to register DRAM (socType=1), so PD keeps
        # targeting the device KV pool and the fused kernels read a kernel shm
        # pool that is filled lazily from the device KV rows.
        self._mirror_pool = None
        self._mirrored_rows = set()
        self._pd_device_source = None
        logger.info(
            "Sparse KV host buffers: layout=split, CKV=%s, KPE=%s, pool=%s",
            tuple(self.host_k_buffer[0].shape),
            tuple(self.host_v_buffer[0].shape),
            type(self.host_pool).__name__,
        )
        for component, width in zip(
            self.host_pool.buffers, (self.kv_lora_rank, self.qk_rope_head_dim)
        ):
            if len(component) != self.layer_num or any(
                t.ndim != 4
                or t.shape[0] * t.shape[1] != self.host_token_capacity
                or tuple(t.shape[2:]) != (self.head_num, width)
                or t.dtype != self.store_dtype
                or not t.is_contiguous()
                for t in component
            ):
                _bad = [
                    (
                        tuple(t.shape),
                        int(t.shape[0] * t.shape[1]) if t.ndim >= 2 else -1,
                        tuple(t.shape[2:]),
                        str(t.dtype),
                        bool(t.is_contiguous()),
                    )
                    for t in component[:2]
                ]
                raise ValueError(
                    "Sparse split host KV does not match its budget: "
                    f"capacity={self.host_token_capacity} head_num={self.head_num} "
                    f"dtype={self.store_dtype} width={width} samples={_bad}"
                )
        if (
            sum(t.nbytes for component in self.host_pool.buffers for t in component)
            != self.budget.host_kv_bytes
        ):
            raise ValueError("Sparse split host KV bytes do not match its budget.")
        # Log allocation metadata once, before any graph capture or forward.
        logger.info(
            "Sparse split C allocation: capacity=%d layers=%d bytes=%d "
            "ckv_spec=%s rope_spec=%s",
            self.device_cache_size,
            self.layer_num,
            self.budget.device_kv_bytes,
            self.budget.manager_buffers["device_kv_buffer"],
            self.budget.manager_buffers["device_rope_buffer"],
        )
        for layer_idx in range(self.layer_num):
            ckv = self.device_kv_buffer[layer_idx]
            rope = self.device_rope_buffer[layer_idx]
            if ckv.untyped_storage().data_ptr() == rope.untyped_storage().data_ptr():
                raise ValueError("Split HBM components must have independent storage.")
            host_ckv = self.host_k_buffer[layer_idx]
            host_rope = self.host_v_buffer[layer_idx]
            logger.debug(
                "Sparse split layout layer=%d host_ckv_shape=%s host_ckv_stride=%s "
                "host_ckv_registered_ptr=%#x host_rope_shape=%s host_rope_stride=%s "
                "host_rope_registered_ptr=%#x hbm_ckv_shape=%s hbm_ckv_stride=%s "
                "hbm_ckv_storage_ptr=%#x hbm_rope_shape=%s hbm_rope_stride=%s "
                "hbm_rope_storage_ptr=%#x hbm_bytes=%d",
                layer_idx,
                tuple(host_ckv.shape),
                tuple(host_ckv.stride()),
                self.dev_ptr_list[layer_idx],
                tuple(host_rope.shape),
                tuple(host_rope.stride()),
                self.rope_dev_ptr_list[layer_idx],
                tuple(ckv.shape),
                tuple(ckv.stride()),
                ckv.untyped_storage().data_ptr(),
                tuple(rope.shape),
                tuple(rope.stride()),
                rope.untyped_storage().data_ptr(),
                ckv.nbytes + rope.nbytes,
            )
        logger.info(
            "Sparse split HBM verified: start_layer=%d layers=%d C=%d "
            "CKV=%d RoPE=%d independent_storage=True",
            self.start_layer,
            self.layer_num,
            self.device_cache_size,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
        )
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_lim import (
            LIMDecodeAdapter,
        )

        self.lim_adapter = LIMDecodeAdapter(self)

        self._install_req_alloc_hook(req_to_token_pool)

    def _raise_buffer_allocation_error(
        self,
        buffer_name: str,
        exc: Exception,
    ) -> None:
        raise RuntimeError(
            "Failed to allocate sparse KV buffer "
            f"{buffer_name}: req_capacity={self.size}, "
            f"max_context_len={self.max_context_len}, "
            f"sparse_topk={self.sparse_topk}. "
            "The sparse KV request capacity may be too large; set a smaller "
            "--max-running-requests for sparse KV offload."
        ) from exc

    def host_source_indices(self, request_ids, positions):
        """Resolve logical positions through the allocator's shared token map."""
        # Invalid/padded entries are masked by the caller. Clamp only their
        # speculative address calculation, never an active token's mapping.
        rows = request_ids.long().clamp(0, self.actual_request_rows - 1)
        columns = positions.long().clamp(0, self.logical_max_context_len - 1)
        return self.req_to_token_pool.req_to_token[rows, columns].long()

    def reset_requests(self, req_ids: List[int]) -> None:
        if not req_ids:
            return

        req_ids_tensor = torch.tensor(
            req_ids, dtype=torch.long, device=self.device
        ).contiguous()
        for layer_idx in range(self.layer_num):
            self.resident_begin[layer_idx].index_fill_(0, req_ids_tensor, -1)
            self.resident_end[layer_idx].index_fill_(0, req_ids_tensor, -1)
            self.device_slot_map[layer_idx].index_fill_(0, req_ids_tensor, -1)
        self.lim_adapter.reset_requests(req_ids_tensor)

    def copy_sfa_attention(
        self,
        layer,
        query_nope,
        query_rope,
        plan,
        current_inputs,
    ):
        batch = plan.request_safe_slots.numel()
        rows = batch * plan.query_width
        self.lim_adapter.prepare_copy_sfa_metadata(self, plan)
        query_heads = query_nope.shape[1]
        current, positions, valid = current_inputs
        padded_heads = self.fused_attn_out.shape[1]
        if query_nope.shape[1] < padded_heads:
            padding = padded_heads - query_nope.shape[1]
            query_nope = torch.nn.functional.pad(query_nope, (0, 0, 0, padding))
            query_rope = torch.nn.functional.pad(query_rope, (0, 0, 0, padding))
        output = self.fused_attn_out[:rows]
        layer_idx = layer.layer_id - self.start_layer
        cache = self.device_kv_buffer[layer_idx].view(
            -1, 128, self.head_num, self.kv_lora_rank
        )
        rope_cache = self.device_rope_buffer[layer_idx].view(
            -1, 128, self.head_num, self.qk_rope_head_dim
        )
        if self._mirror_pool is not None and self._pd_device_source is not None:
            try:
                _k_dev, _r_dev = self._pd_device_source.get_kv_buffer(layer.layer_id)
                for _b in range(batch):
                    _slot = int(plan.request_safe_slots[_b].item())
                    _key = (layer_idx, _slot)
                    if _key in self._mirrored_rows:
                        continue
                    _seq = int(actual_seq_lengths_kv[_b].item())
                    if _seq <= 0:
                        continue
                    _rows = self.req_to_token_pool.req_to_token[_slot, :_seq].long()
                    _dev_rows = _rows.to(_k_dev.device)
                    _mi_k = self.host_k_buffer[layer_idx].reshape(-1, self.kv_lora_rank)
                    _mi_r = self.host_v_buffer[layer_idx].reshape(-1, self.qk_rope_head_dim)
                    _mi_k[_rows] = _k_dev.reshape(-1, self.kv_lora_rank)[_dev_rows].float().cpu()
                    _mi_r[_rows] = _r_dev.reshape(-1, self.qk_rope_head_dim)[_dev_rows].float().cpu()
                    self._mirrored_rows.add(_key)
            except Exception as _exc:
                print(f"[MIRROR] device copy failed: {_exc}", flush=True)
        fused_scatter_copy_sparse_flash_attention(
            query=query_nope.contiguous(),
            query_rope=query_rope.contiguous(),
            hbm_ckv=cache,
            hbm_rope=rope_cache,
            actual_seq_lengths_query=self.planner_query_ends,
            actual_seq_lengths_kv=self.planner_actual_seq_lengths_kv[:batch],
            num_cache_tokens=self.lim_adapter._pre_cache_sizes[:batch],
            topk_src_ids=plan.source_ids,
            topk_dst_slots=plan.device_slots,
            topk_miss_counts=plan.topk_misses,
            miss_src_ids=plan.miss_sources,
            miss_dst_slots=plan.miss_slots,
            miss_counts=plan.miss_counts,
            hbm_block_table=self.planner_hbm_block_table[:batch],
            dram_block_table=self.lim_adapter.block_table[:batch],
            dram_kv_dev_ptr=self.dev_ptr_list[layer_idx],
            attention_out=output,
            scale_value=layer.scaling,
            operator=self._copy_sfa_operator,
            full_visible=True,
            resident_refresh_tail=plan.query_width > 1,
            current=current,
            positions=positions,
            valid=valid,
            request_slots=plan.request_safe_slots,
            req_to_token=self.req_to_token_pool.req_to_token,
            resident_begin=self.resident_begin[layer_idx],
            resident_end=self.resident_end[layer_idx],
            host_token_capacity=self.host_token_capacity,
            dram_rope_dev_ptr=self.rope_dev_ptr_list[layer_idx],
        )
        return output[:, :query_heads].reshape(rows, -1)

    def _install_req_alloc_hook(self, req_to_token_pool: ReqToTokenPool) -> None:
        # Preserve the target manager's hook when adding the draft manager.
        original_alloc = req_to_token_pool.alloc

        def alloc_with_sparse_reset(reqs: list[Req]) -> Optional[List[int]]:
            newly_allocated = [not req.kv.holds_kv for req in reqs]
            req_pool_indices = original_alloc(reqs)
            if req_pool_indices is not None:
                self.reset_requests(
                    [
                        req_pool_indices[i]
                        for i, is_new in enumerate(newly_allocated)
                        if is_new
                    ]
                )
            return req_pool_indices

        setattr(req_to_token_pool, "alloc", alloc_with_sparse_reset)

    def offload_v2(
        self,
        k: torch.Tensor,
        k_rope: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        """Publish KV to paged host storage and return decode rows for CopySFA."""
        from sglang.kernels.ops.kvcache import prepare_sparse_kv_publication
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.mtp import (
            sparse_query_width,
        )

        layer_idx = layer.layer_id - self.start_layer
        is_prefill = forward_batch.forward_mode.is_extend_without_speculative()
        compact_prefill = is_prefill and (
            sum(forward_batch.extend_seq_lens_cpu[: forward_batch.batch_size])
            == k.shape[0]
        )
        src, dst, positions, valid, current = prepare_sparse_kv_publication(
            k,
            k_rope,
            forward_batch.req_pool_indices,
            forward_batch.seq_lens,
            None if is_prefill else forward_batch.positions,
            forward_batch.out_cache_loc,
            request_rows=self.size,
            context_len=(
                self.max_context_len if is_prefill else self.logical_max_context_len
            ),
            host_capacity=self.host_token_capacity,
            query_width=1 if is_prefill else sparse_query_width(forward_batch),
            extend_seq_lens=forward_batch.extend_seq_lens if is_prefill else None,
            extend_prefix_lens=forward_batch.extend_prefix_lens if is_prefill else None,
            compact_prefill=compact_prefill,
        )
        if self.host_pool.rank == 0:
            self.host_pool.copy_rows(
                (k, k_rope),
                (self.host_k_buffer[layer_idx], self.host_v_buffer[layer_idx]),
                src,
                dst,
                valid,
            )
        self.host_pool.publish()

        if is_prefill:
            # A prefill can rewrite an existing request's host prefix.
            # Invalidate only this layer's resident extent.
            requests = forward_batch.req_pool_indices.to(torch.long)
            self.resident_begin[layer_idx].index_fill_(0, requests, -1)
            self.resident_end[layer_idx].index_fill_(0, requests, -1)

        return current, positions, valid

    def prepare_forward_kv_plan(self, forward_batch, current=None):
        """Use a fixed budgeted workspace on the current compute stream."""
        capacity = self.budget.prefill_workspace_tokens
        if not capacity:
            return None
        prepared = prepare_prefill_gather_rows(
            forward_batch.req_pool_indices_cpu,
            forward_batch.seq_lens_cpu,
        )
        _, total = prepared
        if not total or total > capacity:
            return None
        current_valid = None if current is None else current[2]
        return make_fused_prefill_plan(
            forward_batch,
            self,
            prepared=prepared,
            current_valid=current_valid,
        )

    def get_forward_kv(
        self,
        layer: Union[RadixAttention, int],
        forward_batch: ForwardBatch,
        plan=None,
        current=None,
    ):
        """Gather full request KV from sparse storage as compact TND tensors.

        This helper is intended for the prefill/extend sparse path. It returns
        KV in the same request order as forward_batch.req_pool_indices:
        [req0 tokens][req1 tokens]... . The SFA caller should pair this with
        actual_seq_lengths_kv = cumsum(forward_batch.seq_lens).

        TODO: Add a prefill-resident device KV cache shaped like
        [max_prefill_parallel_reqs, max_prefill_len, nhead, head_dim]. Reuse a
        slot while the same req_id continues chunked prefill, and fully
        overwrite it when a new req_id takes that slot. This mirrors the decode
        device cache idea and avoids repeatedly copying the full prefix KV from
        host for every chunk.
        """
        layer_id = layer.layer_id if hasattr(layer, "layer_id") else int(layer)
        layer_idx = layer_id - self.start_layer
        device = (
            forward_batch.req_pool_indices.device
            if forward_batch.req_pool_indices.device.type == "npu"
            else self.device
        )
        if plan is not None:
            total = plan.total_tokens
            nope = self.prefill_nope[:total]
            rope = self.prefill_rope[:total]
            mapping = None
            if current is not None:
                current_payload, _, _ = current
                mapping = plan.current_mapping
            host_mask = plan.valid if mapping is None else mapping[3]
            self.host_pool.copy_rows(
                (self.host_k_buffer[layer_idx], self.host_v_buffer[layer_idx]),
                (nope, rope),
                plan.source,
                plan.destination,
                host_mask,
            )
            if mapping is not None:
                src, dst, valid, _ = mapping
                for component, output in zip(
                    current_payload,
                    (nope, rope),
                ):
                    unidex_copy_inplace(
                        component,
                        output,
                        src,
                        dst,
                        valid,
                        1,
                        1,
                        block_dim=48,
                    )
            return nope, rope

        req_ids = forward_batch.req_pool_indices.to(device=device, dtype=torch.long)
        seq_lens = forward_batch.seq_lens.to(device=device, dtype=torch.long)

        keep_cpu, total_tokens = prepare_prefill_gather_rows(
            forward_batch.req_pool_indices_cpu,
            forward_batch.seq_lens_cpu,
        )
        if total_tokens == 0:
            empty_nope = torch.empty(
                (0, self.head_num, self.kv_lora_rank),
                dtype=self.store_dtype,
                device=device,
            )
            empty_pe = torch.empty(
                (0, self.head_num, self.qk_rope_head_dim),
                dtype=self.store_dtype,
                device=device,
            )
            return empty_nope, empty_pe

        if keep_cpu.numel() != req_ids.numel():
            keep = keep_cpu.to(device=device, dtype=torch.long, non_blocking=True)
            req_ids = req_ids.index_select(0, keep)
            seq_lens = seq_lens.index_select(0, keep)

        seq_starts = torch.cumsum(seq_lens, dim=0) - seq_lens
        src_req_ids = torch.repeat_interleave(
            req_ids, seq_lens, output_size=total_tokens
        )
        src_seq_starts = torch.repeat_interleave(
            seq_starts, seq_lens, output_size=total_tokens
        )
        token_pos = (
            torch.arange(total_tokens, device=device, dtype=torch.long) - src_seq_starts
        )
        src_index = self.host_source_indices(src_req_ids, token_pos).contiguous()
        dst_index = torch.arange(total_tokens, device=device, dtype=torch.long)
        valid_mask = torch.ones(total_tokens, device=device, dtype=torch.bool)

        outputs = [
            torch.empty(
                (total_tokens, self.head_num, width),
                dtype=self.store_dtype,
                device=device,
            )
            for width in (self.kv_lora_rank, self.qk_rope_head_dim)
        ]
        self.host_pool.copy_rows(
            (self.host_k_buffer[layer_idx], self.host_v_buffer[layer_idx]),
            outputs,
            src_index,
            dst_index,
            valid_mask,
        )
        return tuple(outputs)
