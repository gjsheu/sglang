# A2 (Ascend 910B) PD-disaggregation / hisparse port

Port of the A2 fixes developed on top of the internal tree
`sglang 0.5.20.dev765+g9c8d4641f`.  The files under `python/` are drop-in
replacements for the same paths in that tree.

Do **not** copy them into an older sglang release: the surrounding APIs
(`fused_manager`, `memfabric_pool`, `DVA_REGISTRY`) exist only in the
internal hisparse tree.

## What each change is for

### 1. `python/sglang/srt/disaggregation/ascend/transfer_engine.py`
* adds a module-level `DVA_REGISTRY`;
* after a successful `batch_register_memory`, queries
  `TransferEngine.get_dva(ptr, len)` (memfabric PR #1723) for every block and
  records `hva -> dva`;
* logs `[XDVA] entries=...`.

Why: on A2 the device address of a registered host block can only be obtained
from memfabric after registration; the fused attention kernels need it.

### 2. `.../sparsity_driven_kv_offload/memfabric_pool.py`
* allocates the pool through `offload.malloc(...)` (a pool allocation, not an
  ACL-pinned `empty`), so memfabric can hand out a device address;
* stores `self.dev_ptrs` from `offload.get_dva(tensor.data_ptr())`;
* gives every rank the same `config.alloc_size`;
* logs `[POOLDBG]`.

### 3. `.../sparsity_driven_kv_offload/fused_manager.py`
* decode on A2 uses `ShmSplitKVPool` (kernel shm, readable by AIV/MTE);
* registers the allocator DVA with memfabric through
  `offload.register_dva(ptr, size, dva)` and fills `dev_ptr_list` from it;
* prefers `DVA_REGISTRY` when the PD engine already registered the pool;
* `_a2_pd` is inferred from `ASCEND_MF_TRANSFER_PROTOCOL=device_rdma` as well
  as `HISPARSE_A2_PD=1`;
* logs `[ENTER_A2PD]`, `[MFREG]`, `[DEVMAP]`.

### 4. `.../sparsity_driven_kv_offload/fused_budget.py`
* optional `HISPARSE_HOST_TOKENS` clamp on `host_token_capacity`.
  Default `0` = disabled.  Needed when the host KV pool would otherwise be
  sized from the device KV pages (on GLM-5.2 that is ~375 GB/rank, which the
  host shm allocator cannot reserve).

## Removed on purpose

* `distributed/bootstrap.py` `_a2_force_gloo_ifname()` - did not fix the
  multi-node Gloo rendezvous, dropped.
* `environ.py` `SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=False` - only needed
  for the layer-truncated test model, dropped.
