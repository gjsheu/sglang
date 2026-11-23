# A2 HiSparse PD adaptation

Validated base: `0ea5775c1f2a0a19f5ed4985a494836d56063f21` from McZyWu/sgl-sglang.
The python files replace paths in that base, not this repository root. Apply a2-hisparse-pd.patch with git apply to a clean checkout of that base.

Changes: 2 MiB aligned kernel shared host KV; allocator DVA registration with MemFabric; fail-fast transfer registration; allocator-consistent host capacity; single-node PD bootstrap address fix; optional canonical full-KV ordering; deployment bootstrap/environment settings.

Requires corresponding MemFabric A2 DVA changes and compatible sgl-kernel-npu. Validated on two Ascend 910B3 nodes, CANN 9.1.0, full 78-layer GLM-5.2 W4A8, TP8/EP8/DP1, P sparse off and D sparse on. Token comparisons used PyTorch/HCCL deterministic mode and SGLANG_NPU_DSA_CANONICAL_FULL_KV_ORDER=1.

Cross-node KV write/NPU readback passed. Latest 16K-pool test matched 7 requests / 224 tokens. Earlier broader PD suite matched 11/12 cases, with one long-decode first-token difference. This is not comprehensive accuracy certification.

16K pool: sparse mode used slightly more process memory and was 5-8% slower in the small sample. 32K pool: sparse served 16K/28K inputs; non-sparse D failed HCCL memory allocation during warmup, so no performance comparison is available.

Use checkpoint chat templates for instruction requests. Raw /generate text may repeat prompts; chat with enable_thinking=false returned normal answers. Default thinking can exhaust short output limits.

Runtime logs, models, backups and credentials are excluded.
