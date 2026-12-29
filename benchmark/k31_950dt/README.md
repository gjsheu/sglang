# Kimi K3.1 Pro on eight Ascend 950DT devices

This benchmark uses a **24-layer** ModelSlim W4A8/MXFP8 checkpoint with
12 local KDA heads, FP32 recurrent state and CANN 9.3.0.P250.
It does not size memory for the full 93-layer checkpoint.

## Prepare the optional operators

From the SGLang checkout, source the CANN and ATB environments. Run the
following in Bash. Patch a temporary copy of the CANN Python
package after checking both FlashKDA modules. Stock CANN still validates each eager call.

```bash
set -e
src=/usr/local/Ascend/cann-9.3.0.P250/python/site-packages/cann_ops_transformer
overlay=$(mktemp -d)
cp -a "$src" "$overlay/cann_ops_transformer"
(
  cd "$overlay/cann_ops_transformer/ops/attention/flash_kda/op_dsl/arch35"
  sha256sum -c - <<'EOF'
66ee47ca4847f03dd1b7fa2cd697b0a23e2db36540dcd4c88af3f1a50478f614  flash_kda.py
e6742ac3434c8b63cf545a17144695a8aaacf6325d0b4b1675fe35e6a99cca4a  flash_kda_metadata.py
EOF
)
patch -d "$overlay/cann_ops_transformer" -p1 < benchmark/k31_950dt/flash_kda_eager.patch
export PYTHONPATH="$PWD/python:$overlay:${PYTHONPATH:-}"
export SGLANG_ASCEND_FLASH_KDA=1
```

For single-token decode, install [FLA NPU MegaRecurrentKda](https://github.com/flashserve/flash-linear-attention-npu/pull/1541)
for ascend950 and activate its Python, OPP and shared library paths.
The tested revision was `f0c669e1dd2552d3fd66ed9bf43812b14f34de0d`.
The operator returns replay vectors. SGLang applies them to the active
SSM slots after each step. Omit the decode switch below without this build.

## Serve the 64K input benchmark

Each of eight ranks receives at most 65,536 / 8 = 8,192 rows here.
The MegaMoE bound is per rank. Leave it unset for other layouts unless
you know the maximum local shard size. Exceeding it raises an error.

The following three optimizations are opt-in. Restart the server after
changing any of these flags.

- `SGLANG_ASCEND_K3_OPROJ_RS` fuses the BF16 attention output projection
  and TP8 reduce-scatter on the 23 sparse layers during full 65,536-row
  eager prefill. It uses `torch_npu.npu_quant_mm_reduce_scatter`. Shorter
  batches and decode keep the standard projection.
- `SGLANG_ASCEND_DSA_BALANCE_INDEXER` partitions prefill indexer queries
  by cumulative KV length. An all-to-all exchange restores equal row
  shards for sparse attention. Keep context parallelism disabled here.
- `SGLANG_ASCEND_K3_PACK_MLA` makes the absorbed K and V projection weights
  contiguous at load time for Ascend batched matrix multiplication.

```bash
model=/work/Kimi-K3.1-Pro
export SGLANG_ASCEND_K3_OPROJ_RS=1
export SGLANG_ASCEND_DSA_BALANCE_INDEXER=1
export SGLANG_ASCEND_K3_PACK_MLA=1
export SGLANG_USE_ASCEND_MEGA_KDA=1 SGLANG_K3_SP_ATTN_RES=1
export SGLANG_SET_CPU_AFFINITY=1 SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_NPU_USE_FLASH_MLA=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=0
export SGLANG_ASCEND_MEGAMOE_PREFILL_CAP=8192
export GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo TP_SOCKET_IFNAME=lo
export HCCL_BUFFSIZE=500 DEEPEP_HCCL_BUFFSIZE=1800 HCCL_OP_EXPANSION_MODE=CCU_SCHED
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export TORCH_USE_RTLD_GLOBAL=1
sglang serve --model-path "$model" --tokenizer-path "$model" --trust-remote-code \
  --device npu --attention-backend ascend --quantization modelslim --tp-size 8 \
  --enable-dense-mlp-attn-tp --enable-attn-tp-input-scattered \
  --page-size 128 --kv-cache-dtype fp8_e4m3 --disable-radix-cache \
  --mem-fraction-static 0.618 --context-length 69632 --chunked-prefill-size 65536 \
  --max-running-requests 32 --max-mamba-cache-size 32 --cuda-graph-max-bs-decode 32 \
  --moe-a2a-backend ascend_ops \
  --moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency"}' \
  --no-weight-loader-prefetch-checkpoints --model-loader-extra-config '{"enable_multithread_load":true}' \
  --reasoning-parser kimi_k3 --pre-warm-nccl --skip-server-warmup --host 127.0.0.1 --port 8000
```
