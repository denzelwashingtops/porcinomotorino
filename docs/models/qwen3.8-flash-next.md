# Qwen3.8 Flash-Next on 4 MI50s

Qwen3.8 Flash-Next: a mixture of experts with hyper-connections, Gated DeltaNet and sparse
attention, plus a vision tower. It runs on 4 MI50 32 GB cards with its MTP head as the drafter
in three profiles:

- **IQ3_S 256K profile (Porcino Motorino)**: 3-bit i-quant (~78 GB), full 256K context + MTP +
  vision, 91.0 tok/s plain decode, 139-143 tok/s with MTP (122 tok/s in Web UI `temp=0.8`
  chat), 1,638-1,698 tok/s prompt processing.
- **UD-Q4_K_XL decode profile (Castagna Veloce)**: 4-bit K-quant (~111 GB), 32K context,
  119.0 tok/s with MTP (79.5 plain), 1,939 tok/s prompt processing.
- **UD-Q4_K_XL prefill profile (Castagna Veloce)**: layer split for long prompts at 4 bits,
  2,615 tok/s prompt processing, 79.1 tok/s with MTP (52.3 plain).

## IQ3_S 256K profile (Porcino Motorino)

| | |
| --- | --- |
| Cards | 4x MI50 32 GB (two TP2 pairs, tested on a PCIe Gen3 x4 riser) |
| Weights | [SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF): `IQ3_S/` (78.09 GiB, 2 split files), `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, `mmproj-Qwen3.8-Flash-Next-BF16.gguf` |
| Speed | `llama-bench` (`-ub 320`): **1,638 tok/s** pp2048 (**1,672** with `split 21,27`, **1,698** at `-ub 512`), **91.0 tok/s** plain decode (`tg128`). `llama-server` (`-c 262144` + MTP + vision): **139.2-142.9 tok/s** greedy (`22.4 ms/step`), **122.0 tok/s** Web UI `temp=0.8` chat (`22.1 ms/step`), **1,036 tok/s** 8-prompt avg (**1,070 tok/s** 2,930-tok prompt at `-ub 512`). |
| Context | 256K (`-c 262144`) |

> Built and tested specifically for SC117's `IQ3_S` GSQ quant. Other Qwen3.8 Flash-Next GGUFs
> work too (unmatched tensor types fall back cleanly) and still gain from the prefill fusions,
> INT8/BF16 P2P all-reduces, GDN/sampler paths, and grouped prefill MoE tiles; hitting the full
> persistent i-quant decode path (`GGML_CUDA_HCP_MOE_IQ=1`) requires `IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`
> gate/up experts paired with `IQ4_NL`/`Q2_0` down experts, `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`BF16`
> early projections, and `Q8_0` output projections.

### Download & Launch

```sh
hf download SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF \
  --include "IQ3_S/*" "mtp-Qwen3.8-Flash-Next-Q8_0.gguf" "mmproj-Qwen3.8-Flash-Next-BF16.gguf" \
  --local-dir models/QFNAb
./serve-qfn.sh
```

Equivalent raw command:

```sh
HIP_VISIBLE_DEVICES=0,1,2,3 LLAMA_TP_GROUP=2 LLAMA_TP_LAYER_SPLIT=23,25 \
GGML_CUDA_VIRTUAL_PER_GPU=1 GGML_CUDA_HC_PERSIST=4 GGML_CUDA_HCP_AR=1 GGML_CUDA_HCP_INJ=1 \
GGML_CUDA_DISABLE_GRAPHS=1 LLAMA_MTP_DRAFT_VOCAB=98304 LLAMA_CKPT_LAST_VERIFY=1 \
LLAMA_HC_Q8=1 LLAMA_BF16_F32=1 LLAMA_SHEXP_Q8=1 GGML_CUDA_HCP_MOE_IQ=1 GGML_CUDA_AR_P2P_PULL=1 GGML_CUDA_HCP_EARLY_Q=1 \
GGML_CUDA_HCP_OUT_FUSE=1 GGML_GDN_CONV_FAST=1 LLAMA_FAST_SAMPLE=1 \
GGML_CUDA_GCN_Q6K_MV=1 LLAMA_QWEN4_HEAD_FUSE=1 LLAMA_HC_HEAD_Q8=2 GGML_CUDA_GCN_BF16_MV=1 GGML_GDN_DEC_NT=1 GGML_CUDA_HCP_AR_BF16=1 \
GGML_META_GRAPH_OPT=1 GGML_CUDA_TOPK_MOE_PREFILL=1 GGML_CUDA_SHEXP_GATE_FUSE=2 GGML_CUDA_AR_P2P_INT8=2 \
GGML_CUDA_GCN_KQ_MOE_IQ2S_BN16=1 GGML_CUDA_GCN_KQ_MOE_FUSE_GU=1 GGML_CUDA_GCN_Q8_V4=1 GGML_CUDA_GCN_Q8_64=1 \
GGML_CUDA_GCN_MOE_OUT16=1 LLAMA_SPEC_REJ_SAMPLE=1 \
./build/bin/llama-server \
  -m models/QFNAb/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf \
  -ngl 999 -fa on -sm tensor -b 2048 -ub 320 -c 262144 --jinja -np 1 \
  -md models/QFNAb/mtp-Qwen3.8-Flash-Next-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-ngl 999 \
  --mmproj models/QFNAb/mmproj-Qwen3.8-Flash-Next-BF16.gguf --image-max-tokens 2048 \
  --chat-template-kwargs '{"reasoning_effort":"xhigh"}' --reasoning-budget -1 \
  --host 0.0.0.0 --port 8080
```

### Porcino Motorino switch reference

All switches below default to off (`0`).

#### Exact switches (bit-identical or F32 rounding only)

| Switch | What it does | Notes |
| --- | --- | --- |
| `LLAMA_BF16_F32=1` | Load-time BF16 -> F32 conversion for small qwen4exp HC weights. | Exact. Required for `GGML_CUDA_HCP_MOE_IQ=1`. |
| `GGML_CUDA_HCP_MOE_IQ=1` | Persistent i-quant routed-expert stage (`hc_persist_moe_iq_kernel`, 0 spills at `T=1..4`). | Requires `LLAMA_TP_GROUP=2` and the 3 loader switches (`LLAMA_HC_Q8`, `LLAMA_BF16_F32`, `LLAMA_SHEXP_Q8`). |
| `GGML_CUDA_HCP_EARLY_Q=1` | Native `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`BF16` early projections in `hc_persist_early_iq_kernel`. | `tg128` +12.2%, MTP server +13.4%. |
| `GGML_CUDA_HCP_OUT_FUSE=1` | Fused GDN gated norm / Attn gate + `Q8_0` output GEMV + `float4` P2P push (`=2` skips push). | `tg128` +1.3 tok/s, MTP `-0.59 ms/step`. |
| `GGML_GDN_CONV_FAST=1` | Skip false-positive deferred-state barriers + coalesced LDS staging for GDN conv decode. | Exact (100.000% same top-1, 8/8 identical outputs). |
| `GGML_GDN_DEC_NT=1` | Compact LDS + non-temporal rollback-state stores for `T=2..4` GDN verify recurrence. | Exact (`0.000000` KLD). |
| `LLAMA_FAST_SAMPLE=1` | Chunked argmax (`temp <= 0`) and min-heap top-k (`top_k <= 256`) on CPU verify sampling. | Bit-identical greedy and non-greedy outputs; stays active with `reasoning_control: true` unless budget forcing is triggered. |
| `LLAMA_SPEC_REJ_SAMPLE=1` | Lossless speculative rejection sampling for `temp > 0` (`min(1, p/q)` accept, `max(0, p - q)` residual resample). | Exact target distribution; Web UI `temp=0.8` chat `108.6 -> 122.0 tok/s` (`48.7% -> 56.3%` acceptance). |
| `GGML_CUDA_GCN_Q6K_MV=1` | Coalesced `Q6_K` large-M decode matvec (`N=1..4`, 0 spills) for the LM head. | Exact (`0.000001` KLD, 100.000% same top-1). |
| `GGML_CUDA_GCN_BF16_MV=1` | LDS-staged coalesced `BF16` decode matvec for `blk.1` PLE projections. | `-0.22 ms/step` on MTP verify. |
| `LLAMA_QWEN4_HEAD_FUSE=1` | Fuse `model.hc_head` and `nextn.hc_head` into `hc-persist`, skip identity `inp_out_ids`. | Pair with `LLAMA_HC_HEAD_Q8=2`. |
| `GGML_CUDA_AR_P2P_PULL=1` | Pull-mode P2P AllReduce for payloads > 128 KB (reads instead of peer writes). | Bit-identical to push; faster on slow P2P-write PCIe roots. |
| `GGML_META_GRAPH_OPT=1` | Forward `graph_optimize` through `ggml-backend-meta`, enabling `moe_weighted_reduction` under `-sm tensor`. | Exact (`pp2048` +24 tok/s). |
| `GGML_CUDA_TOPK_MOE_PREFILL=1` | Add `logits/bias -> weights` alloc deps so `topk_moe_sorted_gcn` fuses on prefill batches. | Exact (`pp2048` +13 tok/s). |
| `GGML_CUDA_SHEXP_GATE_FUSE=2` | `float4` vectorized `shexp_gate_add` fusion up to `N <= 2048`. | `pp2048` +5 tok/s. |
| `GGML_CUDA_GCN_KQ_MOE_IQ2S_BN16=1` | `BN=16` (14.8 KiB LDS, 4 blocks/CU) prefill MoE tile for `IQ2_S` experts. | Exact (`pp2048` +14 tok/s). |
| `GGML_CUDA_GCN_KQ_MOE_FUSE_GU=1` | Single-launch fused gate/up prefill MoE kernel for `IQ2_S` (`BN=16`, 51 VGPRs, 0 spills, 4 blocks/CU). | Exact (`pp2048` +5 tok/s). |
| `GGML_CUDA_GCN_Q8_V4=1` | Route `M >= 1024` `Q8_0` prefill matmuls (`ssm_out`/`wo`) to `gcn_kq4_gemm<Q8_0>`. | Use `=2` to route all `Q8_0` at `-ub 512`. |
| `GGML_CUDA_GCN_Q8_64=1` | Zero-spill `64x64` `gcn_q8_gemm64<MIX>` tile (83 VGPRs, 3 blocks/CU, exact fit on `M=320`) for HC down/up and shared-expert `Q8_0` prefill GEMMs (`=2` GEMM only, `=3` `hc_up` mix only). | Exact (`pp2048` +44.5 tok/s). |
| `LLAMA_TP_LAYER_SPLIT=23,25` | Assigns `24` target layers to Pair 0 and `24+out` to Pair 1. | Best for MTP server (`+19 tok/s` on 2,930-tok prompts); use `21,27` (`22/26+out`) without MTP. |

#### Approximate switches (minor rounding / quantized wire, KLD-verified)

| Switch | What it does | Measured quality impact |
| --- | --- | --- |
| `LLAMA_HC_Q8=1` | Re-rounds HC down/up weights to `Q8_0` at load so `hc-persist` engages. | Combined decode switches (`CHUNKS=8 -b 4`): PPL ratio `1.00053 +- 0.00728`, `Same top-1 = 93.58%`. |
| `LLAMA_SHEXP_Q8=1` | Re-rounds shared-expert gate/up to `Q8_0` at load (use with `LLAMA_HC_Q8=1`). | Included in the decode KLD check above. |
| `LLAMA_HC_HEAD_Q8=2` | Converts `output_hc_down/up` BF16 -> `Q8_0` and MTP `blk.48` `hc_inject` `Q8_0` -> F32. | Included in the decode KLD check above. |
| `GGML_CUDA_HCP_AR_BF16=1` | BF16 P2P AllReduce wire inside `hc-persist` (`23.9 -> 14.7 us` on Gen3 x4). | Included in the decode KLD check above (`-0.52 ms/step` verify). |
| `GGML_CUDA_GCN_MOE_OUT16=1` | F16 in-place MoE down output directly into `moe_weighted_reduction_f16in<10>`. | `CHUNKS=12 -b 512` (with BF16 AR wire): PPL ratio `1.00250 +- 0.00552`, `Same top-1 = 92.58%`. |
| `GGML_CUDA_AR_P2P_INT8=2` | Block-16 `INT8` P2P pull wire for large F32 prefill AllReduce (`1.125 B/elem`, `-43.75%` PCIe bytes). `=1` uses block-32 (`1.0625 B/elem`). | `=2` (`CHUNKS=12 -b 512`): PPL ratio `1.00130 +- 0.00622` (isolated vs BF16: `1.00138`), `Same top-1 = 92.48%` (`+83 tok/s` pp2048). `=1` adds `+6.5 tok/s` more but drifts PPL to `1.00825`. |

---

## UD-Q4_K_XL profiles (Castagna Veloce upstream)

| | |
| --- | --- |
| Cards | 4 |
| Weights | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/38bb39ee97821de2c9009abb7e93950eec396e66) at revision `38bb39ee`: `UD-Q4_K_XL/` (111 GB, 4 files), `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (2.8 GB), `mmproj-F16.gguf` |
| Speed | Decode profile: 1,939 tok/s prompt processing; 119.0 tok/s with MTP, 79.5 plain. Prefill profile: 2,615 tok/s prompt processing; 79.1 tok/s with MTP, 52.3 plain ([benchmarks](../BENCHMARKS.md)) |
| Context | 32K by default |

## Download

```sh
hf download unsloth/Qwen3.8-Flash-Next-GGUF --revision 38bb39ee97821de2c9009abb7e93950eec396e66 \
  --include "UD-Q4_K_XL/*" "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" "mmproj-F16.gguf" \
  --local-dir models/Qwen3.8-Flash-Next-GGUF
```

## Decode profile (chat, agents)

The 4 cards run as two tensor-parallel pairs, with persistent kernels for the
hyper-connection and MoE steps: 119.0 tok/s with MTP (79.5 plain) and 1,939 tok/s prompt
processing.

```sh
HIP_VISIBLE_DEVICES=0,1,2,3 LLAMA_TP_GROUP=2 \
GGML_CUDA_VIRTUAL_PER_GPU=1 GGML_CUDA_HC_PERSIST=4 GGML_CUDA_HCP_AR=1 GGML_CUDA_HCP_INJ=1 \
GGML_CUDA_DISABLE_GRAPHS=1 LLAMA_MTP_DRAFT_VOCAB=98304 LLAMA_CKPT_LAST_VERIFY=1 \
./build/bin/llama-server \
  -m models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  -ngl 999 -fa on -sm tensor -b 2048 -ub 320 -c 32768 --jinja -np 1 \
  -md models/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-ngl 999 \
  --host 0.0.0.0 --port 8080
```

| Setting | Why |
| --- | --- |
| `LLAMA_TP_GROUP=2` | Two tensor-parallel pairs with the layers pipelined across them ([tensor-parallel pairs](../../README.md#tensor-parallel-pairs)). |
| `GGML_CUDA_VIRTUAL_PER_GPU=1` | One pipeline stage per card; the build default of several helps only prompt processing. |
| `GGML_CUDA_HC_PERSIST=4` | Persistent kernels for the hyper-connection and MoE steps of each layer. |
| `GGML_CUDA_HCP_AR=1` | The all-reduce of each pair fused into those kernels. |
| `GGML_CUDA_HCP_INJ=1` | The hyper-connection inject step fused as well. It is correct with pairs only, so never combine it with `LLAMA_TP_GROUP=4`. |
| `GGML_CUDA_DISABLE_GRAPHS=1` | HIP graphs off: +4% plain decoding and +2% with MTP for this model. |
| `LLAMA_MTP_DRAFT_VOCAB=98304` | The drafter scores only the first 96K token ids, split across each pair. BPE order puts the common tokens first, and the target still checks every draft against the full vocabulary. |

## Prefill profile (long prompts, documents)

Layer split over the 4 cards with large batches: 2,615 tok/s on a 2,048-token prompt, and
79.1 tok/s with MTP (52.3 plain). Pick it for long prompts and documents; pick the decode
profile when answers are long compared with the prompts. Like every prompt-processing figure
here, the 2,615 tok/s is measured without the drafter loaded.

```sh
HIP_VISIBLE_DEVICES=0,1,2,3 \
LLAMA_MTP_DRAFT_VOCAB=98304 LLAMA_GRAPH_CACHE2=0 LLAMA_CKPT_LAST_VERIFY=1 \
./build/bin/llama-server \
  -m models/Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  -ngl 999 -fa on -sm layer -b 2048 -ub 320 -c 32768 --jinja -np 1 \
  -md models/Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-ngl 999 \
  --host 0.0.0.0 --port 8080
```

`LLAMA_GRAPH_CACHE2=0` turns off the drafter's second graph slot, which trades a little
decoding speed for faster prompt processing in this profile. Loading the drafter costs about
8% of prompt-processing speed (measured on an earlier build). For the fastest possible
prompts, drop `-md` and the `--spec-*` arguments, at the price of 52 tok/s decoding.

## Notes

- For images, add `--mmproj models/Qwen3.8-Flash-Next-GGUF/mmproj-F16.gguf`. Images work in
  both profiles with MTP on (last checked 2026-10-02).
- Qwen thinks by default. Use `"chat_template_kwargs": {"enable_thinking": false}` for
  direct answers.
