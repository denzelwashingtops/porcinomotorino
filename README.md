# Porcino Motorino: Qwen3.8 Flash-Next IQ3_S on AMD Instinct MI50

<p align="center">
  <img src="assets/PorcinoMotorino.png" alt="Porcino Motorino logo" width="520">
</p>

Porcino Motorino is a fork of [Castagna Veloce](https://github.com/benpeterson40/castagna-veloce)
(itself a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp)) built for running
**Qwen3.8 Flash-Next at 3 bits (`IQ3_S`, ~78 GiB)** with **256K context, MTP speculative
decoding, and vision** on **4x AMD Instinct MI50 (`gfx906`, 32 GB)** over plain PCIe,
including bifurcated PCIe Gen3 x4 risers.

Upstream Castagna Veloce tuned Qwen3.8 Flash-Next's persistent kernels for 4-bit K-quant
weights (`UD-Q4_K_XL`, 111 GiB, 32K context). Dropping to an `IQ3_S` i-quant frees ~33 GiB
of HBM2 for a full 256K context window on 4 cards, but fell off the persistent decode and
grouped prefill fast paths (~42 tok/s AR decode, ~1,257 tok/s pp2048). Porcino Motorino
adds native `gfx906` i-quant MoE kernels, persistent megakernel extensions, prefill graph
fusions, lossless speculative rejection sampling, and compressed PCIe P2P all-reduces to
bring `IQ3_S` to **91 tok/s AR**, **139-143 tok/s with MTP** (**122 tok/s** in Web UI chat
at `temp=0.8`), and **1,638-1,698 tok/s prompt processing**.

Every new optimization is opt-in via environment variables (off by default), so all existing
[Castagna Veloce models and guides](docs/models/README.md) continue to work unchanged.

**Quant compatibility:** Porcino Motorino was built and tested specifically around
[SC117's Qwen3.8 Flash-Next `IQ3_S` GSQ](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF)
quant. Other Qwen3.8 Flash-Next GGUFs run safely too (every kernel falls back cleanly when a
tensor type does not match) and still benefit from the prefill graph fusions, INT8/BF16 P2P
all-reduces, GDN/sampler optimizations, and grouped prefill MoE tiles (`IQ2_XS`, `IQ2_XXS`,
`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_0`, `Q2_K`, `Q4_K`, `Q5_K`). To hit the
full persistent decode fast path (`GGML_CUDA_HCP_MOE_IQ=1`, `GGML_CUDA_HCP_EARLY_Q=1`,
`GGML_CUDA_HCP_OUT_FUSE=1`), a quant needs `IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS` routed gate/up
experts paired with `IQ4_NL`/`Q2_0` down experts (or upstream `Q4_K`/`Q5_K`/`Q8_0` gate/up
with `Q5_1`/`Q8_0` down), `Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`BF16` early projections, and
`Q8_0` output projections.

## Headline results (4x MI50, Qwen3.8 Flash-Next IQ3_S)

Measured on 4x AMD Instinct MI50 32 GB (`gfx906`), `LLAMA_TP_GROUP=2` (two TP2 pairs), on a
PCIe Gen4 slot bifurcated through a **PCIe Gen3 x4 riser** (~8.9 GB/s aggregate two-pair P2P),
with `Qwen3.8-Flash-Next` `IQ3_S` (78.09 GiB, 512 experts, top-10) + `MTP Q8_0` + `mmproj BF16`:

| Benchmark | Castagna Veloce | Porcino Motorino | Gain |
| --- | ---: | ---: | ---: |
| Plain decode (`tg128`, `-ub 320`) | 42.5 t/s | **91.0 t/s** | **2.14x (+114%)** |
| MTP decode (server, greedy, `-c 262144`) | ~95.0 t/s* | **139.2-142.9 t/s** | **+47-50%** (`22.4 ms/step`) |
| MTP chat (Web UI, `temp=0.8`) | 108.6 t/s*** | **122.0 t/s** | **+12.3%** (`22.1 ms/step`) |
| Prefill (`pp2048`, `-ub 320`) | 1,256.6 t/s | **1,637.5 t/s** | **+30.3%** |
| Prefill (`pp2048`, `-ub 320`, `21,27`) | 1,256.6 t/s | **1,671.7 t/s** | **+33.0%** |
| Prefill (`pp2048`, `-ub 512`, `21,27`) | - | **1,698.2 t/s** | **+35.1%** |
| MTP prompt (server, `-c 262144`) | 912 t/s** | **1,036 t/s** | **+13.6%** (`1,070` at `-ub 512`) |

\* After initial i-quant load switches (`0398ae176`, `31.6 ms/step`). \*\* Before prefill passes (`236266145`). \*\*\* Same server before `LLAMA_SPEC_REJ_SAMPLE=1` and `LLAMA_FAST_SAMPLE` reasoning-budget fix (5-prompt Web UI suite, `temp=0.8`, `top_k=40`, `top_p=0.95`, `min_p=0.05`, `reasoning_control=true`).

Quality (`llama-perplexity` KLD, 12 chunks `-b 512`):
- Prefill (`INT8=2` + `F32_SPLITK` + `FUSE_GU=1` + `Q8_64=1` vs previous `INT8=2` prefill):
  `PPL(Q)/PPL(base) = 0.99835 +- 0.00552`, `Same top-1 = 92.61%` (block-16 `INT8` wire vs
  `236266145` baseline: `1.00130 +- 0.00622`).
- Decode/verify (`-b 4`, 4 chunks): `Mean KLD = 0.000000`, `Same top-1 = 100.000%` for the
  prefill additions; overall decode switches verified at `PPL ratio = 1.00053 +- 0.00728`;
  `LLAMA_SPEC_REJ_SAMPLE=1` preserves the exact target sampling distribution (`min(1, p/q)`
  acceptance with residual resampling `max(0, p - q)`).

## Quickstart

### 1. Build

Supported setup: Ubuntu 26.04 LTS with ROCm 7.1 (`gfx906`), HIP 7.1, LLVM/Clang 21.

```sh
sudo apt install build-essential cmake git hipcc libamdhip64-dev libhipblas-dev librocblas-dev \
  rocm-device-libs-21 rocminfo rocm-smi
git clone https://github.com/denzelwashingtops/porcinomotorino
cd porcinomotorino
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGPU_TARGETS=gfx906 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_HIP_NO_VMM=ON -DGGML_HIP_GRAPHS=ON -DGGML_CUDA_FA=ON \
  -DGGML_SCHED_MAX_COPIES=8 -DLLAMA_CURL=OFF
cmake --build build -j --target llama-server llama-cli llama-bench llama-perplexity
rocminfo | grep -c gfx906   # should print 4
```

Your user needs access to `/dev/kfd` and `/dev/dri/renderD*` (`render` and `video` groups).
If CMake picks the wrong compiler, pass `-DCMAKE_HIP_COMPILER=/usr/lib/llvm-21/bin/clang++`.

### 2. Download weights

Download the `IQ3_S` GGUF, MTP `Q8_0` drafter, and vision `mmproj` from
[SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF):

```sh
pip install -U huggingface_hub   # provides the hf command
hf download SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF \
  --include "IQ3_S/*" "mtp-Qwen3.8-Flash-Next-Q8_0.gguf" "mmproj-Qwen3.8-Flash-Next-BF16.gguf" \
  --local-dir models/QFNAb
```

[`serve-qfn.sh`](serve-qfn.sh) auto-detects both this flat download layout and
`MTP/` / `VISION/` subfolders under `models/QFNAb/`:

```text
models/QFNAb/
  IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf (+ part 2)
  mtp-Qwen3.8-Flash-Next-Q8_0.gguf      (or MTP/mtp-*.gguf)
  mmproj-Qwen3.8-Flash-Next-BF16.gguf   (or VISION/mmproj-*.gguf)
```

### 3. Serve

Run [`serve-qfn.sh`](serve-qfn.sh) from the repository root:

```sh
./serve-qfn.sh
```

Useful overrides:

```sh
CTX=65536 PORT=8081 ./serve-qfn.sh          # smaller context / different port
MODEL_DIR=/mnt/models/QFNAb ./serve-qfn.sh  # custom model directory
DRAFT=none ./serve-qfn.sh                   # disable MTP speculative decoding (auto-switches split to 21,27)
MMPROJ=none ./serve-qfn.sh                  # disable vision projector
AR_INT8=0 ./serve-qfn.sh                    # use BF16 prefill P2P wire instead of block-16 INT8
UBATCH=512 ./serve-qfn.sh                   # faster long-prompt prefill (>= 2K tok, +2 GB VRAM/GPU)
DRY_RUN=1 ./serve-qfn.sh                    # inspect the resolved env + command without launching
```

Test via the OpenAI-compatible API (Web UI is at `http://localhost:8080`):

```sh
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Say something"}]}'
```

## What's new in Porcino Motorino

All changes live in 18 commits on top of Castagna Veloce (`3483d4627`). See the
[Qwen3.8 Flash-Next guide](docs/models/qwen3.8-flash-next.md) for the full environment-variable
reference (including which switches are exact vs slightly lossy).

### 1. Native `gfx906` i-quant MoE kernels (`IQ3_S`, `IQ2_S`, `IQ4_NL`, `Q2_0`)
- **Grouped prefill GEMM tiles** (`gcn-q8-gemm.cu`): added `IQ3_S`, `IQ2_S`, `IQ4_NL`, and
  `Q2_0` to `gcn_kq4_gemm`, plus an opt-in `BN=16` tile for `IQ2_S` (`GGML_CUDA_GCN_KQ_MOE_IQ2S_BN16=1`,
  fitting 4 blocks/CU instead of 3), fused `IQ2_S` gate/up (`GGML_CUDA_GCN_KQ_MOE_FUSE_GU=1`,
  51 VGPRs, 0 spills), and F16 in-place MoE down output directly into
  `moe_weighted_reduction_f16in<10>` (`GGML_CUDA_GCN_MOE_OUT16=1`).
- **Coalesced decode kernels** (`moe-vec.cu`, `moe-iq.cuh`): added `IQ3_S`, `IQ2_S`, `IQ4_NL`,
  and `Q2_0` to `moe_coal_iq`, and routed 1-2 token `IQ3_S`/`IQ2_S` decode off the flat grid.

### 2. Persistent decode megakernel extensions (`hc-persist.cu`, `moe-iq.cuh`)
- **48/48 layers on the persistent path** (`qwen4exp.cpp`, `llama-model-loader.cpp`): fixed
  Layer 0's `res_hc` expansion ordering so Layer 1 PLE conv nodes do not break Layer 0 MoE
  fusion, and added load-time conversions (`LLAMA_HC_Q8=1`, `LLAMA_BF16_F32=1`,
  `LLAMA_SHEXP_Q8=1`, `LLAMA_HC_HEAD_Q8=2`) so hyper-connections, shared experts, and output
  heads stay on the persistent path.
- **Persistent i-quant MoE & native early projections**: `GGML_CUDA_HCP_MOE_IQ=1` runs routed
  i-quant experts inside `hc-persist` via a dedicated zero-spill compile-time kernel
  (`hc_persist_moe_iq_kernel`, 0 spills across `T=1..4`). `GGML_CUDA_HCP_EARLY_Q=1` adds
  native `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`BF16` early projections in a split zero-spill kernel
  (`hc_persist_early_iq_kernel`).
- **Fused output & head stages**: `GGML_CUDA_HCP_OUT_FUSE=1` fuses GDN gated norm / Attn gate
  + `Q8_0` output GEMV + `float4` P2P AllReduce push; `LLAMA_QWEN4_HEAD_FUSE=1` fuses
  `model.hc_head`, `nextn.hc_head`, and MTP `blk.48` into `hc-persist`.

### 3. Decode, verify & sampler micro-kernels
- **Specialized decode matvecs**: coalesced `Q6_K` large-M matvec (`GGML_CUDA_GCN_Q6K_MV=1`,
  0 spills, for the LM head) and LDS-staged coalesced `BF16` matvec (`GGML_CUDA_GCN_BF16_MV=1`,
  for `blk.1` PLE projections).
- **Gated DeltaNet fast paths**: `GGML_GDN_CONV_FAST=1` removes false-positive `state` overlap
  barriers when `conv_state_rows` is deferred and adds coalesced LDS staging (exact, 100%
  identical outputs); `GGML_GDN_DEC_NT=1` uses compact LDS + non-temporal rollback-state stores
  for `T=2..4` verify steps (exact, `0.000000` KLD).
- **CPU verify sampling & lossless rejection sampling**: removed an unused ~3 MB
  `common_sampler_clone` per verify step in `server-context.cpp`, added `LLAMA_FAST_SAMPLE=1`
  (chunked argmax / min-heap top-k, now active whenever reasoning-budget forcing is not
  triggered, including Web UI `reasoning_control: true`), and added opt-in lossless
  speculative rejection sampling (`LLAMA_SPEC_REJ_SAMPLE=1`) for `temp > 0`, raising Web UI
  `temp=0.8` draft acceptance from `48.7%` to `56.3%` (`108.6 -> 122.0 t/s`).

### 4. Prefill graph fusions & PCIe Gen3 x4 P2P AllReduce
- **Unlocked `-sm tensor` prefill fusions**: `GGML_META_GRAPH_OPT=1` forwards `graph_optimize`
  through `ggml-backend-meta.cpp` (enabling `moe_weighted_reduction` on all 47 MoE layers);
  `GGML_CUDA_TOPK_MOE_PREFILL=1` adds `logits/bias -> weights` alloc deps so
  `topk_moe_sorted_gcn` fuses on prefill batches; `GGML_CUDA_SHEXP_GATE_FUSE=2` vectorizes
  `shexp_gate_add` with `float4` up to 2,048 tokens.
- **PCIe-friendly P2P AllReduce**:
  - `GGML_CUDA_AR_P2P_PULL=1`: swaps P2P pushes for reads on large payloads (> 128 KB),
    avoiding slow P2P writes on consumer/riser root complexes (exact, bit-identical).
  - `GGML_CUDA_AR_P2P_INT8=2` (`=1` block-32, `=2` block-16): packs 256 F32 elements per
    16-byte-aligned packet (`1.125 B/elem` at `=2`, `-43.75%` PCIe bytes vs BF16), adding
    **+83 tok/s** on `pp2048` over PCIe Gen3 x4 with essentially zero PPL drift (`1.0013x`).
  - `GGML_CUDA_HCP_AR_BF16=1`: BF16 wire for persistent decode P2P AllReduce (`23.9 -> 14.7 us`).
- **Prefill GEMM improvements**: exact partial-K block skip, `GQ_B64` in `GQ_HALVES`, and
  `float4` `gcn_q8x_quantize4` in `gcn-q8-gemm.cu`; `GGML_CUDA_GCN_Q8_V4=1` routes `M >= 1024`
  `Q8_0` prefill matmuls to `gcn_kq4_gemm<Q8_0>`; `GGML_CUDA_GCN_Q8_64=1` replaces the
  112 B-spilling 128x64 `gcn_q8_gemm` with a zero-spill 64x64 tile (83 VGPRs, 3 blocks/CU,
  exact fit on `M=320` HC down/up and shared-expert projections, `+44.5 t/s` pp2048); F32
  split-K divisor fallback (`K=2560 -> ks=5` for the 512x2560 MoE router, `+17 t/s`) and
  single-row BF16 tile fixes.

## Hardware & tuning notes

- **PCIe topology**: tested on 4x MI50 32 GB behind a PCIe Gen4 slot split through a Gen3 x4
  riser. `GGML_CUDA_AR_P2P_PULL=1`, `GGML_CUDA_AR_P2P_INT8=2`, and `GGML_CUDA_HCP_AR_BF16=1`
  are safe on faster Gen4 x8/x16 links too, though their relative gain is largest when PCIe
  bandwidth is the bottleneck.
- **Layer split (`LLAMA_TP_LAYER_SPLIT`)**: with MTP enabled, Pair 1 (`GPUs 2,3`) also copies
  `t_h_nextn` (`res_hc`) to host per ubatch and runs `blk.48` draft prefill, so `23,25`
  (`24 / 24+out` layers) balances the MTP server best (`serve-qfn.sh` default). Without a
  drafter (`llama-bench` or `DRAFT=none`), `21,27` (`22 / 26+out`) is faster.
- **Other models**: all existing Castagna Veloce model guides remain under
  [docs/models/](docs/models/README.md) (Qwen3.8 Flash-Next `UD-Q4_K_XL`, DeepSeek V4 Flash,
  GLM-5.3-Flash, Qwen3.8 27B, DeepSeek V4.1 Flash).
- **Clocks & cooling**: MI50 cards are passively cooled and need dedicated front-to-back airflow.
  Pinning clocks (`echo high | sudo tee /sys/class/drm/card*/device/power_dpm_force_performance_level`)
  avoids ramp latency between draft and verify steps.

## License

Porcino Motorino is a fork of Castagna Veloce and llama.cpp and keeps the [MIT license](LICENSE).
Model weights are not included and keep their publishers' licenses.

Not affiliated with or endorsed by AMD. AMD, Instinct and Radeon are trademarks of Advanced
Micro Devices, Inc.

## Acknowledgements

- [Castagna Veloce](https://github.com/benpeterson40/castagna-veloce) (`benpeterson40`), the
  MI50 (`gfx906`) inference engine and persistent-kernel architecture this fork builds on.
- [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), the foundation underneath.
- [SC117](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) for the
  Qwen3.8 Flash-Next `IQ3_S` GSQ, MTP `Q8_0`, and `mmproj` GGUFs.
- [danielhanchen](https://github.com/ggml-org/llama.cpp/pull/28243) for Qwen3.8 Flash-Next
  MTP draft head support, and all upstream contributors credited in Castagna Veloce.
- [The gfx906 discord](https://discord.gg/ukcgqjQXsP) for the inspiring environment.
