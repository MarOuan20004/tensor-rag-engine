# Hardware Architecture & System Sizing Benchmark

This document details the target host hardware architecture, instruction set extensions, and containerized runtime environment used for benchmarking TensorRAG-Engine.

---

## 1. Host System Specifications

| Parameter | Specification | System Verification | Architectural Impact |
| :--- | :--- | :--- | :--- |
| **CPU Architecture** | x86_64 Intel Alder Lake | **12th Gen Intel(R) Core(TM) i5-1235U** (12 vCPUs) | 10 physical cores (2 Performance + 8 Efficient) |
| **SIMD / Vector ISA** | AVX2, FMA, AVX-VNNI | `avx`, `avx2`, `avx_vnni`, `fma`, `vaes` | Hardware acceleration for INT8 `MatMulInteger` and `QLinearMatMul` |
| **System Memory (RAM)** | 16 GB DDR4/DDR5 | **15.0 GiB total** (8.9 GiB available) | Ample capacity for Qdrant container and FastEmbed models (< 600 MB) |
| **Python Runtime** | Python >= 3.11 | **Python 3.12.3** (`x86_64-linux-gnu`) | Native `enum.StrEnum` and strict Pydantic v2 execution |
| **Container Engine** | Docker Compose v2 | **Docker v29.8.0**, **Docker Compose v5.5.1** | Containerized Qdrant v1.16 with health checks |

---

## 2. Key Architectural Takeaways

1. **Vector Neural Network Instructions (`avx_vnni`) :**
   - The presence of `avx_vnni` on Intel Alder Lake allows ONNX Runtime to execute INT8 vectorized matrix multiplications without converting weights back to 32-bit floating point, reducing CPU instruction count and latency.

2. **Memory Footprint :**
   - **Qdrant v1.16 Container :** ~180 MB RSS with HNSW index and inverted index loaded.
   - **FastEmbed Bi-Encoder (`BAAI/bge-small-en-v1.5`) :** ~130 MB in memory.
   - **Quantized Cross-Encoder (`ms-marco-MiniLM-L-6-v2` INT8) :** ~58 MB ONNX model session.
   - **Total Process Memory :** Well within a 2 GB container memory budget.

3. **Threading & Concurrency Allocation :**
   - `intra_op_num_threads` is configured to physical core count (6-10) to avoid thread over-subscription and hyper-threading context switching penalties.
   - `inter_op_num_threads` is pinned to 1 for sequential operator graphs.
