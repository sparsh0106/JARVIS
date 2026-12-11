# `jarvis` Core Package

Modular Python implementation of the **JARVIS** memory-augmented local AI agent architecture (see [`../README.md`](../README.md) and [`../RESULTS.md`](../RESULTS.md)).

## Module Reference

| Module | Role |
| :--- | :--- |
| `__init__.py` & `__main__.py` | Package exports and `python -m jarvis` CLI entrypoint. |
| `config.py` | Typed dataclass runtime configuration (model paths, context length, memory thresholds, safety policies). |
| `llm.py` | Local GGUF inference engine (`Qwen3-4B-Instruct` via `llama-cpp-python`) with real-time token streaming. |
| `kv_memory.py` | Personal KV-cache & prompt-prefix telemetry manager for low-latency local GGUF context reuse. |
| `memory.py` | Hybrid long-term memory subsystem combining **FAISS** dense vector retrieval, **TF-IDF** lexical scoring, **Cross-Encoder** reranking, query-aware gating, and Maximal Marginal Relevance (**MMR**). |
| `extractor.py` | Five-category structured user memory extractor with resilient JSON parsing (prevents assistant-output laundering into user facts). |
| `tools.py` | Sandboxed capability tool registry: dynamic shell command policy engine, filesystem inspection, desktop helpers, memory tools, and safe AST-based calculator. |
| `agent.py` | Core ReAct-style agent reasoning loop coordinating memory retrieval, tool invocation, KV prefix reuse, and streaming generation. |
| `cli.py` | Interactive terminal REPL, automated demonstration harness, and diagnostic runner. |
| `eval_benchmark.py` | 25-query Information Retrieval benchmark (`Recall@K`, `MRR`, negative gating), dynamic tool policy test suite, and end-to-end verification harness. |

## Running

```bash
python run_jarvis.py          # Launch interactive CLI
python -m jarvis --help       # Inspect CLI & benchmark flags
```
