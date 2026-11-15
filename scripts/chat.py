#!/usr/bin/env python3
"""Interactive command-line client for querying TensorRAG-Engine in real-time.

Streams SSE tokens, displays verified cross-encoder citations,
and provides granular latency breakdown metrics.
"""

from __future__ import annotations

import json

import httpx

API_URL = "http://localhost:8000/v1/query/stream"

# ANSI styles
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"


def print_banner() -> None:
    sep = "=" * 68
    print(f"\n{BOLD}{CYAN}{sep}{RESET}")
    print(f"{BOLD}{MAGENTA}   🚀 TensorRAG-Engine: Interactive Real-Time CLI{RESET}")
    print(f"{BOLD}{CYAN}{sep}{RESET}")
    print(f"{DIM}• Microservice : {API_URL}")
    print("• Web Interface: http://localhost:8000/")
    print(f"• Type 'exit', 'quit' or 'q' to stop.{RESET}\n")


def stream_query(query: str, candidates_k: int = 30, top_k: int = 4) -> None:
    payload = {
        "query": query,
        "retrieval_mode": "hybrid_rrf",
        "candidates_k": candidates_k,
        "top_k": top_k,
        "generate_answer": True,
    }

    citations = []
    latencies = {}
    ttft_ms = 0.0

    print(f"\n{BOLD}{BLUE}[Executing Hybrid Search & ONNX Reranking...]{RESET}")

    try:
        with httpx.Client(timeout=60.0) as client:
            with client.stream("POST", API_URL, json=payload) as response:
                if response.status_code != 200:
                    print(f"\n❌ HTTP Error {response.status_code}: {response.text}")
                    return

                current_event = None
                first_token = True

                for line in response.iter_lines():
                    if not line:
                        continue

                    if line.startswith("event:"):
                        current_event = line.replace("event:", "").strip()
                    elif line.startswith("data:"):
                        raw_data = line.replace("data:", "").strip()
                        try:
                            data = json.loads(raw_data)
                        except json.JSONDecodeError:
                            continue

                        if current_event == "citations":
                            citations = data.get("citations", [])
                            ttft_ms = data.get("retrieval_ttft_ms", 0.0)
                            print(
                                f"{GREEN}✔ Retrieval & ONNX Rerank (TTFT: {ttft_ms:.1f} ms){RESET}"
                            )
                            print(f"\n{BOLD}Generated Answer:{RESET} ", end="", flush=True)

                        elif current_event == "token":
                            token = data.get("token", "")
                            if first_token:
                                first_token = False
                            print(token, end="", flush=True)

                        elif current_event == "done":
                            latencies = data.get("latency_breakdown", {})
                            print()

    except httpx.ConnectError:
        print(f"\n❌ {YELLOW}Cannot connect to API service at {API_URL}.{RESET}")
        print(
            f"   Start server using: {BOLD}make serve{RESET} "
            f"or {BOLD}uvicorn tensor_rag.api:app --port 8000{RESET}\n"
        )
        return
    except Exception as exc:
        print(f"\n❌ Unexpected error: {exc}")
        return

    # Citations display
    if citations:
        print(f"\n\n{BOLD}{CYAN}--- Verified Citations ({len(citations)} sources) ---{RESET}")
        for c in citations:
            cid = c.get("citation_id", "")
            doc_id = c.get("doc_id", "")
            score = c.get("rerank_score", 0.0)
            delta = c.get("rank_delta", 0)
            delta_str = f"+{delta}" if delta >= 0 else str(delta)
            title = c.get("title") or "Passage"
            excerpt = c.get("excerpt", "").strip()

            print(f"  {BOLD}{YELLOW}[{cid}]{RESET} {title} {DIM}({doc_id}){RESET}")
            print(f"       Cross-Encoder Score: {score:.3f} | Δrank: {delta_str}")
            print(f"       {DIM}\"{excerpt[:140]}...\"{RESET}")

    # Latency decomposition
    if latencies:
        print(f"\n{BOLD}{MAGENTA}--- Performance Breakdown (ms) ---{RESET}")
        emb = latencies.get("embedding_ms", 0.0)
        qdr = latencies.get("qdrant_hybrid_ms", 0.0)
        rrk = latencies.get("rerank_ms", 0.0)
        gen = latencies.get("generation_ms", 0.0)
        tot = latencies.get("total_ms", 0.0)

        print(f"  • Dense embedding          : {emb:.2f} ms")
        print(f"  • Qdrant Hybrid (RRF)      : {qdr:.2f} ms")
        print(f"  • ONNX INT8 Cross-Encoder  : {rrk:.2f} ms")
        print(f"  • Retrieval TTFT           : {BOLD}{ttft_ms:.2f} ms{RESET}")
        print(f"  • Streaming text generation: {gen:.2f} ms")
        print(f"  • {BOLD}Total End-to-End Latency : {GREEN}{tot:.2f} ms{RESET}\n")


def main() -> None:
    print_banner()

    suggestions = [
        "How does Qdrant Reciprocal Rank Fusion combine dense and sparse BM25 scores?",
        "Why execute ONNX Runtime session.run inside a ThreadPoolExecutor in FastAPI?",
        "How does INT8 dynamic quantization reduce P95 latency on Cross-Encoder models?",
        "What is the optimal intra_op_num_threads setting for ONNX Runtime on CPU?",
    ]

    print(f"{BOLD}Example prompts ready to test:{RESET}")
    for i, s in enumerate(suggestions, 1):
        print(f"  [{i}] {s}")
    print()

    while True:
        try:
            user_input = input(f"{BOLD}{GREEN}Question > {RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{YELLOW}Session ended.{RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit", "q"):
            print(f"{YELLOW}Goodbye!{RESET}")
            break

        if user_input in ("1", "2", "3", "4"):
            user_input = suggestions[int(user_input) - 1]
            print(f"{CYAN}Selected prompt:{RESET} {user_input}")

        stream_query(user_input)


if __name__ == "__main__":
    main()
