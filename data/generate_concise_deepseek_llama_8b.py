#!/usr/bin/env python3
"""Generate concise responses using vLLM OpenAI-compatible API with DeepSeek-R1-Distill-Llama-8B.

Prerequisites:
    1. Start the API server first:
       bash /path/to/your/...

    2. Then run this script:
       python generate_concise_deepseek_llama_8b.py

Output:
    DeepSeek-R1-Distill-Llama-8B_concise_responses.json in the same directory
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# ============ Config ============
API_HOST = os.environ.get("VLLM_API_HOST", "http://127.0.0.1")
API_PORTS = [8000, 8001, 8002, 8003]  # one per vLLM data-parallel instance
MODEL_NAME = "DeepSeek-R1-Distill-Llama-8B"
DATA_PATH = "/path/to/your/..."
OUTPUT_PATH = Path(__file__).parent / "DeepSeek-R1-Distill-Llama-8B_concise_responses.json"
MAX_NEW_TOKENS = 40000
TEMPERATURE = 1.0
TOP_P = 1.0
TOP_K = 20
NUM_WORKERS = 64  # concurrent API requests
# ================================

# Build API base URLs from host + ports
API_URLS = [f"{API_HOST}:{port}/v1" for port in API_PORTS]


def call_api(messages, index):
    """Send a single request to a vLLM API instance (round-robin)."""
    api_base = API_URLS[index % len(API_URLS)]
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": MAX_NEW_TOKENS,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
    }
    try:
        resp = requests.post(f"{api_base}/chat/completions", json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        token_count = usage.get("completion_tokens", 0)
        return index, content, token_count, None
    except Exception as e:
        return index, None, 0, str(e)


def main():
    # Check API availability
    print("Checking API availability...")
    available = []
    for url in API_URLS:
        try:
            resp = requests.get(f"{url}/models", timeout=10)
            resp.raise_for_status()
            available.append(url)
            print(f"  OK: {url}")
        except Exception as e:
            print(f"  SKIP: {url} ({e})")
    if not available:
        print("No API instances available. Please start servers first.")
        return
    print(f"Available API instances: {len(available)}/{len(API_URLS)}")

    # Load data
    print(f"\nLoading data from {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    print(f"Total prompts: {len(df)}")

    # Parse sd_prompt from JSON string
    prompts_chat = []
    for raw in df["sd_prompt"]:
        if isinstance(raw, str):
            prompts_chat.append(json.loads(raw))
        else:
            prompts_chat.append(raw)

    # Generate with concurrent API calls
    print(f"Generating with {NUM_WORKERS} workers, temperature={TEMPERATURE}, top_p={TOP_P}, top_k={TOP_K}, max_tokens={MAX_NEW_TOKENS}")
    results = [None] * len(prompts_chat)
    total_tokens = 0
    errors = 0

    start_time = time.time()
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {
            executor.submit(call_api, chat, i): i
            for i, chat in enumerate(prompts_chat)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating"):
            idx, content, token_count, error = future.result()
            if error:
                errors += 1
                results[idx] = {
                    "index": idx,
                    "question": df["question"].iloc[idx],
                    "sd_prompt": df["sd_prompt"].iloc[idx],
                    "ground_truth": df["ground_truth"].iloc[idx],
                    "concise_response": None,
                    "num_tokens": 0,
                    "error": error,
                }
            else:
                total_tokens += token_count
                results[idx] = {
                    "index": idx,
                    "question": df["question"].iloc[idx],
                    "sd_prompt": df["sd_prompt"].iloc[idx],
                    "ground_truth": df["ground_truth"].iloc[idx],
                    "concise_response": content,
                    "num_tokens": token_count,
                }

    elapsed = time.time() - start_time
    avg_tokens = total_tokens / len(results) if results else 0
    tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
    print(f"\nGeneration done: {len(results)} responses in {elapsed:.1f}s")
    print(f"Errors: {errors}, Total tokens: {total_tokens}, avg tokens: {avg_tokens:.1f}, speed: {tokens_per_sec:.1f} tok/s")

    # Save
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
