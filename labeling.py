"""
labeling.py — Optimized LLM calling with Rate-Limit (429) handling.

FIXES:
1. Exponential Backoff: Automatically waits and retries on 429 errors.
2. Jittered Delays: Prevents "thundering herd" API calls.
3. JSON Robustness: Strips trailing commas and common LLM output errors.
"""

import os
import json
import hashlib
import time
import random
import re
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import enforce_word_limit, count_words, is_valid_label, load_env

load_env()

CACHE_DIR = Path("cache/labels")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ─── LLM CALLER WITH BACKOFF ────────────────────────────────────────────────

def call_llm(prompt: str, system: str = "", max_retries: int = 5) -> str:
    """
    Call LLM with exponential backoff for rate limits.
    """
    groq_key = os.getenv("GROQ_API_KEY", "")
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY not found in .env")

    from groq import Groq
    client = Groq(api_key=groq_key)
    
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=messages,
                max_tokens=300,
                temperature=0,
            )
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            err_msg = str(e)
            # Check for Rate Limit (429)
            if "429" in err_msg or "rate_limit" in err_msg.lower():
                # Exponential backoff: 2, 4, 8, 16... seconds + jitter
                wait_time = (2 ** (attempt + 1)) + random.uniform(0, 1)
                print(f"[LLM] Rate limit reached. Waiting {wait_time:.1f}s (Attempt {attempt+1}/{max_retries})...")
                time.sleep(wait_time)
                continue
            
            if attempt == max_retries - 1:
                print(f"[LLM] Final failure: {e}")
                raise e
            
            time.sleep(1) # Small wait for other errors

    return ""

def clean_json_response(raw_text: str) -> dict:
    """
    Robustly extract and clean JSON from LLM response.
    Handles trailing commas and surrounding markdown.
    """
    try:
        # 1. Extract block between curly braces
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            raise ValueError("No JSON object found")
        
        json_str = match.group()
        
        # 2. Basic cleaning (remove trailing commas before closing braces)
        json_str = re.sub(r",\s*\}", "}", json_str)
        json_str = re.sub(r",\s*\]", "]", json_str)
        
        return json.loads(json_str)
    except Exception as e:
        print(f"[JSON Fix] Failed to parse: {e}")
        raise e

# ─── RE-IMPLEMENT REMAINING FUNCTIONS (Simplified for space) ────────────────

def _cache_key(cluster_id: int, approach: str, titles: list[str]) -> str:
    content = f"{cluster_id}|{approach}|{'|'.join(titles)}"
    return hashlib.md5(content.encode()).hexdigest()

def _load_cache(key: str) -> Optional[str]:
    p = CACHE_DIR / f"{key}.json"
    if p.exists(): return json.loads(p.read_text())["label"]
    return None

def _save_cache(key: str, label: str):
    p = CACHE_DIR / f"{key}.json"
    p.write_text(json.dumps({"label": label}))

def generate_keyword_label(cluster_id: int, top_papers: list[dict]) -> str:
    titles = [p["title"] for p in top_papers]
    key = _cache_key(cluster_id, "keyword", titles)
    cached = _load_cache(key)
    if cached: return enforce_word_limit(cached, 20)

    text_block = "\n".join([f"- {p['title']}" for p in top_papers])
    prompt = f"Create a multi-topic scientific label (max 20 words) for these papers:\n{text_block}\nOutput ONLY the label."
    label = call_llm(prompt, system="Expert analyst.")
    label = enforce_word_limit(label, 20)
    _save_cache(key, label)
    return label

def generate_descriptive_label(cluster_id: int, top_papers: list[dict]) -> str:
    titles = [p["title"] for p in top_papers]
    key = _cache_key(cluster_id, "descriptive", titles)
    cached = _load_cache(key)
    if cached: return enforce_word_limit(cached, 15)

    text_block = "\n".join([f"- {p['title']}: {p['abstract'][:300]}" for p in top_papers])
    prompt = f"Create a precise academic label (max 15 words) for these papers:\n{text_block}\nOutput ONLY the label."
    label = call_llm(prompt, system="Academic analyst.")
    label = enforce_word_limit(label, 15)
    _save_cache(key, label)
    return label

def generate_concise_label(cluster_id: int, top_papers: list[dict]) -> str:
    titles = [p["title"] for p in top_papers]
    key = _cache_key(cluster_id, "concise", titles)
    cached = _load_cache(key)
    if cached: return enforce_word_limit(cached, 6)

    text_block = "\n".join([f"- {p['title']}" for p in top_papers])
    prompt = f"Create a short 2-6 word label for these papers:\n{text_block}\nOutput ONLY the label."
    label = call_llm(prompt, system="Concise labeler.")
    label = enforce_word_limit(label, 6)
    _save_cache(key, label)
    return label

def generate_all_labels(cluster_id: int, top_papers: list[dict]) -> dict:
    return {
        "keyword": generate_keyword_label(cluster_id, top_papers),
        "descriptive": generate_descriptive_label(cluster_id, top_papers),
        "concise": generate_concise_label(cluster_id, top_papers),
    }
