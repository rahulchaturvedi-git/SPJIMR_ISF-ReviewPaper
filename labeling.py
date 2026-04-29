"""
labeling.py — LLM-based cluster label generation using 3 approaches.
Supports multiple LLM backends: Groq, HuggingFace, Ollama (local).
Results are cached to disk.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import enforce_word_limit, count_words, is_valid_label, load_env

# Load environment variables from .env file
load_env()

CACHE_DIR = Path("cache/labels")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MULTI_TOPIC_INSTRUCTION = (
    "IMPORTANT: If this cluster contains papers from multiple distinct subtopics, "
    "produce a compound label that explicitly includes the main subtopics "
    "(e.g., 'Reinforcement Learning & Knowledge Graphs'), "
    "NOT a single overarching term that masks diversity."
)


# ─── LLM CALLER ──────────────────────────────────────────────────────────────

def call_llm(prompt: str, system: str = "", max_retries: int = 3) -> str:
    """
    Call LLM: uses Groq (Gemini disabled).
    Returns the response string.
    """
    groq_key = os.getenv("GROQ_API_KEY", "")

    if groq_key:
        for attempt in range(max_retries):
            try:
                return _call_groq(prompt, system, groq_key)
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"[LLM] Groq failed after {max_retries} retries: {e}")

    raise RuntimeError(
        "No LLM API available. Set GROQ_API_KEY in your .env file."
    )


def _call_gemini(prompt: str, system: str, api_key: str) -> str:
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name="gemini-2.0-flash-lite",
        system_instruction=system if system else None,
    )
    response = model.generate_content(prompt)
    return response.text.strip()


def _call_groq(prompt: str, system: str, api_key: str) -> str:
    from groq import Groq

    client = Groq(api_key=api_key)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()


def _call_huggingface(prompt: str, system: str, api_key: str) -> str:
    """Call HuggingFace Inference API (free tier available)."""
    import requests
    
    headers = {"Authorization": f"Bearer {api_key}"}
    # Using a recommended free model
    model_id = "meta-llama/Llama-2-7b-chat-hf"
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 200}
    }
    
    response = requests.post(url, headers=headers, json=payload, timeout=30)
    if response.status_code != 200:
        raise Exception(f"HF API error: {response.status_code} {response.text}")
    
    result = response.json()
    if isinstance(result, list) and len(result) > 0:
        return result[0].get("generated_text", "").strip()
    raise Exception(f"Unexpected HF response: {result}")


def _call_ollama(prompt: str, system: str) -> str:
    """Call local Ollama instance (must be running on localhost:11434)."""
    import requests
    
    payload = {
        "model": "llama2",  # or "mistral" if installed
        "prompt": prompt,
        "system": system if system else None,
        "stream": False,
    }
    
    try:
        response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
        if response.status_code != 200:
            raise Exception(f"Ollama error: {response.status_code}")
        result = response.json()
        return result.get("response", "").strip()
    except requests.exceptions.ConnectionError:
        raise Exception("Ollama not running on localhost:11434. Start it with: ollama serve")


def _call_mistral(prompt: str, system: str, api_key: str) -> str:
    """Call Mistral API (free tier available)."""
    from mistralai.client import MistralClient
    from mistralai.models.chat_message import ChatMessage
    
    client = MistralClient(api_key=api_key)
    messages = []
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.append(ChatMessage(role="user", content=prompt))
    
    response = client.chat(
        model="mistral-small",
        messages=messages,
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()


def _check_available_models() -> dict[str, bool]:
    """Check which LLM models are configured and available."""
    available = {
        "groq": bool(os.getenv("GROQ_API_KEY")),
        "huggingface": bool(os.getenv("HUGGINGFACE_API_KEY")),
        "mistral": bool(os.getenv("MISTRAL_API_KEY")),
    }
    return available


def call_llm_parallel(prompt: str, system: str = "", models: list[str] = None) -> dict[str, str]:
    """
    Call multiple LLM providers in parallel for AI Council validation.
    
    Args:
        prompt: The prompt to send
        system: System message
        models: List of model names to use. Options: ["groq", "huggingface", "mistral"]
                If None, uses available models from .env
    
    Returns:
        Dict mapping model name -> response text
    """
    if models is None:
        available = _check_available_models()
        models = [m for m, is_available in available.items() if is_available]
        
        # Log availability status
        print("\n" + "="*60)
        print("[AI Council] LLM Status Check:")
        for model, is_available in available.items():
            status = "✅ READY" if is_available else "❌ NOT CONFIGURED"
            print(f"  {model.upper():12} {status}")
        print(f"  ACTIVE MODELS: {', '.join(models).upper() if models else 'NONE'}")
        print("="*60 + "\n")
        
        if not models:
            raise RuntimeError("No LLM API available. Configure at least one in .env")
    
    results = {}
    model_status = {m: {"status": "⏳ Running...", "response": None, "error": None} for m in models}
    
    def _call_model(model_name: str) -> tuple[str, str, bool]:
        try:
            print(f"[AI Council] Calling {model_name.upper()}...")
            if model_name == "groq":
                response = _call_groq(prompt, system, os.getenv("GROQ_API_KEY"))
            elif model_name == "huggingface":
                response = _call_huggingface(prompt, system, os.getenv("HUGGINGFACE_API_KEY"))
            elif model_name == "mistral":
                response = _call_mistral(prompt, system, os.getenv("MISTRAL_API_KEY"))
            else:
                raise Exception(f"Unknown model: {model_name}")
            
            print(f"[AI Council] ✅ {model_name.upper()} responded successfully")
            return model_name, response, True
        except Exception as e:
            error_msg = str(e)
            print(f"[AI Council] ❌ {model_name.upper()} FAILED: {error_msg[:100]}")
            return model_name, error_msg, False
    
    # Call models in parallel
    print("[AI Council] Calling all available LLMs in parallel...")
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(_call_model, m): m for m in models}
        for future in as_completed(futures):
            try:
                model_name, response, success = future.result()
                results[model_name] = response
                model_status[model_name]["status"] = "✅ SUCCESS" if success else "❌ FAILED"
                model_status[model_name]["response"] = response
                if not success:
                    model_status[model_name]["error"] = response
            except Exception as e:
                model_name = futures[future]
                results[model_name] = f"[Execution Error: {str(e)}]"
                model_status[model_name]["status"] = "❌ FAILED"
                model_status[model_name]["error"] = str(e)
    
    # Print summary
    print("\n" + "="*60)
    print("[AI Council] Response Summary:")
    for model in models:
        status_info = model_status.get(model, {})
        status = status_info.get("status", "❓ UNKNOWN")
        print(f"  {model.upper():12} {status}")
    print("="*60 + "\n")
    
    return results


# ─── CACHE HELPERS ────────────────────────────────────────────────────────────

def _cache_key(cluster_id: int, approach: str, titles: list[str]) -> str:
    content = f"{cluster_id}|{approach}|{'|'.join(titles)}"
    return hashlib.md5(content.encode()).hexdigest()


def _load_cache(key: str) -> Optional[str]:
    p = CACHE_DIR / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text())["label"]
    return None


def _save_cache(key: str, label: str):
    p = CACHE_DIR / f"{key}.json"
    p.write_text(json.dumps({"label": label}))


# ─── APPROACH 1: KEYWORD-BASED LABEL ─────────────────────────────────────────

def generate_keyword_label(cluster_id: int, top_papers: list[dict]) -> str:
    """
    Extract unique keywords from cluster papers + unify into a multi-topic label.
    Enforces max 20 words.
    """
    titles = [p["title"] for p in top_papers]
    key = _cache_key(cluster_id, "keyword", titles)
    cached = _load_cache(key)
    if cached:
        # Apply word limit to cached labels too
        cached = enforce_word_limit(cached, max_words=20)
        return cached

    text_block = "\n".join(
        f"- {p['title']}: {p['abstract'][:300]}" for p in top_papers
    )
    prompt = f"""You are an expert scientific text analyst.

Below are the top papers from a research cluster:
{text_block}

Task: Extract the key scientific keywords and concepts from these papers,
then synthesize them into a single coherent, multi-topic label.
{MULTI_TOPIC_INSTRUCTION}

Constraint: Label must be under 20 words (not a comma-separated list, but a coherent phrase).
Output: Only the label (no explanation, no bullet points, no markdown).
"""
    label = call_llm(prompt, system="You are a scientific keyword and topic analysis expert.")
    label = enforce_word_limit(label, max_words=20)
    if not is_valid_label(label):
        print(f"[Labeling] Warning: Label appears to be a list, not a phrase: '{label}'")
    word_count = count_words(label)
    print(f"[Labeling] Keyword label: '{label}' ({word_count} words)")
    _save_cache(key, label)
    return label


# ─── APPROACH 2: ACADEMIC DESCRIPTIVE LABEL ──────────────────────────────────

def generate_descriptive_label(cluster_id: int, top_papers: list[dict]) -> str:
    """
    Feed titles + abstracts to LLM, ask for a precise, descriptive, multi-topic phrase.
    Enforces max 15 words.
    """
    titles = [p["title"] for p in top_papers]
    key = _cache_key(cluster_id, "descriptive", titles)
    cached = _load_cache(key)
    if cached:
        # Apply word limit to cached labels too
        cached = enforce_word_limit(cached, max_words=15)
        return cached

    text_block = "\n".join(
        f"Paper {i+1}: {p['title']}\nAbstract: {p['abstract'][:400]}"
        for i, p in enumerate(top_papers)
    )
    prompt = f"""You are an academic research analyst.

The following papers belong to the same research cluster:
{text_block}

Task: Generate a precise, descriptive, academic-quality label for this cluster
that captures ALL major research themes present.
{MULTI_TOPIC_INSTRUCTION}

Constraint: Label must be under 15 words and suitable for a scientific publication.
Output: Only the label (no explanation, no quotes, no markdown).
"""
    label = call_llm(prompt, system="You are an academic research analyst specializing in systematic literature reviews.")
    label = enforce_word_limit(label, max_words=15)
    if not is_valid_label(label):
        print(f"[Labeling] Warning: Label appears to be a list, not a phrase: '{label}'")
    word_count = count_words(label)
    print(f"[Labeling] Descriptive label: '{label}' ({word_count} words)")
    _save_cache(key, label)
    return label


# ─── APPROACH 3: SHORT CONCISE LABEL ─────────────────────────────────────────

def generate_concise_label(cluster_id: int, top_papers: list[dict]) -> str:
    """
    Generate a short 2–6 word label capturing the core topics.
    Enforces max 6 words.
    """
    titles = [p["title"] for p in top_papers]
    key = _cache_key(cluster_id, "concise", titles)
    cached = _load_cache(key)
    if cached:
        # Apply word limit to cached labels too
        cached = enforce_word_limit(cached, max_words=6)
        return cached

    text_block = "\n".join(f"- {p['title']}" for p in top_papers)
    prompt = f"""You are a concise scientific labeler.

Research cluster papers:
{text_block}

Task: Create a SHORT label (max 6 words) for this cluster.
{MULTI_TOPIC_INSTRUCTION}
If multi-topic, use the format: "Topic A & Topic B"

Constraint: Absolute maximum 6 words. Must be a single phrase, not a list.
Output: Only the label (no explanation, no punctuation except &).
"""
    label = call_llm(prompt, system="You are a concise scientific topic labeler.")
    # Enforce word limit strictly
    label = enforce_word_limit(label, max_words=6)
    # Validate
    if not is_valid_label(label):
        print(f"[Labeling] Warning: Label appears to be a list, not a phrase: '{label}'")
    word_count = count_words(label)
    print(f"[Labeling] Concise label: '{label}' ({word_count} words)")
    if word_count > 6:
        print(f"[Labeling] ERROR: Concise label exceeds 6 words: {word_count}")
    _save_cache(key, label)
    return label
    _save_cache(key, label)
    return label


# ─── MAIN ENTRY POINT ────────────────────────────────────────────────────────

def generate_all_labels(cluster_id: int, top_papers: list[dict]) -> dict:
    """
    Generate all 3 label candidates for a cluster.
    Returns dict with keys: keyword, descriptive, concise
    """
    print(f"[Labeling] Generating labels for cluster {cluster_id}...")
    return {
        "keyword": generate_keyword_label(cluster_id, top_papers),
        "descriptive": generate_descriptive_label(cluster_id, top_papers),
        "concise": generate_concise_label(cluster_id, top_papers),
    }
