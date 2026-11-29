"""Ollama API backend for local inference.

Each call generates one response. The local runner calls this once per sampled run and once for
the greedy run, then checkpoints each response independently.
"""
import json
import math
import os
import platform
import resource
import sys
import time
import urllib.error
import urllib.request


def base_url():
    """Return the Ollama API root, honoring the standard OLLAMA_HOST environment variable."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host


def _post_json(path, body):
    url = f"{base_url()}{path}"
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    timeout = float(os.environ.get("OLLAMA_TIMEOUT", "1800"))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama API {path} returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach Ollama at {base_url()}: {exc.reason}") from exc


def load_model(model_name):
    """Check that the model is available through Ollama; the server loads it on first generation."""
    started = time.perf_counter()
    _post_json("/api/show", {"model": model_name})
    info = {
        "load_time_s": round(time.perf_counter() - started, 2),
        "device": "Ollama server",
        "dtype": "managed by Ollama",
    }
    return model_name, None, info


def make_decode(tokenizer):
    """Decode the byte chunks returned alongside Ollama token log-probabilities."""
    return lambda token_bytes: b"".join(token_bytes).decode("utf-8", errors="replace")


def generate_one(model, prompt_text, run, seed, max_new_tokens, temperature, top_p,
                 do_sample=True, logprobs=True, num_ctx=None):
    """Generate one response using Ollama's native chat endpoint."""
    options = {
        "num_predict": max_new_tokens,
        "seed": seed,
        "temperature": temperature if do_sample else 0.0,
        "top_p": top_p if do_sample else 1.0,
        "top_k": 0,
        "repeat_penalty": 1.0,
    }
    if num_ctx is not None:
        options["num_ctx"] = num_ctx
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "options": options,
        "stream": False,
        "think": False,
        "logprobs": logprobs,
        "top_logprobs": 20 if logprobs else 0,
    }
    started = time.perf_counter()
    response = _post_json("/api/chat", payload)
    elapsed = time.perf_counter() - started
    text = response.get("message", {}).get("content", "")
    if not isinstance(text, str):
        raise RuntimeError(f"Ollama returned no text content for run {run!r}")

    token_bytes = []
    step_lp01 = []
    for token in response.get("logprobs", []):
        token_bytes.append(_token_bytes(token))
        candidates = {}
        alternatives = list(token.get("top_logprobs", []))
        alternatives.append(token)
        for candidate in alternatives:
            value = _token_bytes(candidate)
            if value in (b"0", b"1") and "logprob" in candidate:
                candidates[value] = float(candidate["logprob"])
        step_lp01.append(candidates)

    return {
        "run": run,
        "text": text,
        "token_ids": token_bytes,
        "step_lp01": step_lp01,
        "n_input_tokens": response.get("prompt_eval_count", 0),
        "n_output_tokens": response.get("eval_count", len(token_bytes)),
        "truncated": response.get("done_reason") == "length",
        "gen_time_s": round(elapsed, 3),
    }


def _token_bytes(token):
    if "bytes" in token:
        return bytes(token["bytes"])
    return token.get("token", "").encode("utf-8")


def add_decision_logprobs(parsed, token_bytes, step_lp01, decode):
    """Add p(1) only when Ollama returned both exact 0 and 1 candidate log-probabilities."""
    text = decode(token_bytes)
    spans = []
    offset = 0
    for chunk in token_bytes:
        end = offset + len(chunk)
        spans.append((offset, end))
        offset = end

    for value in parsed.values():
        byte_pos = len(text[: value["d_char_pos"]].encode("utf-8"))
        token_index = next((i for i, (start, end) in enumerate(spans) if start <= byte_pos < end), None)
        if token_index is None or token_bytes[token_index] not in (b"0", b"1"):
            value["lp0"] = value["lp1"] = value["p1"] = math.nan
            continue
        candidates = step_lp01[token_index] if token_index < len(step_lp01) else {}
        lp0, lp1 = candidates.get(b"0"), candidates.get(b"1")
        if lp0 is None or lp1 is None:
            value["lp0"] = value["lp1"] = value["p1"] = math.nan
            continue
        value["lp0"], value["lp1"] = lp0, lp1
        scale = max(lp0, lp1)
        value["p1"] = math.exp(lp1 - scale) / (math.exp(lp0 - scale) + math.exp(lp1 - scale))


def hardware_info():
    return {
        "node": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "backend": "ollama",
        "ollama_host": base_url(),
        "gpu_name": "managed by Ollama",
    }


def reset_peak_memory():
    """Ollama owns model memory; this process records only its own peak RSS."""


def memory_stats():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / 1e9 if sys.platform == "darwin" else rss / 1e6
    return {"peak_cpu_rss_gb": round(rss_gb, 2)}
