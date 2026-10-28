"""Optional local language model for the assistant.

Wraps a GGUF model through llama-cpp-python (a standalone llama.cpp build -
no torch, no network, no API key). Everything is guarded: if the library or
the model file is missing, or generation fails, ``reply`` returns ``None``
and the caller falls back to the rule- and retrieval-based answers.

Enable it by installing ``.[llm]`` and setting ``NEUROFUSE_LLM_MODEL_PATH``
(or ``LLM_MODEL_PATH`` in settings) to a local ``.gguf`` file.
"""

import os
import threading

from django.conf import settings

MAX_TOKENS = 320
TEMPERATURE = 0.3
CONTEXT_WINDOW = 4096

_model = None
_load_failed = False
_lock = threading.Lock()


def model_path():
    return (getattr(settings, "LLM_MODEL_PATH", "") or os.environ.get("NEUROFUSE_LLM_MODEL_PATH", "")).strip()


def available():
    path = model_path()
    return bool(path) and os.path.isfile(path) and not _load_failed and _library_present()


def _library_present():
    try:
        import llama_cpp  # noqa: F401

        return True
    except ImportError:
        return False


def _get_model():
    global _model, _load_failed
    if _model is not None or _load_failed:
        return _model
    with _lock:
        if _model is None and not _load_failed:
            try:
                from llama_cpp import Llama

                _model = Llama(
                    model_path=model_path(),
                    n_ctx=CONTEXT_WINDOW,
                    n_threads=os.cpu_count() or 4,
                    verbose=False,
                )
            except Exception:
                _load_failed = True
    return _model


def reply(system_prompt, question, context=""):
    if not available():
        return None
    model = _get_model()
    if model is None:
        return None

    messages = [{"role": "system", "content": system_prompt}]
    if context:
        messages.append({"role": "system", "content": f"Use only this reference material for facts:\n{context}"})
    messages.append({"role": "user", "content": question})

    try:
        result = model.create_chat_completion(
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )
        text = result["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    return text or None
