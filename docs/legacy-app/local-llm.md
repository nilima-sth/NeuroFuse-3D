# Local language model for the assistant

The patient and clinical assistants answer free-text questions with rules plus
retrieval by default. Point them at a small local model to get fluent,
grounded replies instead. No API key, no network call, no server.

## How it works

`core/services/llm.py` loads one GGUF model through
[`llama-cpp-python`](https://github.com/abetlen/llama-cpp-python) (a standalone
`llama.cpp` build - it does **not** use torch). For each question the assistant
retrieves the most relevant snippets from the care guide or the doctor's
patient records, passes them to the model as reference material, and returns
the model's reply. If the library or the model file is missing, or generation
fails, the assistant silently falls back to the previous rule/retrieval answers.

## Setup

1. Install the extra:

   ```
   python -m pip install -e ".[ml,llm]"
   ```

2. Download one small instruction model in GGUF format. Any chat model works;
   these are good CPU picks (pick one):

   | Model | File | Size |
   |---|---|---|
   | Qwen2.5-1.5B-Instruct | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | ~1.1 GB |
   | Llama-3.2-1B-Instruct | `Llama-3.2-1B-Instruct-Q4_K_M.gguf` | ~0.8 GB |
   | Qwen2.5-0.5B-Instruct | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | ~0.4 GB |

   e.g. from `https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF`. Save it
   anywhere outside the repo, for example `models/`.

3. Point the app at it:

   ```
   # .env  (or a real environment variable)
   NEUROFUSE_LLM_MODEL_PATH=/absolute/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
   ```

4. Restart the server. The first reply loads the model (a few seconds);
   after that each reply is ~1-3 s on a laptop CPU.

## Exporting / sharing

The whole model is the single `.gguf` file. Ship that file plus
`NEUROFUSE_LLM_MODEL_PATH` and `pip install "llama-cpp-python==0.3.2"` - nothing
else. To turn the model off, unset the variable; the assistant keeps working on
rules and retrieval.

## Notes

- Generation is capped at 320 tokens, temperature 0.3, 4k context.
- The system prompts (`core/services/assistant.py`) forbid diagnoses,
  medication doses, and emergency advice, and tell the model to say when the
  reference material does not cover a question.
- Tests mock `llm.reply`, so the suite never needs a model file.
