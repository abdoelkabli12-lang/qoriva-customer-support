# QORIVA customer-support chatbot

QORIVA is a domain-adapted e-commerce support assistant built on **Qwen2.5-1.5B-Instruct**. It prepares the Bitext support dataset, fine-tunes with LoRA/QLoRA, and serves the final LoRA adapter through vLLM to a Streamlit chat UI.

## What is included

- Dataset normalization, chat-template formatting, and stratified 80/10/10 splits.
- LoRA and 4-bit NF4 QLoRA training scripts (10 epochs by default).
- A saved LoRA adapter at `models/lora`; its recorded best validation loss is **0.6507** at epoch 2.
- Automatic BLEU, ROUGE, optional BERTScore, and a CSV human-review template.
- A Streamlit UI with persistent per-session conversation history and clear backend errors.
- vLLM OpenAI-compatible API integration and Docker Compose deployment.

## Run the application

Prerequisites: Docker Desktop with its WSL2 GPU backend enabled, an NVIDIA GPU, and an authenticated Hugging Face account if the base model is not already cached.

```powershell
docker compose up --build
```

Open [http://localhost:8501](http://localhost:8501). The first startup downloads Qwen, so it can take several minutes. vLLM is at [http://localhost:8000/v1](http://localhost:8000/v1) and exposes the adapter as `qoriva-lora`.

For a separately launched vLLM instance, copy `.env.example` to `.env`, adjust it if needed, then run:

```powershell
.\.venv\Scripts\streamlit run app\streamlit_app.py
```

The UI deliberately does not load a model itself: it calls vLLM's `/v1/chat/completions`, which preserves efficient PagedAttention/KV-cache batching at the inference service.

## Training and evaluation

```powershell
.\.venv\Scripts\python -m src.data.preprocessing
.\.venv\Scripts\python -m src.training.train_lora
.\.venv\Scripts\python -m src.training.train_qlora
.\.venv\Scripts\python -m src.evaluation.evaluate results\predictions.csv --bertscore
```

`predictions.csv` must have `prediction` and `reference` columns. Evaluation writes `results/metrics.json` and `results/human_review.csv`; score relevance, accuracy, and coherence from 1–5 and flag hallucinations. Run QLoRA only in CUDA-enabled Linux/WSL: bitsandbytes does not support native Windows.

## Architecture

```text
Streamlit browser → Streamlit container → vLLM /v1/chat/completions → Qwen base + qoriva-lora adapter
                                              ↑
                                    models/lora (read-only mount)
```

## Verification

```powershell
.\.venv\Scripts\python -m pytest -q
docker compose config
```

## Limitations and next steps

The included checkpoints show training stopped after 3 epochs, despite the scripts being configured for 10. Complete 10-epoch LoRA/QLoRA runs, generate held-out test predictions, and record the model comparison (latency/TTFT/throughput/memory plus automatic and human scores) before claiming a final model winner.
