"""Serialize first-time model imports used by concurrent GUI warmup workers.

Transformers lazily populates shared module attributes. Importing Kokoro's
AlbertModel while the depth loader imports Transformers can see a partially
initialized export. Inference remains independent after model loading.
"""
import threading

model_load_lock = threading.RLock()
