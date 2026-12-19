"""Structured, model-aware multimodal memory compartments.

SQLite is authoritative. Every vector is stored as a normalized float32 blob;
search never compares vectors from different model families or dimensions.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.memory.text_embeddings import HashTextEmbedder
from src.memory.vector_index import deserialize_vector, l2_normalize, serialize_vector


FIELDS = {
    "persons": ("full_name", "relationship", "notes"),
    "objects": ("label", "description"),
    "places_scenes": ("label", "description", "spatial_context_json", "depth_summary_json"),
    "knowledge": ("label", "kind", "subject", "predicate", "value"),
}
PRIMARY_LABEL = {"persons": "full_name", "objects": "label", "places_scenes": "label", "knowledge": "label"}
JSON_FIELDS = {"spatial_context_json", "depth_summary_json"}
_TEXT_EMBEDDER = HashTextEmbedder()


class CompartmentMemory:
    def __init__(self, store):
        self.store = store

    @staticmethod
    def _table(compartment: str) -> str:
        if compartment not in FIELDS:
            raise ValueError(f"unknown memory compartment: {compartment}")
        return f"compartment_{compartment}"

    def get(self, compartment: str, record_id: str) -> dict | None:
        table = self._table(compartment)
        row = self.store.execute_fetchone_dict(f"SELECT * FROM {table} WHERE record_id = ?", (record_id,))
        return self._public(row) if row else None

    def delete(self, compartment: str, record_id: str, *, asset_dir: str | Path | None = None) -> bool:
        """Remove a record and its private snapshot when it belongs to this store."""
        table = self._table(compartment)
        with self.store.transaction():
            row = self.store.execute_fetchone_dict(
                f"SELECT image_path FROM {table} WHERE record_id = ?", (record_id,)
            )
            if row is None:
                return False
            self.store.execute(f"DELETE FROM {table} WHERE record_id = ?", (record_id,))
        if asset_dir and row["image_path"]:
            self.remove_unreferenced_image(row["image_path"], asset_dir=asset_dir)
        return True

    def remove_unreferenced_image(self, image_path: str | Path, *, asset_dir: str | Path) -> bool:
        """Unlink only private images no compartment still references."""
        root = Path(asset_dir).expanduser().resolve()
        image = Path(image_path).expanduser().resolve()
        if not image.is_relative_to(root) or not image.is_file():
            return False
        shared = any(self.store.execute_fetchone(
            f"SELECT 1 FROM {self._table(kind)} WHERE image_path = ? LIMIT 1", (str(image),)
        ) for kind in FIELDS)
        if shared:
            return False
        image.unlink(missing_ok=True)
        return True

    @staticmethod
    def _public(row) -> dict:
        data = dict(row)
        data.pop("embedding_data", None)
        data["metadata"] = json.loads(data.pop("metadata_json") or "{}")
        for key in JSON_FIELDS & data.keys():
            data[key.removesuffix("_json")] = json.loads(data.pop(key) or "{}")
        return data

    def upsert(
        self, compartment: str, *, record_id: str | None = None,
        embedding=None, embedding_model: str | None = None,
        image_path: str | None = None, metadata: dict | None = None, **fields,
    ) -> dict:
        table = self._table(compartment)
        unknown = set(fields) - set(FIELDS[compartment]) - {"spatial_context", "depth_summary"}
        if unknown:
            raise ValueError(f"unknown {compartment} fields: {sorted(unknown)}")
        if record_id is None:
            record_id = f"{compartment[:3]}_{uuid4().hex}"
        old_row = self.store.execute_fetchone_dict(f"SELECT * FROM {table} WHERE record_id = ?", (record_id,))
        old = dict(old_row) if old_row else {}
        values = {key: fields.get(key, old.get(key, "{}" if key in JSON_FIELDS else ""))
                  for key in FIELDS[compartment]}
        for field in ("spatial_context", "depth_summary"):
            key = f"{field}_json"
            if key in values and field in fields:
                values[key] = json.dumps(fields[field])
        label = values[PRIMARY_LABEL[compartment]]
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"{PRIMARY_LABEL[compartment]} is required")
        values[PRIMARY_LABEL[compartment]] = label.strip()
        if compartment == "knowledge" and values.get("kind") not in {"fact", "preference", "directive", "episode"}:
            raise ValueError("knowledge kind must be fact, preference, directive or episode")

        if (embedding is None and compartment in {"knowledge", "places_scenes"}
                and (not old or old.get("embedding_model") in {None, _TEXT_EMBEDDER.name})):
            content = " ".join(str(values.get(k, "")) for k in FIELDS[compartment])
            embedding = _TEXT_EMBEDDER.encode(content)
            embedding_model = _TEXT_EMBEDDER.name
        if embedding is not None:
            if not embedding_model:
                raise ValueError("embedding_model is required with an embedding")
            vector = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
            blob, dimension, _ = serialize_vector(vector)
        else:
            blob = old.get("embedding_data")
            dimension = old.get("embedding_dimension")
            embedding_model = embedding_model or old.get("embedding_model")
        if metadata is None:
            metadata = json.loads(old.get("metadata_json") or "{}")
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        now = datetime.now(timezone.utc).isoformat()
        columns = ["record_id", *FIELDS[compartment], "image_path", "embedding_model",
                   "embedding_dimension", "embedding_data", "metadata_json", "created_at", "updated_at"]
        row_values = [record_id, *(values[k] for k in FIELDS[compartment]),
                      image_path if image_path is not None else old.get("image_path"),
                      embedding_model, dimension, blob, json.dumps(metadata), old.get("created_at", now), now]
        marks = ", ".join("?" for _ in columns)
        updates = ", ".join(f"{key}=excluded.{key}" for key in columns[1:] if key != "created_at")
        with self.store.transaction():
            self.store.execute(
                f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks}) "
                f"ON CONFLICT(record_id) DO UPDATE SET {updates}", row_values,
            )
        return self.get(compartment, record_id)

    def search(self, compartment: str, *, query: str = "", embedding=None,
               embedding_model: str | None = None, limit: int = 10,
               min_similarity: float = -1.0) -> list[dict]:
        table = self._table(compartment)
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        vector = None
        if embedding is not None:
            if not embedding_model:
                raise ValueError("embedding_model is required with an embedding")
            vector = l2_normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        elif query and compartment in {"knowledge", "places_scenes"}:
            vector = _TEXT_EMBEDDER.encode(query)
            embedding_model = _TEXT_EMBEDDER.name
        rows = self.store.execute_fetchall_dicts(f"SELECT * FROM {table} ORDER BY updated_at DESC")
        results = []
        needle = query.strip().casefold()
        explicit_vector = embedding is not None
        for row in rows:
            data = dict(row)
            score = None
            if vector is not None:
                if data["embedding_model"] != embedding_model or data["embedding_dimension"] != vector.size:
                    if explicit_vector or not needle or not any(
                        needle in str(data.get(key) or "").casefold() for key in FIELDS[compartment]
                    ):
                        continue
                else:
                    stored = deserialize_vector(data["embedding_data"], vector.size)
                    score = float(np.dot(stored, vector))
                    if score < min_similarity:
                        continue
            elif needle:
                haystack = " ".join(str(data.get(k) or "") for k in FIELDS[compartment]).casefold()
                if needle not in haystack:
                    continue
            item = self._public(row)
            item["similarity"] = score
            results.append(item)
        if vector is not None:
            results.sort(key=lambda item: (
                item["similarity"] is None,
                item["similarity"] if item["similarity"] is not None else -1.0,
            ), reverse=True)
        return results[:limit]

    def counts(self) -> dict[str, int]:
        return {
            compartment: self.store.execute_fetchone(f"SELECT COUNT(*) FROM {self._table(compartment)}")[0]
            for compartment in FIELDS
        }
