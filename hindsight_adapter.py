import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _parse_iso_dt(value: str) -> datetime:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


class HindsightAdapter:
    """Async wrapper around the official hindsight-client SDK with local_demo fallback."""

    def __init__(self) -> None:
        self.mode = os.getenv("HINDSIGHT_MODE", "local_demo").strip().lower()
        self.base_url = os.getenv("HINDSIGHT_BASE_URL", "https://api.hindsight.ai").rstrip("/")
        self.api_key = os.getenv("HINDSIGHT_API_KEY", "").strip()
        self.bank_id = os.getenv("HINDSIGHT_BANK_ID", "signalarc-veloscale").strip()
        self._local_store_path = Path(".local_memory_store.json")
        self._client: Any = None

        if self.mode == "cloud":
            if not self.api_key or self.api_key in {
                "your_hindsight_api_key_here",
                "your_actual_hindsight_key",
            }:
                raise RuntimeError(
                    "HINDSIGHT_MODE=cloud requires a real HINDSIGHT_API_KEY in .env "
                    "(or change it to HINDSIGHT_MODE=local_demo to test offline first)."
                )
            from hindsight_client import Hindsight

            self._client = Hindsight(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=60.0,
            )

    async def startup(self) -> None:
        """Idempotently ensure the Hindsight Cloud memory bank exists."""
        if self.mode == "cloud" and self._client is not None:
            await self._client.acreate_bank(
                bank_id=self.bank_id,
                name="SignalArc Competitive Intelligence",
            )

    async def shutdown(self) -> None:
        if self._client is not None:
            await self._client.aclose()

    def _load_local(self) -> list[dict[str, Any]]:
        if not self._local_store_path.exists():
            return []
        return json.loads(self._local_store_path.read_text(encoding="utf-8"))

    def _save_local(self, items: list[dict[str, Any]]) -> None:
        self._local_store_path.write_text(json.dumps(items, indent=2), encoding="utf-8")

    async def retain(
        self,
        content: str,
        timestamp: str,
        context: str = "competitor_signal",
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        stamped = content if content.startswith(f"[{timestamp}]") else f"[{timestamp}] {content}"
        meta = dict(metadata or {})
        meta.setdefault("timestamp", timestamp)
        meta.setdefault("context", context)

        if self.mode == "cloud" and self._client is not None:
            kwargs: dict[str, Any] = {
                "bank_id": self.bank_id,
                "content": stamped,
                "context": context,
                "timestamp": _parse_iso_dt(timestamp),
                "metadata": {k: str(v) for k, v in meta.items()},
                "retain_async": False,
            }
            if document_id:
                kwargs["document_id"] = document_id
            await self._client.aretain(**kwargs)
            return {"status": "retained_cloud", "bank_id": self.bank_id, "timestamp": timestamp}

        items = self._load_local()
        if document_id:
            items = [i for i in items if i.get("document_id") != document_id]
        record = {
            "document_id": document_id or f"sig-{len(items)+1}-{timestamp}",
            "text": stamped,
            "type": "experience" if context == "analyst_correction" else "world",
            "context": context,
            "timestamp": timestamp,
            "metadata": meta,
        }
        items.append(record)
        items.sort(key=lambda x: x.get("timestamp", ""))
        self._save_local(items)
        return {"status": "retained_local", "count": len(items)}

    async def recall(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        if self.mode == "cloud" and self._client is not None:
            resp = await self._client.arecall(
                bank_id=self.bank_id,
                query=query,
                budget="mid",
                max_tokens=2048,
            )
            results: list[dict[str, Any]] = []
            for r in (resp.results or [])[:limit]:
                meta = getattr(r, "metadata", None) or {}
                results.append(
                    {
                        "text": getattr(r, "text", str(r)),
                        "type": getattr(r, "type", "world"),
                        "context": meta.get("context", "competitor_signal"),
                        "timestamp": meta.get("timestamp")
                        or str(getattr(r, "occurred_start", "") or "")[:10],
                        "metadata": meta,
                    }
                )
            return results

        tokens = {t.lower().strip(".,?!") for t in query.split() if len(t) > 2}
        items = self._load_local()
        scored = []
        for item in items:
            blob = f"{item.get('text', '')} {item.get('context', '')} {json.dumps(item.get('metadata', {}))}".lower()
            overlap = sum(1 for tok in tokens if tok in blob)
            correction_boost = 5 if item.get("context") == "analyst_correction" else 0
            scored.append((overlap + correction_boost, item.get("timestamp", ""), item))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [entry[2] for entry in scored[:limit]]

    async def reflect(self, query: str) -> str:
        if self.mode == "cloud" and self._client is not None:
            resp = await self._client.areflect(
                bank_id=self.bank_id,
                query=query,
                budget="mid",
            )
            return getattr(resp, "text", str(resp))

        memories = await self.recall(query, limit=12)
        memories.sort(key=lambda m: m.get("timestamp", ""))
        if not memories:
            return "No memories stored yet. Seed the 6-month timeline first."
        lines = [f"- ({m.get('context', 'signal')}) {m.get('text', '')}" for m in memories]
        return "Local chronological synthesis context (switch to cloud mode for Hindsight reflect):\n" + "\n".join(lines)

    async def list_memories(self, limit: int = 50) -> list[dict[str, Any]]:
        if self.mode == "cloud" and self._client is not None:
            if hasattr(self._client, "alist_memories"):
                resp = await self._client.alist_memories(bank_id=self.bank_id, limit=limit, offset=0)
            elif hasattr(self._client, "list_memories"):
                resp = await asyncio.to_thread(
                    self._client.list_memories, bank_id=self.bank_id, limit=limit, offset=0
                )
            else:
                return await self.recall("VeloScale pricing product hiring security fintech", limit=limit)

            raw_items = getattr(resp, "items", None) or []
            out: list[dict[str, Any]] = []
            for item in raw_items:
                if isinstance(item, dict):
                    meta = item.get("metadata") or {}
                    text = item.get("text") or item.get("content") or str(item)
                    mtype = item.get("type", "world")
                else:
                    meta = getattr(item, "metadata", None) or {}
                    text = getattr(item, "text", None) or getattr(item, "content", str(item))
                    mtype = getattr(item, "type", "world")
                out.append(
                    {
                        "text": text,
                        "type": mtype,
                        "context": meta.get("context", "competitor_signal"),
                        "timestamp": meta.get("timestamp", ""),
                        "metadata": meta,
                    }
                )
            return out

        return self._load_local()
