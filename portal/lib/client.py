"""HTTP client for the Churn Prediction API. The portal never imports `src/`."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import httpx

BATCH_CHUNK = 500


class ChurnApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        admin_token: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        headers = {"X-Admin-Token": admin_token} if admin_token else None
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport, headers=headers)

    def _get(self, path: str, **params: Any) -> dict[str, Any]:
        response = self._client.get(path, params=params or None)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: dict[str, Any], **params: Any) -> dict[str, Any]:
        query = {key: str(value).lower() for key, value in params.items()} or None
        response = self._client.post(path, json=payload, params=query)
        response.raise_for_status()
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def model_info(self) -> dict[str, Any]:
        return self._get("/model/info")

    def list_models(self) -> dict[str, Any]:
        return self._get("/models")

    def promote(self, version: str) -> dict[str, Any]:
        return self._post(f"/models/{version}/promote", {})

    def rollback(self) -> dict[str, Any]:
        return self._post("/models/rollback", {})

    def predict(self, records: Sequence[dict[str, Any]], *, track: bool = True) -> dict[str, Any]:
        """Score records. `track=False` keeps what-if scenarios out of drift monitoring."""
        return self._post("/predict", {"records": list(records)}, track=track)

    def predict_many(
        self,
        records: Sequence[dict[str, Any]],
        *,
        chunk_size: int = BATCH_CHUNK,
        on_progress: Callable[[int, int], None] | None = None,
        track: bool = True,
    ) -> dict[str, Any]:
        """Score any number of records in chunks; returns one merged response."""
        predictions: list[dict[str, Any]] = []
        response: dict[str, Any] = {}
        total = len(records)
        for start in range(0, total, chunk_size):
            response = self.predict(records[start : start + chunk_size], track=track)
            predictions.extend(response["predictions"])
            if on_progress:
                on_progress(min(start + chunk_size, total), total)
        return {
            "model": response.get("model"),
            "threshold": response.get("threshold"),
            "n_records": len(predictions),
            "predictions": predictions,
        }

    def drift_status(self, refresh: bool = False) -> dict[str, Any]:
        return self._get("/monitoring/drift", refresh=str(refresh).lower())

    def drift_check(self, records: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return self._post("/monitoring/drift/check", {"records": list(records)})


def describe_error(exc: Exception) -> str:
    """Readable message for API errors, including FastAPI validation details."""
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            detail = exc.response.json().get("detail")
        except ValueError:
            detail = exc.response.text
        if isinstance(detail, list):
            parts = []
            for item in detail[:5]:
                location = " → ".join(str(p) for p in item.get("loc", [])[1:])
                parts.append(f"{location}: {item.get('msg')}")
            detail = "; ".join(parts)
        return f"API error {exc.response.status_code}: {detail}"
    if isinstance(exc, httpx.HTTPError):
        return f"Could not reach the API: {exc}"
    return str(exc)
