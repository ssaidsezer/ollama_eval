import pytest

from rag import config, embeddings


class _Resp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_service_model_calls_embedding_url_once_per_text(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return _Resp({"embedding": [float(len(json["text"]))]})

    monkeypatch.setattr(config, "EMBEDDING_URL", "http://orin:8081/embed")
    monkeypatch.setattr(embeddings.requests, "post", fake_post)

    out = embeddings.get_embeddings(["ab", "abc"], model=config.EMBEDDING_SERVICE_MODEL)

    assert out == [[2.0], [3.0]]
    assert calls == [("http://orin:8081/embed", {"text": "ab"}), ("http://orin:8081/embed", {"text": "abc"})]


def test_service_model_without_url_fails_clearly(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_URL", "")
    with pytest.raises(ValueError, match="EMBEDDING_URL"):
        embeddings.get_embeddings(["x"], model=config.EMBEDDING_SERVICE_MODEL)


def test_service_model_name_matches_the_restored_collection():
    from web_backend.compat import collection_options_for_embed

    classic, _ = collection_options_for_embed(
        ["uysm_embeddinggemma_300m_800c_200ov"], config.EMBEDDING_SERVICE_MODEL
    )
    assert classic == ["uysm_embeddinggemma_300m_800c_200ov"]
