# Qdrant → pgvector + MinIO Implementation Plan


**Goal:** RAG parçaları `odineapa-pg` içindeki `uysm_rag` veritabanında (pgvector), PDF'ler MinIO'da olsun; Qdrant kalmasın.

**Architecture:** `rag/qdrant_store.py` yerine `rag/pg_store.py` (SQL) ve `rag/s3_store.py` (MinIO) gelir. Dönen veri biçimleri korunur. Mac'teki uygulama Orin'e SSH tüneliyle bağlanır.

**Tech Stack:** Python, FastAPI, `psycopg[binary]`, `minio`, PostgreSQL 16 + pgvector, React/MUI.

**Spec:** `docs/superpowers/specs/2026-12-07-pgvector-minio-design.md`

## Global Constraints

- Veritabanında silme yok: uygulama kodunda `DELETE`, `TRUNCATE`, `DROP` geçmez; `uysm_app` yalnızca SELECT, INSERT, UPDATE.
- `odineapa` veritabanına dokunulmaz. `docker compose down` ve `-v` kullanılmaz.
- Testler yalnızca Mac'teki tek kullanımlık konteynere yazar, Orin'e asla.
- Orin adımlarını kullanıcı çalıştırır. Parolalar Orin'de üretilir, sohbete yazılmaz.
- Commit'ler yerel `pgvector-minio` dalına. Push yok.
- Qdrant konteyneri ve verisi ayrıca onay alınmadan kaldırılmaz.

## Review Focus

1. Gizlenen koleksiyon BM25 önbelleğinden de çıkmalı (Task 4).
2. Türkçe karakterli dosya adı açılabilmeli (Task 4).
3. Farklı boyutlu embedding reddedilmeli, eski veri kalmalı (Task 1).
4. Yükleme yarıda kalırsa (MinIO veya DB kapalı) yarım belge görünmemeli (Task 2).
5. Aynı dosya yeniden yüklenince arama yalnızca yenisini döndürmeli (Task 1).

---

### Task 1: Depo katmanı (`pg_store`)

**Files:**
- Create: `deploy/orin/schema.sql`, `rag/pg_store.py`, `tests/test_pg_store.py`
- Modify: `rag/config.py`, `web_backend/requirements.txt` (`psycopg[binary]>=3.2`, `minio>=7.2`)

**Interfaces (Produces):**
- Config: `PG_DSN`, `S3_ENDPOINT`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `S3_BUCKET` (varsayılan `uysm-documents`); `DEFAULT_COLLECTION_NAME` artık `RAG_COLLECTION` okur.
- `save_document(*, document_id: str, collection: str, source: str, s3_key: str, embed_model: str, rows: list[dict]) -> None`
  - row: `{"collection", "id", "text", "parent_id": str|None, "embedding": list[float]|None, "metadata": dict}`
  - Tek transaction: boyut kontrolü (`DimensionMismatch(ValueError)`), aynı `collection`+`source` eski belgeye `hidden_at`, sonra insert.
- `search(collection, vector, limit, score_threshold, offset=0) -> list[dict]` → `{"id", "score", "payload": {**metadata, "text", "parent_id"}}`, skor `1 - (embedding <=> q)`, yalnızca aynı boyut.
- `get_records(collection, ids=None, source=None) -> list[tuple[str, dict]]`
- `list_collections() -> list[str]`: görünür belgelerin farklı `chunks.collection` değerleri (`_parents`/`_children` adları dahil; `collection_options_for_embed` bunları ayrıştırır).
- `hide_collection(name) -> int`: `chunks.collection = name` satırı olan belgeleri gizler; smart modda `_children` veya `_parents` adı bütün belgeyi gizler.
- `list_documents() -> list[dict]` (`id, collection, source, embed_model, created_at`), `get_document(document_id) -> dict|None` (+`s3_key`; geçersiz uuid veya gizli → None), `ping() -> None`
- `_select_unique_parent_hits` (aynen taşınır), `_retrieve_parent_docs(parent_collection, parent_ids_ordered, child_info)`, `inspect_parent_child_integrity(base_collection, source=None)`
- Bütün okuma fonksiyonları `hidden_at is null` belgelerle sınırlıdır.

- [ ] **Step 1:** `git switch -c pgvector-minio`; `uv venv .venv --python 3.11 && uv pip install -r requirements.txt pytest httpx`. `.venv/bin/pytest -q` ile başlangıç sonucunu kaydet.
- [ ] **Step 2:** `deploy/orin/schema.sql`:

```sql
\set ON_ERROR_STOP on
CREATE ROLE uysm_app LOGIN PASSWORD :'app_password';
CREATE DATABASE uysm_rag;
\connect uysm_rag
CREATE EXTENSION vector;
CREATE TABLE documents (
  id uuid PRIMARY KEY,
  collection text NOT NULL,
  source text NOT NULL,
  s3_key text NOT NULL,
  embed_model text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  hidden_at timestamptz
);
CREATE TABLE chunks (
  document_id uuid NOT NULL REFERENCES documents(id),
  collection text NOT NULL,
  id uuid NOT NULL,
  parent_id uuid,
  text text NOT NULL,
  embedding vector,
  metadata jsonb NOT NULL DEFAULT '{}',
  PRIMARY KEY (document_id, id)
);
CREATE INDEX chunks_collection_idx ON chunks (collection);
GRANT USAGE ON SCHEMA public TO uysm_app;
GRANT SELECT, INSERT, UPDATE ON documents, chunks TO uysm_app;
```

- [ ] **Step 3:** Docker Desktop'ı aç, test veritabanını kur:

```bash
docker run -d --name uysm-pgtest -e POSTGRES_PASSWORD=test -p 127.0.0.1:55432:5432 pgvector/pgvector:pg16
```
```bash
docker exec -i uysm-pgtest psql -U postgres -v app_password=test < deploy/orin/schema.sql
```

- [ ] **Step 4:** `tests/test_pg_store.py` (başarısız olacak). `PG_TEST_DSN=postgresql://uysm_app:test@127.0.0.1:55432/uysm_rag` yoksa modül atlanır; her test benzersiz koleksiyon adı kullanır.

```python
def test_reupload_hides_previous_version(col):
    save(col, "a.pdf", text="eski", vec=[1, 0])
    save(col, "a.pdf", text="yeni", vec=[1, 0])
    assert [h["payload"]["text"] for h in pg_store.search(col, [1, 0], 5, 0.5)] == ["yeni"]

def test_dimension_mismatch_is_rejected_and_old_data_stays(col):
    save(col, "a.pdf", text="eski", vec=[1, 0])
    with pytest.raises(pg_store.DimensionMismatch):
        save(col, "a.pdf", text="yeni", vec=[1, 0, 0])
    assert pg_store.get_records(col)[0][1]["text"] == "eski"

def test_search_applies_threshold(col):
    save(col, "a.pdf", text="x", vec=[0, 1])
    assert pg_store.search(col, [1, 0], 5, 0.5) == []

def test_hidden_collection_disappears(col):
    doc = save(col, "a.pdf", text="x", vec=[1, 0])
    assert pg_store.hide_collection(col) == 1
    assert col not in pg_store.list_collections()
    assert pg_store.get_document(doc) is None

def test_hiding_smart_children_hides_parents_too(col):
    save_smart(col, "a.pdf")          # one document, rows in f"{col}_parents" and f"{col}_children"
    assert pg_store.hide_collection(f"{col}_children") == 1
    assert not {f"{col}_parents", f"{col}_children"} & set(pg_store.list_collections())

@pytest.mark.parametrize("sql", ["DELETE FROM chunks", "TRUNCATE chunks", "DROP TABLE chunks"])
def test_app_role_cannot_delete(sql):
    with pytest.raises((psycopg.errors.InsufficientPrivilege,)):
        with psycopg.connect(DSN) as conn:
            conn.execute(sql)
```

- [ ] **Step 5:** `rag/pg_store.py`'yi yaz. Vektör parametresi `'[..]'::vector` metni olarak geçer (ek paket yok). Her çağrı kendi bağlantısını açar.
- [ ] **Step 6:** `PG_TEST_DSN=... .venv/bin/pytest tests/test_pg_store.py -q` → hepsi PASS.
- [ ] **Step 7:** Commit `feat: add pgvector store`.

### Task 2: MinIO ve indeksleme

**Files:**
- Create: `rag/s3_store.py`
- Modify: `rag/indexing.py`, `rag/smart_indexing.py`, `tests/test_rag_helpers.py`

**Interfaces:**
- Consumes: Task 1 `save_document`.
- Produces: `s3_store.put_pdf(key, path)`, `s3_store.open_pdf(key) -> Iterator[bytes]`, `s3_store.ping()`.
- `index_pdfs` ve `index_pdfs_smart`: `qdrant_url` parametresi kalkar; süre anahtarı `qdrant_upsert_sec` → `db_write_sec`, ilerleme adı `db_write`.
- BM25 çağrısı bu görevde eski biçimde kalır: `invalidate_bm25_cache(QDRANT_URL, name)`. Task 3 değiştirir.

- [ ] **Step 1:** Mevcut iki indeksleme testini sahte `pg_store`/`s3_store` ile yeniden yaz, şunları ekle:

```python
def test_index_pdfs_stores_file_then_saves_document(...):
    assert calls == ["put_pdf", "save_document"]
    assert saved["source"] == "doc.pdf"          # tmp yolu değil, dosya adı
    assert saved["s3_key"] == f"{saved['document_id']}/doc.pdf"

def test_index_pdfs_saves_nothing_when_upload_fails(...):
    # put_pdf raises ConnectionError
    with pytest.raises(ConnectionError): ...
    assert saved == {}
```

- [ ] **Step 2:** Testlerin başarısız olduğunu gör.
- [ ] **Step 3:** Her PDF ayrı belge: yeni `uuid4`, önce `put_pdf`, sonra `save_document`. Satır `metadata["source"]` dosya adıdır. Metin çıkmayan PDF kaydedilmez (bugünkü davranış). Smart modda tek belge: `collection=base`, satırlar `{base}_parents` (embedding None) ve `{base}_children`; parent/child tutarlılığı kayıttan önce bellekte denetlenir, bozuksa `RuntimeError`.
- [ ] **Step 4:** İndeksleme testleri PASS.
- [ ] **Step 5:** Commit `feat: index into pgvector and store PDFs in MinIO`.

### Task 3: Arama ve Qdrant'ın koddan çıkması

**Files:**
- Modify: `rag/indexing.py`, `rag/smart_indexing.py` (yalnızca `invalidate_bm25_cache(name)` çağrısı), `rag/retrieval.py`, `rag/bm25.py`, `pipeline.py`, `scripts/evaluation/batch_eval.py`, `scripts/evaluation/run_rag_ablation.py`, `scripts/rag/check_index_integrity.py`, `tests/test_rag_helpers.py`
- Delete: `rag/qdrant_store.py` (kod dosyası)

**Interfaces:**
- Consumes: Task 1.
- Produces: `retrieve_*` fonksiyonlarında `qdrant_url` yok; `invalidate_bm25_cache(collection_name: str | None = None)` (None → hepsi); önbellek anahtarı koleksiyon adıdır. `--qdrant-url` seçenekleri kalkar.

- [ ] **Step 1:** Qdrant sahtelerini kullanan testleri `pg_store` sahtelerine çevir; `_qdrant_query_points_compat` testlerini kaldır. Beklenen çıktılar aynı kalır.
- [ ] **Step 2:** Kodu değiştir, `qdrant_store.py`'yi kaldır, `qdrant-client` bağımlılığını çıkar.
- [ ] **Step 3:** `PG_TEST_DSN=... .venv/bin/pytest -q` → Task 1 Step 1'deki başlangıçta geçen her şey geçer. `grep -rn "qdrant_store\|get_qdrant_client\|qdrant_url" --include=*.py rag pipeline.py scripts tests` → yalnızca `scripts/archive` ve `web_backend`.
- [ ] **Step 4:** Commit `refactor: retrieve from pgvector`.

### Task 4: Web API

**Files:**
- Modify: `web_backend/main.py`, `web_backend/compat.py`, `web_backend/schemas.py`
- Test: `tests/test_documents_api.py`

**Interfaces (Produces):**
- `GET /api/collections` → `{collections, error}`
- `POST /api/collections/{name}/hide` → `SimpleMessageResponse`
- `GET /api/documents` → `{documents, error}`
- `GET /api/documents/{document_id}/file` → `application/pdf`, `Content-Disposition: inline; filename*=UTF-8''<url-encoded>`
- Bağlantı durumu: `qdrant_ok/qdrant_message` → `db_ok/db_message`, `s3_ok/s3_message`. Config'ten `qdrant_url` çıkar. `DELETE /api/qdrant/collections/{name}` kaldırılır.

- [ ] **Step 1:** Testler (FastAPI `TestClient`, sahte depolar):

```python
def test_hide_clears_bm25_cache(client, fake_store):
    bm25._BM25_CACHE["docs"] = object()
    assert client.post("/api/collections/docs/hide").json()["success"]
    assert not bm25._BM25_CACHE

def test_file_with_turkish_name(client, fake_store):   # source="şartname ğ.pdf"
    r = client.get(f"/api/documents/{DOC}/file")
    assert r.status_code == 200 and r.content == b"%PDF"
    assert "filename*=UTF-8''%C5%9Fartname%20%C4%9F.pdf" in r.headers["content-disposition"]

def test_unknown_document_is_404(client, fake_store):
    assert client.get("/api/documents/not-a-uuid/file").status_code == 404

def test_upload_strips_directories_from_filename(client, captured_paths):
    # filename="../../evil.pdf"
    assert Path(captured_paths[0]).name == "evil.pdf"
    assert Path(captured_paths[0]).parent == ensure_tmp_dir()
```

- [ ] **Step 2:** Başarısız → uygula → PASS. Tam test takımı PASS.
- [ ] **Step 3:** `.env.example` (`PG_DSN`, `S3_*`, `RAG_COLLECTION`; `QDRANT_*` çıkar) ve `README.md`'yi güncelle; README'ye tünel komutunu ekle.
- [ ] **Step 4:** Commit `feat: documents API and hide instead of delete`.

### Task 5: Arayüz

**Files:** Modify: `web_frontend/src/pages/ManagePage.tsx`, `IndexPage.tsx`, `components/ConnectionHeader.tsx`, `App.tsx`

**Interfaces:** Consumes: Task 4 uçları.

- [ ] **Step 1:** Yönetim sayfası: "Koleksiyonu Gizle" (onay metni: "Veri silinmez, aramalardan ve listeden kalkar.") ve belge listesi (dosya adı, koleksiyon, tarih, "Aç" → yeni sekmede dosya ucu, `api` ile aynı taban adres). Ollama model silme olduğu gibi kalır.
- [ ] **Step 2:** Qdrant yazılarını ve `qdrant_upsert_sec` / `qdrant_url` kullanımlarını güncelle.
- [ ] **Step 3:** `cd web_frontend && npm ci && npm run build` → hatasız.
- [ ] **Step 4:** Commit `feat: document list and hide in UI`.

### Task 6: Orin — pgvector (kullanıcı çalıştırır)

**Files:** Create: `deploy/orin/Dockerfile.pg`, `deploy/orin/README.md`

- [ ] **Step 1: Bilgi topla** (salt okunur): compose dosyası ve servis adı (`com.docker.compose.*` etiketleri), veri birimi, `df -h /`, veritabanı listesi. Birim adı yoksa veya compose dosyası bulunamazsa DUR.
- [ ] **Step 2: Yedek:** `pg_dumpall` → `~/uysm-rag/backup-YYYYMMDD.sql`. Son satırlarda `database cluster dump complete` görülmeli. `scp` ile Mac'e kopyala.
- [ ] **Step 3: İmaj:** çalışan imajı etiketle, sonra üstüne kur:

```bash
sudo docker tag "$(sudo docker inspect -f '{{.Image}}' odineapa-pg)" uysm/pg-base:16
```
```dockerfile
FROM uysm/pg-base:16
RUN apt-get update && apt-get install -y --no-install-recommends postgresql-16-pgvector && rm -rf /var/lib/apt/lists/*
```
Etiket: `uysm/odineapa-pg:16-pgvector`.
- [ ] **Step 4:** Compose dosyasını `.bak` kopyala, `pg` servisinin `image:` satırını değiştir. Kullanıcının seçtiği anda `docker compose up -d --no-deps <servis>`.
- [ ] **Step 5: Doğrula:** `odineapa-pg` ve `odineapa-app` healthy; `process_templates` satır sayısı yedek öncesiyle aynı. Değilse `.bak` dosyasını geri koy ve aynı komutla dön.
- [ ] **Step 6:** `openssl rand -hex 24` ile parola üretip `~/uysm-rag/.env`'e yaz (chmod 600); `schema.sql`'i bu parolayla `psql`'e ver. `\dt` iki tabloyu göstermeli.

### Task 7: Orin — MinIO ve uçtan uca doğrulama

**Files:** Create: `deploy/orin/docker-compose.minio.yml`, `deploy/orin/minio-policy.json`; Modify: `deploy/orin/README.md`

- [ ] **Step 1:** `ss -ltn` ile 9000 ve 9001'in boş olduğunu gör. Compose: `minio/minio` imajını Orin'de çek, arm64 olduğunu doğrula, compose'da çekilen digest'e sabitle, portlar `127.0.0.1:9000`, `127.0.0.1:9001`, kalıcı birim, kök parolası `.env`'den, `restart: unless-stopped`.
- [ ] **Step 2:** `mc` ile `uysm-documents` kovası ve `uysm_app` kullanıcısı. Politika yalnızca `s3:GetObject`, `s3:PutObject`, `s3:ListBucket`, `s3:GetBucketLocation`. `mc rm` bu kullanıcıyla "Access Denied" vermeli.
- [ ] **Step 3:** Mac'te tünel (spec'teki komut), parolaları kullanıcı `.env`'e yazar.
- [ ] **Step 4:** Spec'in başarı ölçütünü sırayla doğrula (yükle, dört arama modu, PDF'i aç, DELETE reddi, `odineapa` çalışıyor).
- [ ] **Step 5:** Kullanıcıya Qdrant konteynerini ve verisini kaldırma onayını sor. Onaysız dokunma.
