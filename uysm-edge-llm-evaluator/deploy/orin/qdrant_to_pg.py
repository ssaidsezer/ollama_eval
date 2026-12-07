"""Copy one Qdrant collection into uysm_rag, vectors as they are.

Runs inside the uysm-file-page container (it has rag.pg_store and PG_DSN as uysm_app).
  sudo docker exec -i uysm-file-page python - < deploy/orin/qdrant_to_pg.py          # look only
  sudo docker exec -i uysm-file-page python - yaz < deploy/orin/qdrant_to_pg.py      # write
Only INSERTs; refuses to run twice.
"""

import json
import sys
import urllib.request
import uuid
from collections import defaultdict

from rag import pg_store

QDRANT = "http://127.0.0.1:6333"
COLLECTION = "uysm_embeddinggemma_300m_800c_200ov"
EMBED_MODEL = "embeddinggemma-300m (8081 servisi, Qdrant'tan kopya)"
WRITE = sys.argv[1:] == ["yaz"]


def post(path, body):
    req = urllib.request.Request(
        QDRANT + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)["result"]


points, offset = [], None
while True:
    page = post(
        f"/collections/{COLLECTION}/points/scroll",
        {"limit": 256, "with_payload": True, "with_vector": True, "offset": offset},
    )
    points += page["points"]
    offset = page.get("next_page_offset")
    if offset is None:
        break

by_source = defaultdict(list)
for p in points:
    payload = dict(p.get("payload") or {})
    vector = p["vector"]
    if isinstance(vector, dict):  # named vectors: the collection has exactly one
        (vector,) = vector.values()
    text = payload.pop("text", "") or ""
    source = str(payload.pop("source", "") or "bilinmeyen")
    try:
        chunk_id = str(uuid.UUID(str(p["id"])))
    except ValueError:
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"qdrant:{COLLECTION}:{p['id']}"))
    by_source[source].append(
        {"collection": COLLECTION, "id": chunk_id, "parent_id": None, "text": text,
         "embedding": vector, "metadata": payload}
    )

dims = {len(r["embedding"]) for rows in by_source.values() for r in rows}
keys = sorted({k for rows in by_source.values() for r in rows for k in r["metadata"]})
print(f"nokta: {len(points)}  belge: {len(by_source)}  boyut: {dims}  diger alanlar: {keys}")
for source, rows in sorted(by_source.items()):
    print(f"  {len(rows):4d}  {source}")

with pg_store._connect() as conn:
    already = conn.execute("SELECT count(*) FROM chunks WHERE collection = %s", (COLLECTION,)).fetchone()[0]
if already:
    sys.exit(f"uysm_rag'de bu koleksiyonda zaten {already} parca var. Hicbir sey yazilmadi.")
if not WRITE:
    sys.exit("Sadece bakildi. Yazmak icin sonuna 'yaz' ekle.")

for source, rows in by_source.items():
    pg_store.save_document(
        document_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"qdrant:{COLLECTION}:{source}")),
        collection=COLLECTION,
        source=source,
        s3_key=f"qdrant-kopya/{source}",  # no file in MinIO: the page shows "dosya depoda yok"
        embed_model=EMBED_MODEL,
        rows=rows,
    )
with pg_store._connect() as conn:
    done = conn.execute("SELECT count(*) FROM chunks WHERE collection = %s", (COLLECTION,)).fetchone()[0]
print(f"yazildi: {done} parca")
