# Qdrant yerine pgvector + MinIO

Tarih: 2026-12-07. Durum: onay bekliyor.

## Amaç
- RAG parçaları ve vektörleri Orin'deki `odineapa-pg` içinde dursun (pgvector).
- Yüklenen PDF'ler MinIO'da saklansın ve arayüzden tekrar açılabilsin.
- Qdrant kullanılmasın.

## Kesin kural
Veritabanında silme yapılmaz. `odineapa` veritabanına hiç dokunulmaz.

## Yaklaşımlar
- A: Ayrı bir Postgres konteyneri. Canlı sisteme dokunmaz, ikinci bir Postgres çalışır.
- **B (seçilen): `odineapa-pg` içinde yeni `uysm_rag` veritabanı.** Tek Postgres. Yedek ve kısa kesinti gerekir.

## Orin tarafı
1. Önce `pg_dumpall` ile yedek alınır, bir kopyası Mac'e çekilir.
2. İmaj: mevcut `postgres:16` imajının üzerine `postgresql-16-pgvector` paketi eklenir (iki satırlık Dockerfile). Taban aynı kalır.
3. `odineapa` compose dosyasındaki imaj satırı değişir, yalnızca `pg` servisi yeniden oluşturulur. Mevcut veri birimi korunur. `down -v` kullanılmaz.
4. Geri dönüş: imaj satırı eski haline alınır.
5. `uysm_rag` veritabanı, `vector` eklentisi ve `uysm_app` rolü oluşturulur.
6. MinIO ayrı bir compose projesinde, kalıcı birimle, yalnızca `127.0.0.1` üzerinde çalışır.

## Silmeme güvencesi
- `uysm_app` yalnızca SELECT ve INSERT yapabilir, UPDATE yalnızca `documents.hidden_at` içindir. DELETE ve TRUNCATE yetkisi yoktur, tabloların sahibi değildir.
- MinIO kovasında sürümleme açıktır: üzerine yazma eski kopyayı korur.
- MinIO kullanıcısında nesne silme yetkisi yoktur. Her yüklemenin anahtarı benzersizdir, üzerine yazılmaz.
- Aynı koleksiyona aynı adlı PDF yeniden yüklenirse yeni kayıt eklenir, eskisi gizlenir (tek transaction).
- "Koleksiyonu Sil" düğmesi "Gizle" olur.
- Farklı vektör boyutuyla yükleme reddedilir (eski kod koleksiyonu silip yeniden kuruyordu).

## Tablolar
```sql
documents(
  id uuid primary key,
  collection text not null,      -- bugünkü Qdrant koleksiyon adı
  source text not null,          -- dosya adı
  s3_key text not null,
  embed_model text not null,
  created_at timestamptz not null default now(),
  hidden_at timestamptz
)
chunks(
  document_id uuid not null references documents(id),
  id uuid not null,              -- bugünkü uuid5 kimliği
  parent_id uuid,                -- smart child için
  text text not null,
  embedding vector,              -- parent satırlarında boş
  metadata jsonb not null default '{}',
  primary key (document_id, id)
)
```
`chunks` tablosunda da `collection text not null` vardır: smart modda bugünkü `_parents` / `_children` adları orada korunur, `documents.collection` taban addır (bir PDF tek belge satırı olur). Plan yazılırken eklendi.

Vektör indeksi yoktur, arama tam taramadır: yaklaşık 900 parça için yeterli. Parça sayısı on binlere çıkarsa model başına HNSW indeksi eklenir.

## Kod değişikliği (`uysm-edge-llm-evaluator`)
- `rag/qdrant_store.py` yerine `rag/pg_store.py`. Dönen veri biçimi aynı kalır.
- `indexing.py`, `smart_indexing.py`, `retrieval.py`, `bm25.py`: yeni depoyu kullanır. Skor `1 - kosinüs uzaklığı`, eşik aynı. Gizli belgeler hiçbir sorguya girmez.
- `web_backend`: koleksiyon listeleme ve gizleme, belge listesi, `GET /api/documents/{id}/file` (PDF'i MinIO'dan aktarır, tarayıcı MinIO'ya doğrudan erişmez).
- Yüklemede dosya adı `Path(name).name` ile temizlenir.
- `web_frontend`: Yönetim sayfasında belge listesi ve "Aç" düğmesi, "Sil" yerine "Gizle", Qdrant yazıları güncellenir.
- `pipeline.py`, `scripts/`, testler, `.env.example`, bağımlılıklar (`psycopg`, `minio`; `qdrant-client` çıkar).

## Bağlantı (benim kararım)
Uygulama Mac'te çalışmaya devam eder. Postgres ve MinIO'ya SSH tüneliyle bağlanır, ağa yeni port açılmaz.

```bash
ssh -N -L 5433:127.0.0.1:5433 -L 9000:127.0.0.1:9000 odine@192.168.0.129
```

## Qdrant
Veriler taşınmaz. Yeni sistem doğrulandıktan sonra, ayrıca onay alınarak konteyner ve verisi kaldırılır.

## Başarı ölçütü
PDF yüklenir, dört arama modu (Klasik, Smart, BM25 Klasik, BM25 Smart) sonuç döndürür, PDF arayüzden açılır, `uysm_app` ile DELETE denemesi reddedilir, `odineapa` uygulaması eskisi gibi çalışır.

## Riskler
- `odineapa` başka bir yerden yeniden dağıtılırsa imaj `postgres:16`'ya dönebilir. Değişiklik o projenin compose dosyasının asıl kaynağına da işlenmelidir.
- Resmi `minio/minio` imajı artık indirilemiyor. Chainguard'ın derlediği MinIO imajı digest'e sabitli kullanılır.

## Kapsam dışı
Eski verinin taşınması, belge sürüm geçmişi ekranı, gizleneni geri getirme düğmesi, PDF dışı dosyalar.

## Plana bırakılanlar
Compose dosyasının yeri, veri biriminin adı, boş disk alanı, MinIO imaj etiketi.
