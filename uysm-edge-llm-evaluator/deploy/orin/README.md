# Orin kurulumu (MinIO, dosya sayfası)

Bu proje veritabanı şeması kurmaz. `documents` ve `chunks` tabloları OdineAPA'nın:
`odineapa` veritabanında, OdineAPA'nın alembic migration'ı (`fa61ef18609b`) ve ORM modelleri
(`src/odineapa/db/models/rag_*.py`) kurar; pgvector'lü Postgres imajını da OdineAPA derler.
Bu proje yalnızca `uysm_app` kullanıcısıyla bağlanır, okur, yazar, gizler; silemez.

Komutları sırayla Orin'de çalıştır. Bir adım beklenen sonucu vermezse dur.
`docker compose down` kullanma.

Dosyaları Mac'ten kopyala (proje kökünden):

```bash
ssh odine@192.168.0.129 mkdir -p uysm-rag
```

```bash
scp deploy/orin/* odine@192.168.0.129:uysm-rag/
```

## 1. Önkoşul: OdineAPA

OdineAPA `fa61ef18609b` ya da sonrasıyla kurulu olmalı (`./deploy.sh`). Kontrol:

```bash
sudo docker exec odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "select version_num from alembic_version" -c "\dt chunks"'
```

Beklenen: alembic sürümü ve `chunks`. Tablo yoksa dur: OdineAPA'yı güncelleyen kişiye sor.

## 2. Parolalar ve `uysm_app`

Parolalar yalnızca henüz yoksa üretilir, bu yüzden komutu yeniden çalıştırmak onları bozmaz:

```bash
cd ~/uysm-rag && { grep -qs '^APP_DB_PASSWORD=' .env || (umask 077; printf 'APP_DB_PASSWORD=%s\nMINIO_ROOT_USER=uysm_root\nMINIO_ROOT_PASSWORD=%s\nAPP_S3_PASSWORD=%s\n' "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" >> .env); }
```

`uysm_app` yoksa aç. Yetkiler OdineAPA'nın migration'ındakilerle aynı (rol migration'dan önce varsa
migration bunları kendisi verir):

```bash
cd ~/uysm-rag && set -a && . ./.env && set +a
printf "CREATE ROLE uysm_app LOGIN PASSWORD '%s';\nGRANT SELECT, INSERT ON documents, chunks TO uysm_app;\nGRANT UPDATE (hidden_at) ON documents TO uysm_app;\n" "$APP_DB_PASSWORD" | sudo docker exec -i odineapa-pg sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

Silmenin reddedildiğini gör (`permission denied` beklenir):

```bash
echo 'SET ROLE uysm_app; DELETE FROM chunks;' | sudo docker exec -i odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

## 3. MinIO

İmaj: Chainguard'ın derlediği MinIO (`docker-compose.minio.yml` ve `setup-minio.sh` içinde digest'e
sabitli). Resmi `minio/minio` artık indirilemiyor.

`ss -ltn | grep -E ':900[01] '` boş dönmeli, sonra:

```bash
~/uysm-rag/setup-minio.sh
```

Beklenen: `Silme reddedildi.` ve `MinIO hazır.`

## 4. Mac tarafı

Vektör modeli Orin'deki Ollama'da yoksa indir (yaklaşık 620 MB):

```bash
sudo docker exec ollama ollama pull embeddinggemma
```

Parolaları `~/uysm-rag/.env` dosyasından Mac'teki proje `.env` dosyasına kendin yaz
(`.env.example`: `PG_DSN`, `S3_SECRET_KEY`; `PG_DSN` veritabanı `odineapa`). Tüneli aç:

```bash
ssh -N -L 5433:127.0.0.1:5433 -L 9000:127.0.0.1:9000 odine@192.168.0.129
```

Son kontrol: uygulamayı başlat; bir PDF yükle, dört arama modunda (Klasik, Smart, BM25 Klasik, BM25 Smart)
sonuç al, Yönetim sayfasından PDF'i aç ve `odineapa` uygulamasının eskisi gibi çalıştığını gör.


## 5. Dosya sayfası (yükle, indir, indeksle)

Mac'ten, proje kökünden kodu kopyala:

```bash
COPYFILE_DISABLE=1 tar --no-xattrs -czf - --exclude __pycache__ file_page rag web_backend/__init__.py web_backend/compat.py web_backend/jobs.py deploy/orin/docker-compose.page.yml | ssh odine@192.168.0.129 'mkdir -p uysm-rag/page && tar xzf - -C uysm-rag/page'
```

Orin'de `ss -ltn | grep ':8765 '` boş dönmeli (güncellemede sayfanın kendisi görünür). Kur ya da güncelle:

```bash
cd ~/uysm-rag && sudo docker compose --env-file "$HOME/uysm-rag/.env" -f page/deploy/orin/docker-compose.page.yml up -d --build
```

Mac'te tünel aç, tarayıcıda `http://localhost:8766` (Mac tarafında 8766):

```bash
ssh -N -L 8766:127.0.0.1:8765 odine@192.168.0.129
```

Giriş ekranı yoktur: Orin'e SSH ile girebilen herkes kullanabilir. Sayfada silme yoktur; dosyayı
MinIO'dan (yönetici hesabıyla) silersen indeks listesinde "dosya depoda yok" görünür, "Gizle" ile kaldır.
