# Orin kurulumu (pgvector + MinIO)

Komutları sırayla Orin'de çalıştır. Bir adım beklenen sonucu vermezse dur.
`docker compose down` kullanma.

Dosyaları Mac'ten kopyala (proje kökünden):

```bash
ssh odine@192.168.0.129 mkdir -p uysm-rag
```

```bash
scp deploy/orin/* odine@192.168.0.129:uysm-rag/
```

## 1. Bilgi (yalnızca okur)

```bash
sudo docker inspect odineapa-pg --format 'proje: {{index .Config.Labels "com.docker.compose.project"}}
klasör: {{index .Config.Labels "com.docker.compose.project.working_dir"}}
dosyalar: {{index .Config.Labels "com.docker.compose.project.config_files"}}
env dosyası: {{index .Config.Labels "com.docker.compose.project.environment_file"}}
servis: {{index .Config.Labels "com.docker.compose.service"}}{{range .Mounts}}
birim: {{.Name}} -> {{.Destination}}{{end}}'
df -h /
echo "SELECT datname FROM pg_database UNION ALL SELECT rolname FROM pg_roles WHERE rolname = 'uysm_app';" | sudo docker exec -i odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At'
```

Beklenen: proje, klasör, dosya ve servis dolu; `/var/lib/postgresql/data` için **adlı** bir birim.
Biri boşsa dur (`env dosyası` boş olabilir). Son listede `uysm_rag` ya da `uysm_app` varsa dur.
Bu değerler 4. adımda lazım.

## 2. Yedek

```bash
cd ~/uysm-rag && (umask 077; sudo docker exec odineapa-pg sh -c 'pg_dumpall -U "$POSTGRES_USER"' > backup-$(date +%Y%m%d).sql)
tail -n 5 ~/uysm-rag/backup-*.sql
sudo docker exec odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "select count(*) from process_templates"'
```

Beklenen: `PostgreSQL database cluster dump complete`. Sayıyı not et. Yedeği Mac'e al:

Yedek bütün `odineapa` verisini ve parola özetlerini içerir: iCloud'a eşitlenen bir klasöre (Masaüstü,
Belgeler) koyma.

```bash
mkdir -p -m 700 ~/uysm-backups && scp 'odine@192.168.0.129:uysm-rag/backup-*.sql' ~/uysm-backups/
```

## 3. pgvector'lü imaj

```bash
cd ~/uysm-rag && sudo docker tag "$(sudo docker inspect -f '{{.Image}}' odineapa-pg)" uysm/pg-base:16
sudo docker build -t uysm/odineapa-pg:16-pgvector - < Dockerfile.pg
```

Eski ve yeni imajın sistem kütüphanelerini karşılaştır:

```bash
for i in uysm/pg-base:16 uysm/odineapa-pg:16-pgvector; do echo "== $i"; sudo docker run --rm --entrypoint dpkg-query "$i" -W libc6 'libicu*' postgresql-16; done
```

Beklenen: `libc6` ve `libicu` sürümleri **aynı** (`postgresql-16` aynı ya da yeni bir alt sürüm olabilir).
`libc6` ya da `libicu` değiştiyse dur: mevcut metin indeksleri etkilenebilir.

## 4. Postgres'i yeni imaja geçir (kısa kesinti)

1. adımdaki değerleri yaz:

```bash
P=<proje>; D=<klasör>; F=<dosya>; S=<servis>
```

Compose dosyasını yedekle, sonra `pg` servisinin `image:` satırını `uysm/odineapa-pg:16-pgvector` yap:

```bash
cp "$F" "$F.bak"
```

Önce kuru çalıştırma (hiçbir şeyi değiştirmez):

```bash
sudo docker compose -p "$P" --project-directory "$D" -f "$F" up -d --no-deps --dry-run "$S"
```

(`--dry-run` Compose 2.17 veya üstü ister. Eski sürümde "unknown flag" der ve hiçbir şey yapmaz.)

Beklenen: yalnızca `odineapa-pg` için `Recreate` (`<kod>_odineapa-pg` gibi geçici bir ad normaldir).
Yeni birim (`Volume ... Created`), yeni ağ ya da başka bir servisin konteyneri görünürse **dur**. Birden çok dosya varsa her biri için `-f`, env dosyası
doluysa `--env-file <dosya>` ekle.

Uygun bir anda aynı komutu `--dry-run` olmadan çalıştır:

```bash
sudo docker compose -p "$P" --project-directory "$D" -f "$F" up -d --no-deps -t 60 "$S"
```

Kontrol: `odineapa-pg` ve `odineapa-app` healthy, `process_templates` sayısı aynı, 1. adımdaki `birim`
adı değişmemiş.
Geri dönüş: `cp "$F.bak" "$F"`, sonra aynı komut.

## 5. Parolalar ve veritabanı

Parolalar yalnızca henüz yoksa üretilir, bu yüzden komutu yeniden çalıştırmak onları bozmaz:

```bash
cd ~/uysm-rag && { grep -qs '^APP_DB_PASSWORD=' .env || (umask 077; printf 'APP_DB_PASSWORD=%s\nMINIO_ROOT_USER=uysm_root\nMINIO_ROOT_PASSWORD=%s\nAPP_S3_PASSWORD=%s\n' "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" "$(openssl rand -hex 24)" >> .env); }
```

```bash
cd ~/uysm-rag && set -a && . ./.env && set +a
{ printf '\\set app_password %s\n' "$APP_DB_PASSWORD"; cat schema.sql; } | sudo docker exec -i odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
sudo docker exec odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d uysm_rag -c "\dt"'
```

Beklenen: `documents` ve `chunks`. `schema.sql` yalnızca bir kez çalıştırılır.

Silmenin reddedildiğini gör (`permission denied` beklenir):

```bash
echo 'SET ROLE uysm_app; DELETE FROM chunks;' | sudo docker exec -i odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d uysm_rag'
```

## 6. MinIO

İmaj: Chainguard'ın derlediği MinIO (`docker-compose.minio.yml` ve `setup-minio.sh` içinde digest'e
sabitli). Resmi `minio/minio` artık indirilemiyor.

`ss -ltn | grep -E ':900[01] '` boş dönmeli, sonra:

```bash
~/uysm-rag/setup-minio.sh
```

Beklenen: `Silme reddedildi.` ve `MinIO hazır.`

## 7. Mac tarafı

Vektör modeli Orin'deki Ollama'da yoksa indir (yaklaşık 620 MB):

```bash
sudo docker exec ollama ollama pull embeddinggemma
```

Parolaları `~/uysm-rag/.env` dosyasından Mac'teki proje `.env` dosyasına kendin yaz
(`.env.example`: `PG_DSN`, `S3_SECRET_KEY`). Tüneli aç:

```bash
ssh -N -L 5433:127.0.0.1:5433 -L 9000:127.0.0.1:9000 odine@192.168.0.129
```

Son kontrol: uygulamayı başlat; bir PDF yükle, dört arama modunda (Klasik, Smart, BM25 Klasik, BM25 Smart)
sonuç al, Yönetim sayfasından PDF'i aç ve `odineapa` uygulamasının eskisi gibi çalıştığını gör.

**Not:** pgvector kurulduktan sonra Postgres'i düz `postgres:16` imajına döndürmek `uysm_rag` yüzünden
`pg_dumpall` yedeklerini hata verdirir. Bunu `odineapa` projesinden sorumlu kişiye söyle.

## 8. Dosya sayfası (yükle, indir, indeksle)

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


## 9. odineapa aramasını pgvector'a bağla

odineapa'nın `rag_query` adımı artık `uysm_rag`'de arar (kod değişikliği OdineAPA deposunda).
Bu depodan gereken iki dosyayı Orin'e kopyala:

```bash
tar --no-xattrs -czf - deploy/orin/odineapa_rag.sql deploy/orin/qdrant_to_pg.py | ssh odine@192.168.0.129 'mkdir -p uysm-rag/page && tar xzf - -C uysm-rag/page'
```

Orin'de salt-okur kullanıcıyı aç. Şifre Orin'de üretilir ve yalnızca `.env.orin` dosyasına yazılır:

```bash
cd ~/uysm-rag/page && RAG_PW=$(openssl rand -hex 24) && { printf '\\set pw %s\n' "$RAG_PW"; cat deploy/orin/odineapa_rag.sql; } | sudo docker exec -i odineapa-pg sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' && printf '\nRAG_DSN=postgresql://odineapa_rag:%s@127.0.0.1:5433/uysm_rag\n' "$RAG_PW" | sudo tee -a /ssd1/odine-apa/.env.orin >/dev/null; unset RAG_PW
```

Qdrant'taki koleksiyonu kopyala. İlk komut yalnızca bakar; ikincisi yazar ve iki kez çalışmaz:

```bash
sudo docker start qdrant && sleep 5
sudo docker exec -i uysm-file-page python - < ~/uysm-rag/page/deploy/orin/qdrant_to_pg.py
sudo docker exec -i uysm-file-page python - yaz < ~/uysm-rag/page/deploy/orin/qdrant_to_pg.py && sudo docker stop qdrant
```

Sonra odineapa'yı yeni koduyla yalnızca uygulama kabını kurarak yeniden başlat:
`sudo docker compose -p odine-apa --env-file .env.orin -f docker-compose.orin.yml up -d --build --no-deps app`
(`/ssd1/odine-apa` içinde).
