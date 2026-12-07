# Sade dosya sayfası

**Amaç:** Mevcut arayüz karışık. Tek sade sayfadan MinIO'ya dosya yüklemek, indirmek, uygun olanı
indeksletmek ve pgvector indeksini görmek/yönetmek.

## Yaklaşımlar
- MinIO'nun kendi ekranı: kod gerektirmez ama indeksleyemez. Elendi.
- Mevcut React arayüzüne sekme: karışıklık sürer. Elendi.
- **Seçilen:** küçük FastAPI uygulaması + tek HTML dosyası (`file_page/`), mevcut `rag/` kodunu kullanır,
  Orin'de Docker'da `127.0.0.1:8765`, SSH tüneliyle girilir.

## Kararlar
- Sayfada **silme yok**. Silmek isteyen MinIO'dan kendisi siler. Veritabanında hiçbir şey silinmez.
- Her dosya türü yüklenir; yalnızca `.pdf` indekslenir. PDF'te metin yoksa açık hata verilir.
- İndeksleme mevcut ayarlarla (Klasik 1000/200, Smart `SMART_*`), mevcut koleksiyon adlarıyla; MinIO'ya
  ikinci kopya yazılmaz.
- İndeks listesi gizlileri de gösterir: Gizle / Geri getir. Aynı koleksiyonda aynı adda görünür belge
  varsa geri getirme reddedilir.
- MinIO'dan silinmiş dosyanın indeksi "dosya yok" diye işaretlenir; kullanıcı gizleyebilir.
- Giriş ekranı yok (tünel kapıdır). Başka sitelerin istek yollamasına karşı `Host` kontrolü ve POST'larda
  özel başlık zorunlu. İndirme her zaman "attachment".
- BM25 önbelleği artık görünür belge kümesi değişince yenilenir (indeksi başka bir süreç değiştirebiliyor).

## Görevler
1. `rag/`: `pg_store.list_all_documents / set_hidden / visible_stamp`, `s3_store.list_objects / put_stream /
   download_to`, indeksleyicilere `s3_keys`, BM25 damga kontrolü.
2. `file_page/app.py`: `GET /api/state`, `POST /api/files`, `GET /api/download`, `POST /api/index`,
   `GET /api/jobs/{id}`, `POST /api/documents/{id}/hide|restore`.
3. `file_page/index.html`.
4. `file_page/Dockerfile`, `deploy/orin/docker-compose.page.yml`, README adımı.
5. Mac'te geçici pgvector + MinIO ile uçtan uca deneme. Testler Orin'e yazmaz.
