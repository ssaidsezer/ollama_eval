#!/usr/bin/env bash
# Creates the bucket and an app user that can read and write but not delete.
set -euo pipefail
cd "$(dirname "$0")"
set -a; . ./.env; set +a
MC_IMAGE="${MC_IMAGE:-cgr.dev/chainguard/minio-client@sha256:56fc06cf128a1398407497cadae256989dd244e2d15865cf81fc3c7aa06e3356}"
: "${MINIO_ROOT_USER:?}" "${MINIO_ROOT_PASSWORD:?}" "${APP_S3_PASSWORD:?}"

sudo docker compose -f docker-compose.minio.yml up -d

export MC_HOST_local="http://${MINIO_ROOT_USER}:${MINIO_ROOT_PASSWORD}@127.0.0.1:9000"
export MC_HOST_app="http://uysm_app:${APP_S3_PASSWORD}@127.0.0.1:9000"
mc() {
  sudo --preserve-env=MC_HOST_local,MC_HOST_app docker run --rm -i --network container:uysm-minio \
    -e MC_HOST_local -e MC_HOST_app -v "$PWD/minio-policy.json:/policy.json:ro" "$MC_IMAGE" "$@"
}
for _ in $(seq 1 30); do mc ls local >/dev/null 2>&1 && break; sleep 2; done

mc mb --ignore-existing local/uysm-documents
mc version enable local/uysm-documents  # an overwrite keeps the old copy
# Keys on stdin: sudo logs every command line it runs.
printf 'uysm_app\n%s\n' "$APP_S3_PASSWORD" | mc admin user add local
mc admin policy create local uysm-app /policy.json
mc admin policy attach local uysm-app --user uysm_app
# Prove the app user cannot delete. The probe object is harmless and stays.
echo probe | mc pipe app/uysm-documents/_silme-denemesi >/dev/null
if mc rm app/uysm-documents/_silme-denemesi >/dev/null 2>&1; then
  echo "HATA: uygulama kullanıcısı silebiliyor." >&2
  exit 1
fi
mc stat app/uysm-documents/_silme-denemesi >/dev/null
echo "Silme reddedildi."
echo "MinIO hazır."
