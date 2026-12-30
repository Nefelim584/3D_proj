#!/bin/sh
set -eu
umask 077

root=out/langfuse
version=4.97.0
mkdir -p "$root"
cd "$root"

if [ ! -f compose.yml ]; then
    curl -fsSL "https://raw.githubusercontent.com/langfuse/langfuse/v$version/docker-compose.yml" -o compose.download
    mv compose.download compose.yml
fi

if [ ! -f .env ]; then
    pg=$(openssl rand -hex 16)
    minio=$(openssl rand -hex 16)
    public_key=pk-lf-$(openssl rand -hex 16)
    secret_key=sk-lf-$(openssl rand -hex 24)
    cat > .env <<EOF
LANGFUSE_IMAGE_TAG=$version
NEXTAUTH_URL=http://127.0.0.1:3000
TELEMETRY_ENABLED=false
DATABASE_URL=postgresql://postgres:$pg@postgres:5432/postgres
POSTGRES_PASSWORD=$pg
SALT=$(openssl rand -hex 16)
ENCRYPTION_KEY=$(openssl rand -hex 32)
NEXTAUTH_SECRET=$(openssl rand -hex 32)
CLICKHOUSE_PASSWORD=$(openssl rand -hex 16)
REDIS_AUTH=$(openssl rand -hex 16)
MINIO_ROOT_PASSWORD=$minio
LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY=$minio
LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY=$minio
LANGFUSE_S3_BATCH_EXPORT_SECRET_ACCESS_KEY=$minio
LANGFUSE_S3_MEDIA_UPLOAD_ENDPOINT=http://127.0.0.1:9090
LANGFUSE_INIT_ORG_ID=shapeforge-local
LANGFUSE_INIT_ORG_NAME=ShapeForge
LANGFUSE_INIT_PROJECT_ID=shapeforge-t3d
LANGFUSE_INIT_PROJECT_NAME=Text to 3D
LANGFUSE_INIT_PROJECT_PUBLIC_KEY=$public_key
LANGFUSE_INIT_PROJECT_SECRET_KEY=$secret_key
LANGFUSE_INIT_USER_EMAIL=shapeforge@localhost.invalid
LANGFUSE_INIT_USER_NAME=ShapeForge
LANGFUSE_INIT_USER_PASSWORD=$(openssl rand -hex 24)
EOF
fi

# Expose only the UI/API and media service, bound to loopback.
cat > compose.local.yml <<'EOF'
services:
  langfuse-web:
    ports: !override ["127.0.0.1:3000:3000"]
  minio:
    ports: !override ["127.0.0.1:9090:9000"]
  langfuse-worker:
    ports: !reset []
  clickhouse:
    ports: !reset []
  redis:
    ports: !reset []
  postgres:
    ports: !reset []
EOF

if [ ! -f client.env ]; then
    awk '/^LANGFUSE_INIT_PROJECT_(PUBLIC|SECRET)_KEY=/ {sub(/^LANGFUSE_INIT_PROJECT_/, "LANGFUSE_"); print}' .env > client.env
    printf '%s\n' \
        'LANGFUSE_BASE_URL=http://127.0.0.1:3000' \
        '# Full redacted input/output tracing is enabled by default for local loopback Langfuse.' \
        '# Set SHAPEFORGE_TRACE_CONTENT=0 to record allowlisted metadata only.' >> client.env
fi

docker compose -p shapeforge-langfuse -f compose.yml -f compose.local.yml up -d langfuse-web langfuse-worker
for attempt in $(seq 1 60); do
    if curl -fsS --max-time 2 http://127.0.0.1:3000/api/public/health >/dev/null 2>&1; then
        printf '%s\n' 'Langfuse: http://127.0.0.1:3000' 'Логин и пароль: out/langfuse/.env'
        exit 0
    fi
    sleep 3
done
printf '%s\n' 'Langfuse не ответил на health check. Проверьте логи langfuse-web.' >&2
exit 1
