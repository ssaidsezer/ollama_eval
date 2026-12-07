\set ON_ERROR_STOP on
-- Keep the password out of the server log if CREATE ROLE fails.
SET log_min_error_statement = panic;
-- CREATE DATABASE cannot be rolled back, so check for pgvector before creating anything.
SELECT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector') AS has_vector \gset
\if :has_vector
\else
  \echo 'pgvector bu sunucuda yok (3. ve 4. adim uygulanmamis). Hicbir sey olusturulmadi.'
  \quit
\endif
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
GRANT SELECT, INSERT ON documents, chunks TO uysm_app;
-- The app only ever changes this one column; anything else could destroy data.
GRANT UPDATE (hidden_at) ON documents TO uysm_app;
