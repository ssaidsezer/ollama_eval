\set ON_ERROR_STOP on
-- Keep the password out of the server log if CREATE ROLE fails.
SET log_min_error_statement = panic;
CREATE ROLE odineapa_rag LOGIN PASSWORD :'pw';
GRANT CONNECT ON DATABASE uysm_rag TO odineapa_rag;
\connect uysm_rag
GRANT USAGE ON SCHEMA public TO odineapa_rag;
-- Read only: odineapa only searches.
GRANT SELECT ON documents, chunks TO odineapa_rag;
