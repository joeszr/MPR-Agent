-- Runs on first initialization of the PostgreSQL data volume.
-- Safe to run again manually against an existing volume.
SELECT 'CREATE DATABASE rf_copilot_test'
WHERE NOT EXISTS (
    SELECT 1 FROM pg_database WHERE datname = 'rf_copilot_test'
)
\gexec
