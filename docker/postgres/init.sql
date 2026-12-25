-- Prepares PostgreSQL: the databases "app" and "demo", and the read-only user that runs
-- model-written SQL. Docker runs it once, when the data volume is empty. For another server
-- (Neon), run it with psql, with DEMO_READER_PASSWORD set. Running it again is safe.
\set ON_ERROR_STOP on
\getenv reader_password DEMO_READER_PASSWORD

SELECT 'CREATE DATABASE app' WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'app') \gexec
SELECT 'CREATE DATABASE demo' WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'demo') \gexec
SELECT 'CREATE ROLE demo_reader' WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'demo_reader') \gexec

ALTER ROLE demo_reader LOGIN PASSWORD :'reader_password' CONNECTION LIMIT 10;
ALTER ROLE demo_reader SET default_transaction_read_only = on;
ALTER ROLE demo_reader SET statement_timeout = '10s';

-- By default every user may connect to every database. The reader may open only "demo".
REVOKE ALL ON DATABASE app, demo, postgres, template1 FROM PUBLIC;
GRANT CONNECT ON DATABASE demo TO demo_reader;

\connect demo
REVOKE ALL ON SCHEMA public FROM PUBLIC;
-- Everything loaded into "demo" later by this user can be read, and only read
ALTER DEFAULT PRIVILEGES GRANT USAGE ON SCHEMAS TO demo_reader;
ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO demo_reader;
