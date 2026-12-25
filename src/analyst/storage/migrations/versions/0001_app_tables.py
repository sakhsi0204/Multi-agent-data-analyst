"""App tables. The README's data model describes each one."""

from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE runs (
            id text PRIMARY KEY CHECK (id ~ '^r_[0-9a-f]{32}$'),
            session_id text NOT NULL,
            database_id text NOT NULL,
            previous_run_id text REFERENCES runs ON DELETE SET NULL,
            question text NOT NULL CHECK (length(question) BETWEEN 1 AND 500),
            status text NOT NULL DEFAULT 'running'
                CHECK (status IN ('running', 'waiting', 'done', 'failed')),
            clarification jsonb,
            final_sql text,
            result jsonb,
            answer text,
            chart jsonb,
            -- One first attempt and at most 3 retries
            attempts int NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 4),
            may_be_wrong boolean NOT NULL DEFAULT false,
            error_code text,
            model text NOT NULL,
            model_calls int NOT NULL DEFAULT 0 CHECK (model_calls >= 0),
            tokens int NOT NULL DEFAULT 0 CHECK (tokens >= 0),
            ms int NOT NULL DEFAULT 0 CHECK (ms >= 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT waiting_runs_have_a_question
                CHECK (status <> 'waiting' OR clarification IS NOT NULL),
            CONSTRAINT only_failed_runs_have_an_error
                CHECK ((status = 'failed') = (error_code IS NOT NULL))
        )
    """)
    op.execute("CREATE INDEX runs_created_at ON runs (created_at)")
    op.execute("CREATE INDEX runs_previous_run_id ON runs (previous_run_id)")

    op.execute("""
        CREATE TABLE run_steps (
            run_id text REFERENCES runs ON DELETE CASCADE,
            step int CHECK (step >= 1),
            agent text NOT NULL,
            input_summary text,
            output_summary text,
            sql text,
            error text,
            tokens int NOT NULL DEFAULT 0 CHECK (tokens >= 0),
            ms int NOT NULL DEFAULT 0 CHECK (ms >= 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (run_id, step)
        )
    """)

    op.execute("""
        CREATE TABLE uploads (
            id text PRIMARY KEY CHECK (id ~ '^u_[0-9a-f]{32}$'),
            session_id text NOT NULL,
            name text NOT NULL,
            file_path text NOT NULL UNIQUE,
            size_bytes bigint NOT NULL CHECK (size_bytes > 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL DEFAULT now() + interval '24 hours',
            CONSTRAINT uploads_live_at_most_24_hours
                CHECK (expires_at <= created_at + interval '24 hours')
        )
    """)
    op.execute("CREATE INDEX uploads_session_id ON uploads (session_id)")
    op.execute("CREATE INDEX uploads_expires_at ON uploads (expires_at)")

    # run_id is not a foreign key: feedback is kept after its run is deleted
    op.execute("""
        CREATE TABLE feedback (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            run_id text NOT NULL UNIQUE,
            correct boolean NOT NULL,
            note text CHECK (length(note) <= 500),
            question text NOT NULL,
            final_sql text,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)

    op.execute("""
        CREATE TABLE llm_cache (
            prompt_hash text CHECK (prompt_hash ~ '^[0-9a-f]{64}$'),
            model text,
            sample int,
            purpose text NOT NULL,
            response jsonb NOT NULL,
            tokens int NOT NULL CHECK (tokens >= 0),
            ms int NOT NULL CHECK (ms >= 0),
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (prompt_hash, model, sample),
            -- Visitors use sample 0, so they never share a response with an evaluation
            CONSTRAINT purpose_matches_sample CHECK (
                (purpose = 'demo' AND sample = 0) OR (purpose = 'eval' AND sample BETWEEN 1 AND 3)
            )
        )
    """)

    op.execute("""
        CREATE TABLE eval_runs (
            id text PRIMARY KEY CHECK (id ~ '^e_[0-9a-f]{32}$'),
            setup text NOT NULL CHECK (setup IN ('P', 'A', 'B', 'C', 'D', 'E')),
            dataset_commit text NOT NULL,
            model text NOT NULL,
            sample int NOT NULL CHECK (sample BETWEEN 1 AND 3),
            git_commit text NOT NULL,
            started_at timestamptz NOT NULL DEFAULT now(),
            finished_at timestamptz,
            correct_simple int CHECK (correct_simple >= 0),
            correct_moderate int CHECK (correct_moderate >= 0),
            correct_challenging int CHECK (correct_challenging >= 0),
            median_tokens int CHECK (median_tokens >= 0),
            median_calls numeric(5, 1) CHECK (median_calls >= 0),
            median_ms int CHECK (median_ms >= 0),
            limits_hit jsonb NOT NULL DEFAULT '[]'
        )
    """)

    op.execute("""
        CREATE TABLE eval_items (
            eval_run_id text REFERENCES eval_runs ON DELETE CASCADE,
            question_id int CHECK (question_id >= 0),
            first_sql text,
            first_correct boolean NOT NULL,
            predicted_sql text,
            correct boolean NOT NULL,
            attempts int NOT NULL CHECK (attempts BETWEEN 0 AND 4),
            unsafe_attempts int NOT NULL DEFAULT 0
                CHECK (unsafe_attempts BETWEEN 0 AND attempts),
            model_calls int NOT NULL CHECK (model_calls >= 0),
            tokens int NOT NULL CHECK (tokens >= 0),
            ms int NOT NULL CHECK (ms >= 0),
            PRIMARY KEY (eval_run_id, question_id)
        )
    """)
