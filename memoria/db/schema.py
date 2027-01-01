from core.logger import debug

# Memory types that have a shadow table (memories_<type>). Single source of
# truth for both table creation and SQL identifier validation in db.crud.
TYPE_TABLES = ("semantic", "episodic", "procedural", "code", "science", "relevance")


def _is_view(conn, name):
    """True when ``name`` exists as a view (not a table) in this database.

    sqlite-zstd compression renames the base table and creates a view over
    it to expose decompressed rows. SQLite forbids ``CREATE INDEX`` on a view,
    so generated-column indexes have to be skipped when the table has already
    been wrapped. The underlying base table keeps whatever indexes existed at
    compression time, which is why this is safe to skip.
    """
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='view' AND name=?",
        (name,),
    ).fetchone()
    return row is not None


def init_schema(conn, lock):
    """Initialize all tables and indexes."""
    with conn:
        # Main memories table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                normalized_text TEXT,
                tokens TEXT,
                token_count INTEGER DEFAULT 0,
                memory_type TEXT,
                metadata TEXT,
                entities TEXT,
                relationships TEXT,
                importance REAL DEFAULT 0.5,
                created_at TEXT,
                last_accessed TEXT,
                tombstone INTEGER DEFAULT 0,
                subject TEXT GENERATED ALWAYS AS (json_extract(metadata, '$.subject')) VIRTUAL,
                attribute TEXT GENERATED ALWAYS AS (json_extract(metadata, '$.attribute')) VIRTUAL
            )
        """)

        # Entities table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE,
                entity_type TEXT,
                aliases TEXT
            )
        """)

        # Graph table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS graph (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                source TEXT NOT NULL,
                relation TEXT NOT NULL,
                target TEXT NOT NULL,
                weight REAL DEFAULT 1.0,
                created_at TEXT,
                FOREIGN KEY(memory_id) REFERENCES memories(id)
            )
        """)

        # Entity links
        conn.execute("""
            CREATE TABLE IF NOT EXISTS entity_links (
                entity_id INTEGER,
                memory_id INTEGER
            )
        """)

        # Goals
        conn.execute("""
            CREATE TABLE IF NOT EXISTS goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                goal TEXT,
                progress TEXT,
                status TEXT DEFAULT 'active'
            )
        """)

        # --- Resumable ingestion ledger ---
        # Maps stable source document IDs to their committed memory IDs.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_documents (
                dataset_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                memory_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (dataset_id, source_id),
                UNIQUE (dataset_id, memory_id)
            )
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_ingestion_documents_memory
            ON ingestion_documents(memory_id)
        """)

        # Progress is updated atomically with its corresponding document batch.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_checkpoints (
                dataset_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                source_fingerprint TEXT NOT NULL,
                committed_records INTEGER NOT NULL DEFAULT 0,
                last_source_id TEXT,
                updated_at TEXT NOT NULL
            )
        """)

        # --- Type-specific tables (V4) ---
        for mem_type in TYPE_TABLES:
            table_name = f"memories_{mem_type}"
            conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    normalized_text TEXT,
                    tokens TEXT,
                    token_count INTEGER DEFAULT 0,
                    memory_type TEXT DEFAULT '{mem_type}',
                    metadata TEXT,
                    entities TEXT,
                    relationships TEXT,
                    importance REAL DEFAULT 0.5,
                    created_at TEXT,
                    last_accessed TEXT,
                    tombstone INTEGER DEFAULT 0,
                    subject TEXT GENERATED ALWAYS AS (json_extract(metadata, '$.subject')) VIRTUAL,
                    attribute TEXT GENERATED ALWAYS AS (json_extract(metadata, '$.attribute')) VIRTUAL
                )
            """)

            # Indexes for type tables. Skip when the table has been wrapped
            # by sqlite-zstd compression (a view rejects CREATE INDEX).
            if not _is_view(conn, table_name):
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_subject_{mem_type} ON {table_name}(subject)")
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_attribute_{mem_type} ON {table_name}(attribute)")

        # Main table indexes. Same view guard: compression wraps `memories`
        # as a view and the underlying base table keeps its own indexes.
        if not _is_view(conn, "memories"):
            conn.execute("CREATE INDEX IF NOT EXISTS idx_subject ON memories(subject)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_attribute ON memories(attribute)")

        conn.commit()

    debug("[DB] Schema initialized")
