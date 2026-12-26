"""The small shop from the prompt examples, as SQLite and as PostgreSQL."""

SHOP = """
    CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, "City" TEXT);
    CREATE TABLE "order" (
        id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer, total REAL, paid_on DATE
    );
    INSERT INTO customer VALUES (1, 'Ada', 'Oslo'), (2, 'Bo', 'Rome'), (3, 'Cy', 'Oslo'),
        (4, 'Di', 'Pune');
    INSERT INTO "order" VALUES (1, 1, 10.5, '2023-05-01'), (2, 2, 30, '2024-01-02'),
        (3, 2, 5, '2024-03-04'), (4, 3, 20, NULL), (5, 4, NULL, '2024-07-08');
"""
