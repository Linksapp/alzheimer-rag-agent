import sqlite3

class RAGSaver:
    def __init__(self):
        self.db_path = 'metrics.db'
        self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS metrics (
                id INTEGER PRIMARY KEY,
                query TEXT,
                context TEXT,
                answer TEXT,
                context_quality TEXT,
                faithfulness TEXT,
                answer_relevancy TEXT,
                answer_correctness TEXT
            )
        ''')
        conn.commit()
        conn.close()

    def save_interaction(self, query: str, context: str, answer: str) -> None:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO metrics (query, context, answer)
            VALUES (?, ?, ?)
        ''', (query, context, answer))
        conn.commit()
        conn.close()