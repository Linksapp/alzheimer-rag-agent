import sqlite3
from agents import JudgeAgent

class RAGEvaluator:
    def __init__(self):
        self.db_path = 'metrics.db'
        self.judge = JudgeAgent()

    def _get_pending_evaluations(self) -> list[dict]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, query, context, answer 
            FROM metrics 
            WHERE context_quality IS NULL OR faithfulness IS NULL OR answer_relevancy IS NULL OR answer_correctness IS NULL
        ''')
        rows = cursor.fetchall()
        conn.close()
        return [
            {
                'id': r['id'],
                'query': r['query'],
                'context': r['context'],
                'answer': r['answer']
            }
            for r in rows
        ]
    
    def _update_metrics(self, row):
        metrics = {
            'context_quality': self.judge.context_quality_judge(row['query'], row['context']),
            'faithfulness': self.judge.faithfulness_judge(row['query'], row['answer'], row['context']),
            'answer_relevancy': self.judge.answer_relevancy_judge(row['query'], row['answer'], row['context']),
            'answer_correctness': self.judge.answer_correctness_judge(row['query'], row['answer'], row['context'])
        }
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE metrics
            SET context_quality = ?,
                faithfulness = ?,
                answer_relevancy = ?,
                answer_correctness = ?
            WHERE id = ?
        ''', (
            metrics.get('context_quality'),
            metrics.get('faithfulness'),
            metrics.get('answer_relevancy'),
            metrics.get('answer_correctness'),
            row['id']
        ))
        conn.commit()
        conn.close()

    def evaluate(self):
        for pending in self._get_pending_evaluations():
            self._update_metrics(pending)

if __name__ == '__main__':
    evaluator = RAGEvaluator()
    evaluator.evaluate()