from ipywidgets import interact, Text, HTML 
from IPython.display import display
from agents import RAGAgent

def run_rag_interface(retrieve_distance: float = 0.5):
    
    rag = RAGAgent(retrieve_distance)
    answer_display = HTML(value="Enter a query to search...")

    

    @interact(query=Text(description="Query:", placeholder="Enter English query"))
    def on_query_change(query):
            if query.strip():
                if not query.isascii():
                    answer_display.value = '<b style="color: red;">Only English queries supported</b>'
                
                else:
                    answer_display.value = '<b> Loading↺...</b>'
                    answer = rag.generation(query)
                    if len(rag.context) == 0:
                        answer_display.value = "В ответе отсутствуют ссылки на источники. Ответ не может быть предоставлен без подтверждающих ссылок. Повторите запрос ещё раз."
                    else:
                        answer_display.value = f"""
                        <div style="width: 100%; word-wrap: break-word;">
                        <b>Answer:</b><br>{answer}
                        </div>
                        """

            else:
                answer_display.value = "Enter a query to search..."
    
    display(answer_display)

    
