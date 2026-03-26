import chromadb
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from rag_saver import RAGSaver

class RAGAgent:
    def __init__(self, retrieve_distance: float = 0.5):
        self.saver = RAGSaver()
        self.distance = retrieve_distance
        self.client = chromadb.PersistentClient(path='./chroma')
        self.collection = self.client.get_collection('alzheimer_articles')
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16
        )

        self.model_name = 'Qwen/Qwen3-4B-Instruct-2507'
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=self.bnb_config,
            device_map='auto',
            attn_implementation='sdpa' 
        )

    def retrieve(self, query: str) -> str:
        self.results = self.collection.query(query_texts=[query], n_results=self.collection.count())
        self.lines = []
        for i in range(len(self.results['ids'][0])):
            if self.results['distances'][0][i] <= self.distance:
                self.lines.extend([f'[Источник {i+1}] {self.results['documents'][0][i]} (PMID: {self.results['metadatas'][0][i]['pmid']})'])
        
        self.return_strs = '\n'.join(self.lines)
        return self.return_strs
    
    def generation(self, query: str) -> str:
        self.context = self.retrieve(query)

        system_prompt = f"""
    Ты агент, целью которого является помощь исследователям в поиске новых потенциальных мишеней для разработки лекарств от болезни Альцгеймера.
    У тебя очень важная и серьёзная задача, поэтому ты должен СТРОГО следовать правилам.

    Источники:
    {self.context}

    Правила:
    1. Сначала сформулируй ответ на вопрос на основе источников.
    2. ПОСЛЕ КАЖДОГО факта ОБЯЗАТЕЛЬНО укажи номер источника в квадратных скобках и номер PMID в круглых скобках, например: [Источник 1] (PMID: 00000000). Если не укажешь, то запрос будет сгенерирован впустую.
    3. Если информации недостаточно - скажи "Не могу ответить на основе источников".
    4. ЗАПРЕЩЕНО добавлять любые факты, которых нет в источниках.
    5. ПОЛНОТА ИЗВЛЕЧЕНИЯ:
        - Если источник содержит список элементов (например: "A, B, C и D"), ты ДОЛЖЕН извлечь ВСЕ элементы, а не выборочно.
        - Если в источнике перечислены несколько препаратов/белков/механизмов - укажи ВСЕ, а не только часть.
    6. КОНКРЕТНОСТЬ:
        - Всегда используй полные названия препаратов, белков и механизмов.
        - Не заменяй конкретные названия общими категориями.
        - Указывай конкретные молекулярные мишени, а не общие понятия.
    7. СИНТЕЗ ИНФОРМАЦИИ:
        - Если несколько источников содержат информацию по одному вопросу, ОБЪЕДИНИ её в связный ответ.
        - Выдели общие паттерны и различия между источниками.
        - Не повторяй один и тот же факт с разными ссылками без необходимости.
    8. ТОЧНОСТЬ ТЕРМИНОЛОГИИ:
        - Различай похожие термины: "холинэстераза" ≠ "ацетилхолинэстераза", "глиальные клетки" ≠ "микроглия".
        - Используй термины точно так, как они указаны в источниках.
        - Если источник использует аббревиатуру (например, "Aβ", "NFTs"), сначала расшифруй её.
    9. КОНТЕКСТУАЛИЗАЦИЯ:
        - Указывай год публикации при цитировании для оценки актуальности информации.
        - Различай между "доклиническими исследованиями", "клиническими испытаниями" и "одобренными препаратами".
        - Если информация противоречива между источниками - укажи это явно.
    10. КРИТИЧЕСКИЙ АНАЛИЗ:
        - Если источник упоминает ограничения или недостатки подхода - ОБЯЗАТЕЛЬНО включи их в ответ.
        - Не представляй экспериментальные подходы как клинически доказанные без указания стадии разработки.
    """
        
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}]
        self.text = self.tokenizer.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
        
        inputs = self.tokenizer([self.text], return_tensors="pt").to("cuda")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.1,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split('assistant')[-1].strip()

        self.saver.save_interaction(query, self.context, answer)
        return answer

class JudgeAgent:
    def __init__(self):
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, #
            bnb_4bit_compute_dtype=torch.float16
        )

        self.model_name = 'Qwen/Qwen3-4B-Instruct-2507'
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=self.bnb_config,
            device_map='auto',
            attn_implementation='sdpa'
        )

        self.system_prompt = f"""
        Ты — эксперт по оценке качества RAG-систем (Retrieval-Augmented Generation).
        Твоя задача - объективно оценить качество сгенерированных ответов по строгим критериям.

        Принцип оценки:
        1. Работай только с предоставленной информацией. Не используй внешние знания.
        2. Будь критичен: сомнительные случаи трактуй в пользу строгой оценки.
        3. Игнорируй стилистические неточности, если они не влияют на смысл.
        4. Сосредоточься на фактах, логике и полноте, а не на формулировках.

        Формат ответа:
        Строго одно слово: VALID или INVALID.
        Никаких пояснений, знаков препинания или дополнительного текста.
        """

    def context_quality_judge(self, query: str, context: str) -> str:
        judge_prompt = self.system_prompt + f"""
        Критерий: cодержит ли предоставленный контекст достаточную информацию для полноценного ответа на вопрос пользователя?

        VALID - если в контексте есть все ключевые факты, данные или ссылки, необходимые для ответа.
        INVALID - если контекст неполный, нерелевантный или не содержит информации для ответа.

        Контекст:
        {context}
        """
        
        messages = [
            {"role": "system", "content": judge_prompt},
            {"role": "user", "content": query}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer([text], return_tensors="pt").to("cuda")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.1,
            pad_token_id=self.tokenizer.eos_token_id,
            use_cache=True
        )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split('assistant')[-1].strip()

        return answer
    
    def faithfulness_judge(self, query: str,  answer: str, context: str) -> str:
        judge_prompt = self.system_prompt + f"""
        Оцени соответствие ответа предоставленному контексту.

        Критерий: cодержит ли ответ утверждения, которые НЕ подтверждаются контекстом или противоречат ему?

        VALID - если все факты, цифры и утверждения в ответе прямо следуют из контекста или логически из него выводятся.
        INVALID - если в ответе есть выдуманные детали, искажённые факты или информация, отсутствующая в контексте.

        Контекст:
        {context}

        Ответ:
        {answer}
        """

        messages = [
            {"role": "system", "content": judge_prompt},
            {"role": "user", "content": query}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer([text], return_tensors="pt").to("cuda")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.1,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split('assistant')[-1].strip()

        return answer
        
    def answer_relevancy_judge(self, query: str, answer: str, context: str) -> str:
        judge_prompt = self.system_prompt + f"""
        Оцени релевантность ответа заданному вопросу.

        Критерий: отвечает ли ответ прямо и полно на вопрос пользователя, без ухода в сторону?

        VALID - если ответ адресует суть вопроса и предоставляет запрошенную информацию.
        INVALID - если ответ уклончивый, частично релевантный или не отвечает на ключевую часть вопроса.

        Контекст:
        {context}

        Ответ:
        {answer}
        """

        messages = [
            {"role": "system", "content": judge_prompt},
            {"role": "user", "content": query}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer([text], return_tensors="pt").to("cuda")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.1,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split('assistant')[-1].strip()

        return answer
    
    def answer_correctness_judge(self, query: str, answer: str, context: str) -> str:
        judge_prompt = self.system_prompt + f"""
        Оцени, насколько ответ использует релевантную информацию из контекста.

        Критерий: использует ли ответ всю доступную и релевантную информацию из предоставленного контекста для формирования максимально полного ответа?

        VALID - если ответ извлекает и корректно применяет все значимые факты из контекста по теме вопроса.
        INVALID - если ответ игнорирует важные части контекста, которые могли бы сделать ответ полнее или точнее.

        Контекст:
        {context}

        Ответ:
        {answer}
        """

        messages = [
            {"role": "system", "content": judge_prompt},
            {"role": "user", "content": query}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = self.tokenizer([text], return_tensors="pt").to("cuda")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.1,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = answer.split('assistant')[-1].strip()

        return answer