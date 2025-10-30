# pipeline.py
from haystack import Pipeline
from haystack.components.generators import HuggingFaceLocalGenerator
from haystack.dataclasses import ChatMessage
from typing import List

def create_chat_pipeline(model_name: str = "google/flan-t5-large") -> Pipeline:
    generator = HuggingFaceLocalGenerator(
        model=model_name,
        task="text2text-generation",
        generation_kwargs={
            "max_new_tokens": 150,
            "do_sample": True,        
            "temperature": 0.7,       
            "top_p": 0.9
        }
    )
    generator.warm_up()
    pipeline = Pipeline()
    pipeline.add_component("generator", generator)
    return pipeline

def generate_response(pipeline: Pipeline, messages: List[ChatMessage]) -> str:
    if not messages:
        return "Nenhuma pergunta recebida."
    
    # Pega a última mensagem do usuário
    last_user_message = None
    for msg in reversed(messages):
        if msg.is_from(ChatMessage.from_user):
            last_user_message = msg.text
            break
    
    if last_user_message is None:
        return "Não encontrei uma pergunta sua."

    prompt = f"Answer the following question: {last_user_message}"
    # Executa o pipeline
    result = pipeline.run({"generator": {"prompt": prompt}})
    return result["generator"]["replies"][0].strip()
