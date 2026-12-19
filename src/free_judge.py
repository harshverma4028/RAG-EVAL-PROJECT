import os
from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_openai import ChatOpenAI


class GroqJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.model = ChatOpenAI(
            # model="openai/gpt-oss-120b",
            model="qwen/qwen3.8-27b",
            max_tokens=800,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            temperature=0,
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        res = await self.model.ainvoke(prompt)
        return res.content

    def get_model_name(self):
        return "Groq Llama 3.3 70B"