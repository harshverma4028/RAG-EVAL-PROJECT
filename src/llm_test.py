
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    temperature=0,
    max_tokens=800,
    max_retries=2
)

# Invoke the LLM
response = llm.invoke("my name is harsh")

# Print response
print(response.content)


str1 = "intentionally introduced for the conflict"

str3 = " this line added in master branch "

str2 = "this fil added in final branch "