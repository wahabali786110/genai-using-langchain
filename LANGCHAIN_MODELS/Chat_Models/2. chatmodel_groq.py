from langchain_groq import ChatGroq

from dotenv import load_dotenv

load_dotenv()

model= ChatGroq(model='qwen/qwen3.8-27b')

result=model.invoke('what is Machine Learning tell in short?')

print(result.content)