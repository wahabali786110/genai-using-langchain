import os

os.environ["HF_HOME"] = r"D:\hf_cache"

from langchain_huggingface import HuggingFaceEmbeddings

embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

vector=embedding.embed_query('Islamabad is the capital of Pakistan.')

documents=[
    'Sujawal is a distict',
    'Hyderabad is the division of Sujawal',
    'Sindh is a Province'
]

vector2=embedding.embed_documents(documents)
print(str(vector2))