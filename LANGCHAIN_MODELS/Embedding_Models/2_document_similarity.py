import os

os.environ["HF_HOME"] = r"D:\hf_cache"

from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity


embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents=[
    "Islamabad is the capital city of Pakistan, known for its planned sectors, green hills, and the Faisal Mosque.",
    "Karachi is Pakistan's largest city and financial hub, located along the Arabian Sea coast.",
    "Lahore is famous for its Mughal heritage, Badshahi Mosque, Lahore Fort, and vibrant food culture.",
    "The Karakoram Highway connects Pakistan and China through dramatic mountain passes in Gilgit-Baltistan.",
    "Traditional tea stalls, cricket matches, and evening bazaars are everyday parts of life across Pakistani towns.",
]

query='tell me about Karakoram Highway'

doc_emb=embedding.embed_documents(documents)
query_emb=embedding.embed_query(query)

score=cosine_similarity([query_emb],doc_emb)

index, similarity= sorted(list(enumerate(score[0])), key= lambda x:x[1])[-1]

print(query)
print(documents[index])
print("similarity: ",float(similarity))