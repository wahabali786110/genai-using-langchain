from langchain_groq import ChatGroq
from dotenv import load_dotenv
import streamlit as st

from langchain_core.prompts import PromptTemplate

load_dotenv()

model= ChatGroq(model='qwen/qwen3.8-27b')


st.header('Know About Our Solar System!')

planet_name=st.selectbox('Planet Name:',['Mercury','Venus','Earth','Mars','Jupiter','Saturn','Uranus','Neptune'])

style_of_telling=st.selectbox('Style of Telling:',['Scientific / Academic','Kid-Friendly / Simple','Storyteller / Narrative','Humorous / Witty','Bullet-Point / Cheat Sheet','Tour Guide','Sci-Fi / Dramatic'])

length=st.selectbox('Length:',['Short (1-2 sentences)','Brief (1 short paragraph)','Medium (3-4 paragraphs)','Detailed (full breakdown with sections)'])

template=PromptTemplate(template="""
Give me information about {planet_name} in a {style_of_telling} style. Keep the response {length}. Include its key physical characteristics, orbit, atmosphere, moons, and one memorable highlight.
""",
input_variables=['planet_name','style_of_telling','length'])

prompt= template.invoke({
    'planet_name':planet_name,
    'style_of_telling':style_of_telling,
    'length':length
})


if st.button('Enter'):
    result=model.invoke(prompt)
    st.write(result.content)