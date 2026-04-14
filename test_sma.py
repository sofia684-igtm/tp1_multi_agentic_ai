import tiktoken
from dotenv.ipython import load_dotenv

load_dotenv(override=True)

tokennizer=tiktoken.encoding_for_model("gpt-4o")
print(tokennizer.name)

prompt="vous etes un assistant expert dans le domaine de l'analyse des sentiments"

tokens=tokennizer.encode(prompt)
print(len(tokens))

for token in tokens:
     t=tokennizer.decode_single_token_bytes(token).decode("utf-8")
     print(t,end="|")    

def tokens_count(prompt:str,model:str="o200k_base" ):
    tokennizer=tiktoken.get_encoding(model)
    return len(tokennizer.encode(prompt))

print(tokens_count(prompt="vous etes un assistant"))

from langchain_openai import ChatOpenAI
import os

llm=ChatOpenAI(model="gpt-4o",temperature=0)

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

rep = llm.invoke([
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "C quoi un agent AI"}
])

print(rep.content)

from IPython.display import Markdown

print(display(Markdown(rep.content)))

from langchain_ollama import ChatOllama

llm2=ChatOllama(model="llama3.2")

rep=llm2.invoke(input=[
    {"role":"system","content":"You are a helpful assistant"},
    {"role":"user","content":"C quoi un agent AI"}
]) 

print(display(Markdown(rep.content)))

from langchain_groq import ChatGroq

llm3=ChatGroq(model="openai/gpt-oss-120b")

rep=llm3.invoke(input=[
    {"role":"system","content":"You are a helpful assistant"},
    {"role":"user","content":"C quoi un agent AI"}
]) 

print(display(Markdown(rep.content)))

llm4=ChatOpenAI(model="gpt-5.2")
llm_with_tools=llm4.bind_tools([
    {"type":"image_generation","quality":"high"}])

from langchain.messages import SystemMessage,HumanMessage,AIMessage

rep=llm_with_tools.invoke(input=[
    {"role": "user", "content": "genere moi une image d une personne qui joue valornat"}])

from IPython.display import Image
import base64

Image(base64.b64decode(rep.content_blocks[0]['base64']))

path="C:/Users/asus/rag/casa.jpg"

Image(path)

llm5=ChatOpenAI(model="gpt-5.2")


with open(path,"rb") as f:
    img=base64.b64encode(f.read()).decode("utf-8")

rep = llm5.invoke(input=[HumanMessage(content=[{"type" : "text", "text": "explique moi cette image"},
                                               {"type" : "image_url", "image_url":{"url" :f"data:image/jpg;base64,{img}"}}])])

print(display(Markdown(rep.content)))