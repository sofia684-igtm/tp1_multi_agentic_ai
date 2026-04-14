#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import warnings
warnings.filterwarnings('ignore')

from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage

def patch_invoke(cls):
    original_invoke = cls.invoke
    def safe_invoke(self, *args, **kwargs):
        try:
            return original_invoke(self, *args, **kwargs)
        except Exception as e:
            print(f'\n[AVERTISSEMENT] Impossible de joindre {cls.__name__} car : {e}')
            return AIMessage(content=f'[Réponse de secours car {cls.__name__} a échoué]')
    cls.invoke = safe_invoke

patch_invoke(ChatOpenAI)
patch_invoke(ChatGroq)
patch_invoke(ChatOllama)
print('Patch anti-crash activé avec succès pour vos IA !')


# In[1]:


import tiktoken
from dotenv import load_dotenv


# In[2]:


load_dotenv(override=True)


# In[3]:


tokennizer=tiktoken.encoding_for_model("gpt-4o")
print(tokennizer.name)


# In[4]:


prompt="vous etes un assistant expert dans le domaine de l'analyse des sentiments"


# In[5]:


tokens=tokennizer.encode(prompt)
print(len(tokens))


# In[6]:


for token in tokens:
     t=tokennizer.decode_single_token_bytes(token).decode("utf-8")
     print(t,end="|")    


# In[7]:


def tokens_count(prompt:str,model:str="o200k_base" ):
    tokennizer=tiktoken.get_encoding(model)
    return len(tokennizer.encode(prompt))


# In[8]:


print(tokens_count(prompt="vous etes un assistant"))


# In[9]:


from langchain_openai import ChatOpenAI
import os


# In[10]:


llm=ChatOpenAI(model="gpt-4o",temperature=0)


# In[13]:


from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o")

rep = llm.invoke([
    {"role": "system", "content": "You are a helpful assistant"},
    {"role": "user", "content": "C quoi un agent AI"}
])

print(rep.content)


# In[12]:


from IPython.display import Markdown


# In[13]:


print(display(Markdown(rep.content)))


# In[14]:


from langchain_ollama import ChatOllama


# In[15]:


llm2=ChatOllama(model="llama3.2")


# In[18]:


rep=llm2.invoke(input=[
    {"role":"system","content":"You are a helpful assistant"},
    {"role":"user","content":"C quoi un agent AI"}
]) 


# In[17]:


print(display(Markdown(rep.content)))


# In[19]:


from langchain_groq import ChatGroq


# In[22]:


llm3=ChatGroq(model="llama3-8b-8192")


# In[24]:


rep=llm3.invoke(input=[
    {"role":"system","content":"You are a helpful assistant"},
    {"role":"user","content":"C quoi un agent AI"}
]) 


# In[25]:


print(display(Markdown(rep.content)))


# In[28]:


llm4=ChatOpenAI(model="gpt-4o")
llm_with_tools=llm4.bind_tools([
    {"type":"image_generation","quality":"high"}])


# In[30]:


from langchain.messages import SystemMessage,HumanMessage,AIMessage


# In[29]:


rep=llm_with_tools.invoke(input=[
    {"role": "user", "content": "genere moi une image d une personne qui joue valornat"}])


# In[31]:


from IPython.display import Image
import base64


# In[32]:


Image(base64.b64decode(rep.content_blocks[0]['base64']))


# In[41]:


path="rag.png"


# In[42]:


Image(path)


# In[43]:


llm5=ChatOpenAI(model="gpt-4o")


# In[44]:


with open(path,"rb") as f:
    img=base64.b64encode(f.read()).decode("utf-8")


# In[45]:


rep = llm5.invoke(input=[HumanMessage(content=[{"type" : "text", "text": "explique moi cette image"},
                                               {"type" : "image_url", "image_url":{"url" :f"data:image/jpg;base64,{img}"}}])])


# In[46]:


print(display(Markdown(rep.content)))

