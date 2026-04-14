import json
import os

with open('sma.ipynb', 'r', encoding='utf-8') as f:
    d = json.load(f)

for cell in d['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        for i, line in enumerate(source):
            if "from dotenv.ipython import load_dotenv" in line:
                source[i] = line.replace("dotenv.ipython", "dotenv")
            if 'model="openai/gpt-oss-120b"' in line:
                source[i] = line.replace("openai/gpt-oss-120b", "llama3-8b-8192")
            if 'model="gpt-5.2"' in line:
                source[i] = line.replace("gpt-5.2", "gpt-4o")
            if 'path="C:/Users/asus/rag/casa.jpg"' in line:
                source[i] = 'path="rag.png"\n'
        cell['source'] = source

with open('sma.ipynb', 'w', encoding='utf-8') as f:
    json.dump(d, f, indent=1)

print("Notebook fixed!")
