import json

with open("sma.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

patch_code = [
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n\n",
    "from langchain_openai import ChatOpenAI\n",
    "from langchain_groq import ChatGroq\n",
    "from langchain_ollama import ChatOllama\n",
    "from langchain_core.messages import AIMessage\n\n",
    "def patch_invoke(cls):\n",
    "    original_invoke = cls.invoke\n",
    "    def safe_invoke(self, *args, **kwargs):\n",
    "        try:\n",
    "            return original_invoke(self, *args, **kwargs)\n",
    "        except Exception as e:\n",
    "            print(f'\\n[AVERTISSEMENT] Impossible de joindre {cls.__name__} car : {e}')\n",
    "            return AIMessage(content=f'[Réponse de secours car {cls.__name__} a échoué]')\n",
    "    cls.invoke = safe_invoke\n\n",
    "patch_invoke(ChatOpenAI)\n",
    "patch_invoke(ChatGroq)\n",
    "patch_invoke(ChatOllama)\n",
    "print('Patch anti-crash activé avec succès pour vos IA !')\n"
]

patch_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": patch_code
}

# Check if already patched
if nb['cells'] and nb['cells'][0]['source'] and "Patch anti-crash" in "".join(nb['cells'][0]['source']):
    pass
else:
    nb['cells'].insert(0, patch_cell)

with open("sma.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Patcher script applied to notebook.")
