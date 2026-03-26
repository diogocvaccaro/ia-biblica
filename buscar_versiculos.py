import json
import re

with open("versiculos.json", "r", encoding="utf-8") as f:
    versiculos = json.load(f)

STOPWORDS = {
    "a", "o", "as", "os", "de", "da", "do", "das", "dos",
    "e", "é", "em", "para", "por", "com", "sem", "um", "uma",
    "que", "quais", "qual", "mais", "menos", "sobre", "na", "no",
    "nas", "nos", "ao", "aos", "à", "às", "ser", "são", "era",
    "como", "bíblia", "biblia", "versículo", "versículos",
    "versiculo", "versiculos", "verciculo", "verciculos",
    "relevante", "relevantes", "fala", "diz"
}

def limpar_texto(texto):
    texto = texto.lower()
    texto = re.sub(r"[^\w\s]", "", texto)
    return texto

def extrair_palavras_importantes(pergunta):
    pergunta = limpar_texto(pergunta)
    palavras = pergunta.split()
    return [p for p in palavras if p not in STOPWORDS and len(p) > 2]

def buscar_versiculos(pergunta, limite_busca=30, limite_final=8):
    palavras = extrair_palavras_importantes(pergunta)
    resultados = []

    for v in versiculos:
        texto = limpar_texto(v["text"])
        score = 0

        for p in palavras:
            if p in texto:
                score += texto.count(p)

        if score > 0:
            resultados.append((score, v))

    resultados.sort(key=lambda x: x[0], reverse=True)

    melhores = resultados[:limite_busca]
    return [v for score, v in melhores[:limite_final]]