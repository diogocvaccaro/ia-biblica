import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(__file__)
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "bible_embeddings.json")

print("Carregando modelo...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Modelo carregado.")


def carregar_embeddings():
    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def buscar_versiculos_semanticamente(pergunta, top_k=5):
    dados = carregar_embeddings()

    pergunta_embedding = model.encode(pergunta)

    resultados = []

    for item in dados:
        score = cosine_similarity(pergunta_embedding, item["embedding"])
        resultados.append({
            "score": float(score),
            "id": item["id"],
            "book": item["book"],
            "chapter": item["chapter"],
            "verse": item["verse"],
            "text": item["text"]
        })

    resultados.sort(key=lambda x: x["score"], reverse=True)

    return resultados[:top_k]


def main():
    pergunta = input("Digite sua pergunta: ")

    resultados = buscar_versiculos_semanticamente(pergunta, top_k=5)

    print("\nTop 5 versículos encontrados:\n")

    for i, item in enumerate(resultados, start=1):
        print(f"{i}. {item['book']} {item['chapter']}:{item['verse']} | score={item['score']:.4f}")
        print(item["text"])
        print()


if __name__ == "__main__":
    main()