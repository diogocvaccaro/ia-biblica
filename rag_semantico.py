import json
import os
import re
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import anthropic

BASE_DIR = os.path.dirname(__file__)
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "bible_embeddings.json")

print("Carregando modelo de embeddings...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Modelo carregado.")

load_dotenv(os.path.join(BASE_DIR, "..", ".env"))
print("Chave carregada?", bool(os.getenv("ANTHROPIC_API_KEY")))

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# ---------------------------------------------------------------------------
# Cache dos embeddings em memória
# ---------------------------------------------------------------------------

def carregar_embeddings():
    with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


print("Carregando embeddings...")
EMBEDDINGS_DATA = carregar_embeddings()

# Matriz (N x D) de todos os embeddings — carregada uma vez só
EMBEDDINGS_MATRIX = np.array([item["embedding"] for item in EMBEDDINGS_DATA], dtype=np.float32)
# Normas pré-calculadas para cosine similarity vetorizada
EMBEDDINGS_NORMS = np.linalg.norm(EMBEDDINGS_MATRIX, axis=1, keepdims=True)
EMBEDDINGS_MATRIX_NORM = EMBEDDINGS_MATRIX / np.clip(EMBEDDINGS_NORMS, 1e-10, None)

print(f"{len(EMBEDDINGS_DATA)} versículos carregados.")


# ---------------------------------------------------------------------------
# Similaridade vetorizada
# ---------------------------------------------------------------------------

def buscar_candidatos(pergunta_embedding: np.ndarray, top_k: int) -> list[dict]:
    """Calcula cosine similarity de uma vez contra todos os versículos."""
    q = pergunta_embedding / np.linalg.norm(pergunta_embedding)
    scores = EMBEDDINGS_MATRIX_NORM @ q  # shape (N,)

    indices = np.argpartition(scores, -top_k)[-top_k:]
    indices = indices[np.argsort(scores[indices])[::-1]]

    return [
        {
            "score": float(scores[i]),
            "book": EMBEDDINGS_DATA[i]["book"],
            "chapter": EMBEDDINGS_DATA[i]["chapter"],
            "verse": EMBEDDINGS_DATA[i]["verse"],
            "text": EMBEDDINGS_DATA[i]["text"],
        }
        for i in indices
    ]


# ---------------------------------------------------------------------------
# Reranking híbrido
# ---------------------------------------------------------------------------

def _extrair_palavras(texto: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", texto.lower()))


def score_keywords(pergunta: str, versiculo: dict) -> float:
    """Fração de palavras da pergunta (≥4 letras) presentes no texto enriquecido."""
    palavras_pergunta = {p for p in _extrair_palavras(pergunta) if len(p) >= 4}
    if not palavras_pergunta:
        return 0.0
    texto_enriquecido = (
        f"{versiculo['book']} {versiculo['chapter']} "
        f"{versiculo['verse']} {versiculo['text']}"
    )
    hits = palavras_pergunta & _extrair_palavras(texto_enriquecido)
    return len(hits) / len(palavras_pergunta)


def rerankar(resultados: list[dict], pergunta: str,
             peso_semantico: float = 0.6,
             peso_keyword: float = 0.4) -> list[dict]:
    for r in resultados:
        kw = score_keywords(pergunta, r)
        r["score_semantico"] = r["score"]
        r["score_keyword"] = kw
        r["score_final"] = peso_semantico * r["score"] + peso_keyword * kw

    resultados.sort(key=lambda x: x["score_final"], reverse=True)
    return resultados


# ---------------------------------------------------------------------------
# Busca principal
# ---------------------------------------------------------------------------

def buscar_versiculos(pergunta: str, top_k: int = 5, candidatos: int = 30) -> list[dict]:
    """
    1. Codifica a pergunta.
    2. Busca os `candidatos` mais próximos semanticamente (vetorizado).
    3. Reranqueia com score híbrido.
    4. Retorna os `top_k` melhores.
    """
    pergunta_embedding = model.encode(pergunta)
    candidatos_top = buscar_candidatos(pergunta_embedding, top_k=candidatos)
    return rerankar(candidatos_top, pergunta)[:top_k]


# ---------------------------------------------------------------------------
# Contexto e resposta
# ---------------------------------------------------------------------------

def montar_contexto(versiculos: list[dict]) -> str:
    linhas = [
        f'{v["book"]} {v["chapter"]}:{v["verse"]} — {v["text"]}'
        for v in versiculos
    ]
    return "BASE BÍBLICA DE APOIO:\n\n" + "\n\n".join(linhas)


def responder_com_claude(pergunta: str, contexto: str) -> str:
    prompt = f"""{contexto}

---

Pergunta: {pergunta}

Responda em texto corrido. Vá direto ao núcleo. 3 a 5 frases são suficientes.
Use os versículos como fundamento interno. Cite apenas se enriquecer de verdade.
Sem tom acadêmico. Sem suposições sobre quem pergunta.
Termine cedo. Final curto e direto — nunca uma frase de conclusão elaborada."""

    resposta = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=450,
        system=(
            "Você responde perguntas bíblicas com profundidade e síntese. "
            "Texto corrido, curto. Nunca listas, tópicos ou estrutura numerada. "
            "Linguagem simples e elegante. Vá ao núcleo — não esgote o assunto. "
            "Deixe espaço para a pessoa pensar. Nunca inventa versículos.\n\n"
            "Exemplos do estilo certo:\n\n"
            "Pergunta: O que é sabedoria?\n"
            "Resposta: \"Na Bíblia, sabedoria não é só conhecimento. É a capacidade de viver da "
            "forma certa diante de Deus e da realidade. Ela aparece ligada ao temor do Senhor, "
            "à escuta da instrução divina e à humildade para aprender. Em vez de ser apenas algo "
            "intelectual, ela orienta escolhas, corrige a alma e dá direção prática para a vida.\"\n\n"
            "Pergunta: O que é fé?\n"
            "Resposta: \"Fé, na Bíblia, é confiança ativa — não apenas crença intelectual. "
            "É agir com base no que não se vê, sustentado pela fidelidade de Deus. "
            "Abraão saiu sem saber o destino. Isso é fé: movimento antes da clareza completa.\"\n\n"
            "Pergunta: O que a Bíblia diz sobre perdão?\n"
            "Resposta: \"Perdão, na Bíblia, não é apagar o que aconteceu — é soltar a dívida. "
            "É um ato de vontade antes de ser um sentimento. A base está no próprio perdão recebido "
            "de Deus: quem entende o quanto foi perdoado, encontra força para perdoar.\""
            "Pergunta: O que a Bíblia diz sobre Coragem?\n"
            "Resposta: \"Coragem na Bíblia não é ausência de medo — é agir conforme Deus ordena apesar do medo. Jó enfrentou o abismo mais profundo e ainda assim se manteve diante de Deus; Moisés subiu sozinho ao monte quando todos tremiam. A coragem vem do reconhecimento de que Deus é maior que qualquer ameaça, que qualquer poder humano ou circunstância adversa. Ela é filha da confiança, não da audácia natural.\""
        ),
        messages=[{"role": "user", "content": prompt}],
    )
    return resposta.content[0].text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    pergunta = input("Pergunta bíblica: ")

    versiculos = buscar_versiculos(pergunta, top_k=12, candidatos=50)
    contexto = montar_contexto(versiculos)

    print(f"\n[{len(versiculos)} versículos usados como base interna]\n")

    resposta = responder_com_claude(pergunta, contexto)

    print("\n" + "=" * 60)
    print("RESPOSTA DA IA")
    print("=" * 60)
    print(resposta)
    print("=" * 60)


if __name__ == "__main__":
    main()
