import json
import os
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(__file__)
INPUT_FILE = os.path.join(BASE_DIR, "bible_full_prepared.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "bible_embeddings.json")
CHECKPOINT_FILE = os.path.join(BASE_DIR, "bible_embeddings_checkpoint.json")

BATCH_SIZE = 512

print("Carregando modelo...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("Modelo carregado.")


def carregar_versiculos():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def carregar_checkpoint() -> list:
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            dados = json.load(f)
        print(f"Checkpoint encontrado: {len(dados)} versículos já processados.")
        return dados
    return []


def salvar_checkpoint(dados: list):
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False)


def salvar_final(dados: list):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False)


def main():
    versiculos = carregar_versiculos()
    total = len(versiculos)
    print(f"Total de versículos na Bíblia: {total}")

    # Retoma de onde parou, se houver checkpoint
    resultado = carregar_checkpoint()
    ja_processados = len(resultado)

    if ja_processados >= total:
        print("Todos os versículos já foram processados. Salvando arquivo final...")
        salvar_final(resultado)
        if os.path.exists(CHECKPOINT_FILE):
            os.remove(CHECKPOINT_FILE)
        print(f"Arquivo salvo em: {OUTPUT_FILE}")
        return

    pendentes = versiculos[ja_processados:]
    print(f"Versículos pendentes: {len(pendentes)}")
    print(f"Processando em batches de {BATCH_SIZE}...\n")

    for i in range(0, len(pendentes), BATCH_SIZE):
        batch = pendentes[i:i + BATCH_SIZE]
        textos = [
            f"{v['book']} {v['chapter']}:{v['verse']} — {v['text']}"
            for v in batch
        ]

        embeddings = model.encode(textos, show_progress_bar=False)

        for j, item in enumerate(batch):
            novo = item.copy()
            novo["embedding"] = embeddings[j].tolist()
            resultado.append(novo)

        salvar_checkpoint(resultado)

        processados_total = ja_processados + i + len(batch)
        pct = processados_total / total * 100
        print(f"  {processados_total}/{total} ({pct:.1f}%) — checkpoint salvo")

    print("\nTodos os versículos processados. Salvando arquivo final...")
    salvar_final(resultado)

    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    print(f"Arquivo salvo em: {OUTPUT_FILE}")
    print(f"Total embedado: {len(resultado)} versículos")


if __name__ == "__main__":
    main()
