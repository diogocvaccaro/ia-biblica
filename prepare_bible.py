import json
import os
import re
import unicodedata

BASE_DIR = os.path.dirname(__file__)
INPUT_FILE = os.path.join(BASE_DIR, "versiculos.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "data", "bible_full_prepared.json")


def slugify(text):
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def limpar_texto(texto):
    if not isinstance(texto, str):
        return ""
    texto = texto.strip()
    texto = re.sub(r"\s+", " ", texto)
    return texto


def preparar_biblia():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Arquivo não encontrado: {INPUT_FILE}")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        biblia = json.load(f)

    versiculos_preparados = []

    for item in biblia:
        book = item.get("book")
        chapter = item.get("chapter")
        verse = item.get("verse")
        text = limpar_texto(item.get("text", ""))

        if not book or chapter is None or verse is None or not text:
            continue

        verse_id = f"{slugify(str(book))}-{chapter}-{verse}"

        versiculos_preparados.append({
            "id": verse_id,
            "book": str(book),
            "chapter": int(chapter),
            "verse": int(verse),
            "text": text
        })

    data_dir = os.path.join(BASE_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(versiculos_preparados, f, ensure_ascii=False, indent=2)

    print(f"Total de versículos preparados: {len(versiculos_preparados)}")
    print(f"Arquivo salvo em: {OUTPUT_FILE}")

    if versiculos_preparados:
        print("\nPrimeiro item:")
        print(json.dumps(versiculos_preparados[0], ensure_ascii=False, indent=2))

        print("\nÚltimo item:")
        print(json.dumps(versiculos_preparados[-1], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    preparar_biblia()