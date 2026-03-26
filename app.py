from flask import Flask, render_template, request
from buscar_versiculos import buscar_versiculos
import anthropic
import os
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic(
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

app = Flask(__name__)

def montar_contexto(lista_versiculos):
    linhas = []

    for v in lista_versiculos:
        referencia = f'{v["book"]} {v["chapter"]}:{v["verse"]}'
        linhas.append(f'{referencia} — {v["text"]}')

    return "\n\n".join(linhas)

@app.route("/", methods=["GET", "POST"])
def home():
    pergunta = None
    resposta = None
    versiculos = []

    if request.method == "POST":
        pergunta = request.form.get("pergunta", "").strip()

        if pergunta:
            versiculos = buscar_versiculos(pergunta)
            contexto = montar_contexto(versiculos)

            prompt = f"""
Pergunta:
{pergunta}

Versículos:
{contexto}

Responda com base nesses versículos.
Seja claro, organizado e cite referências.
"""

            resposta_ai = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=800,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            resposta = resposta_ai.content[0].text

    return render_template(
        "index.html",
        pergunta=pergunta,
        resposta=resposta,
        versiculos=versiculos
    )

if __name__ == "__main__":
    app.run(debug=True)