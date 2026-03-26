import json
import os
from dotenv import load_dotenv
import anthropic
from buscar_versiculos import buscar_versiculos

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")

if not api_key:
    raise ValueError("A chave ANTHROPIC_API_KEY não foi encontrada no arquivo .env")

client = anthropic.Anthropic(api_key=api_key)

def montar_contexto(lista_versiculos):
    linhas = []

    for v in lista_versiculos:
        referencia = f'{v["book"]} {v["chapter"]}:{v["verse"]}'
        linhas.append(f'{referencia} — {v["text"]}')

    return "\n\n".join(linhas)

pergunta = input("Pergunta bíblica: ")

versiculos_encontrados = buscar_versiculos(pergunta)

if not versiculos_encontrados:
    print("\nNenhum versículo foi encontrado para essa busca.")
    raise SystemExit

contexto = montar_contexto(versiculos_encontrados)

prompt_usuario = f"""
Pergunta do usuário:
{pergunta}

Versículos encontrados:
{contexto}

Tarefa:
Responda com base principal nesses versículos.

Formato da resposta:
1. Resposta direta em 2 a 4 linhas
2. Explicação bíblica
3. Referências usadas
4. Se houver dúvida interpretativa, mencione com honestidade

Regras:
- Não invente versículos
- Não afirme algo que não esteja bem apoiado nos textos fornecidos
- Seja claro, reverente e organizado
- Priorize o sentido dos versículos encontrados
"""

resposta = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=900,
    system="""
Você é um assistente de estudo bíblico.
Sua função é explicar com clareza, reverência e fidelidade ao texto bíblico fornecido.
Evite generalizações soltas.
Baseie a resposta principalmente nos versículos recebidos.
Se houver limitação nos textos encontrados, diga isso com honestidade.
""",
    messages=[
        {"role": "user", "content": prompt_usuario}
    ]
)

print("\n" + "=" * 60)
print("VERSÍCULOS ENCONTRADOS:\n")
print(contexto)

print("\n" + "=" * 60)
print("RESPOSTA DA IA:\n")
print(resposta.content[0].text)
print("=" * 60)