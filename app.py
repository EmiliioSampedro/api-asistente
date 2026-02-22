import os
import pickle
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
import openai
import logging

load_dotenv()
app = Flask(__name__)
CORS(app)

openai.api_key = os.getenv("OPENAI_API_KEY")

from sentence_transformers import SentenceTransformer
modelo = SentenceTransformer('paraphrase-MiniLM-L3-v2')

with open("fragmentos.pkl", "rb") as f:
    fragmentos = pickle.load(f)
with open("embeddings.pkl", "rb") as f:
    embeddings = pickle.load(f)

def buscar(pregunta, top_k=5):
    emb_pregunta = modelo.encode(pregunta)
    sims = []
    for i, emb in enumerate(embeddings):
        sim = np.dot(emb_pregunta, emb) / (np.linalg.norm(emb_pregunta) * np.linalg.norm(emb))
        sims.append((i, sim))
    sims.sort(key=lambda x: x[1], reverse=True)
    return [fragmentos[i] for i, _ in sims[:top_k]]

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    pregunta = data.get('pregunta', '')
    contexto = "\n\n".join(buscar(pregunta))
    respuesta = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Eres un asistente para opositores."},
            {"role": "user", "content": f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"}
        ]
    )
    return jsonify({"respuesta": respuesta.choices[0].message.content})

@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "online"})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 10000))
    app.run(host='0.0.0.0', port=port)