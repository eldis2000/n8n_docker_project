from flask import Flask, request, jsonify
import requests
import os
from memory_agent import MemoryAgent
from admin_api import admin_bp

app = Flask(__name__)
app.register_blueprint(admin_bp)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://host.docker.internal:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
agent = MemoryAgent(qdrant_url=QDRANT_URL)

@app.route("/")
def home():
    return {"message": "🧠 Flask + Qdrant + Ollama Agent Ready!"}

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_input = data.get("message", "")
    model = data.get("model", "llama3.2")

    # 이전 대화 검색
    past_contexts = agent.search_memory(user_input)
    context = "\n".join(past_contexts)

    # Ollama에 전달할 프롬프트 구성
    prompt = f"이전 대화 기록:\n{context}\n\n사용자: {user_input}\nAI:"
    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={"model": model, "prompt": prompt}
    )

    reply = response.json().get("response", "").strip()
    agent.add_message("user", user_input)
    agent.add_message("assistant", reply)

    return jsonify({"reply": reply, "context": past_contexts})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
