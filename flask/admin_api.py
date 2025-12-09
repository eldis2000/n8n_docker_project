from flask import Blueprint, jsonify, request
from qdrant_client import QdrantClient

admin_bp = Blueprint("admin", __name__)

@admin_bp.route("/admin/status", methods=["GET"])
def status():
    return jsonify({"status": "running"})

@admin_bp.route("/admin/reset_memory", methods=["POST"])
def reset_memory():
    qdrant = QdrantClient(url=request.json.get("qdrant_url", "http://qdrant:6333"))
    collections = qdrant.get_collections().collections
    for c in collections:
        qdrant.delete_collection(c.name)
    return jsonify({"reset": True, "collections_deleted": [c.name for c in collections]})

@admin_bp.route("/admin/set_model", methods=["POST"])
def set_model():
    """Set default model for AI agent"""
    model = request.json.get("model", "llama3.2")
    with open("/app/current_model.txt", "w") as f:
        f.write(model)
    return jsonify({"model_set": model})
