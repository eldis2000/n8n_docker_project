import json
from memory_agent import MemoryAgent

class WorkflowMemory:
    def __init__(self, qdrant_url, collection):
        self.memory = MemoryAgent(qdrant_url, collection)

    def save_workflow(self, workflow_name, output):
        text = f"워크플로 {workflow_name} 실행결과: {json.dumps(output, ensure_ascii=False)}"
        self.memory.add("workflow", text)

    def search_related(self, query):
        return self.memory.search(query)
