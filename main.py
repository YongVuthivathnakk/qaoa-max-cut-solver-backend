from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="QAOA Max-Cut Solver API")

# Lets the Next.js dev server (port 3000) call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Graph(BaseModel):
    num_nodes: int
    edges: list[tuple[int, int]]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/solve")
def solve(graph: Graph):
    # Placeholder: replace with the QAOA solver
    return {"num_nodes": graph.num_nodes, "num_edges": len(graph.edges)}