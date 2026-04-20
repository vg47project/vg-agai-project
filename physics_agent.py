# physics_agent.py - Physics Study Buddy with LangGraph, RAG, Memory, Eval, Tool
# Uses GitHub Models (free) via OpenAI-compatible API

import os
import math
import re
from datetime import datetime
from typing import TypedDict, List, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# Load GitHub token from .env file
load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

if not GITHUB_TOKEN:
    raise ValueError("GITHUB_TOKEN not found. Create a .env file with your token.")

# ============================================================
# 1. CONFIGURE GITHUB MODELS (OpenAI-Compatible)
# ============================================================
MODEL_NAME = "gpt-4o-mini"
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=GITHUB_TOKEN,
    base_url="https://models.inference.ai.azure.com/",
    temperature=0.1
)

# ============================================================
# 2. KNOWLEDGE BASE (10 physics topics)
# ============================================================
topics = [
    {"id": "phy_001", "topic": "Newton's Laws", "text": "Newton's first law: Inertia. Second law: F = ma (force = mass × acceleration). Third law: Action-reaction."},
    {"id": "phy_002", "topic": "Kinematics", "text": "Equations of motion: v = u + at, s = ut + ½at², v² = u² + 2as. For constant acceleration."},
    {"id": "phy_003", "topic": "Work-Energy Theorem", "text": "Work done = change in kinetic energy. W = ΔKE = ½mv² - ½mu². Also W = F·d·cosθ."},
    {"id": "phy_004", "topic": "Ohm's Law", "text": "V = IR. Voltage = Current × Resistance. Power P = VI = I²R = V²/R."},
    {"id": "phy_005", "topic": "Thermodynamics", "text": "First law: ΔU = Q - W. Second law: Entropy of isolated system never decreases."},
    {"id": "phy_006", "topic": "Electrostatics", "text": "Coulomb's law: F = k q1 q2 / r², with k = 9×10⁹ N·m²/C². Electric field E = F/q."},
    {"id": "phy_007", "topic": "Optics", "text": "Snell's law: n₁ sinθ₁ = n₂ sinθ₂. Lens formula: 1/f = 1/v - 1/u."},
    {"id": "phy_008", "topic": "Quantum Mechanics", "text": "Planck's relation: E = hf, where h = 6.626×10⁻³⁴ J·s. De Broglie wavelength: λ = h/p."},
    {"id": "phy_009", "topic": "Gravitation", "text": "Newton's law: F = G m1 m2 / r², G = 6.67×10⁻¹¹ N·m²/kg². g = 9.8 m/s² on Earth."},
    {"id": "phy_010", "topic": "Help", "text": "If unsure, ask your professor or visit the physics help center. Do not rely solely on this bot for exam answers."},
]

# ============================================================
# 3. BUILD CHROMADB VECTOR STORE
# ============================================================
embedder = SentenceTransformer('all-MiniLM-L6-v2')
chroma_client = chromadb.Client()
collection = chroma_client.create_collection("physics_topics")

for doc in topics:
    emb = embedder.encode(doc["text"]).tolist()
    collection.add(
        ids=[doc["id"]],
        embeddings=[emb],
        documents=[doc["text"]],
        metadatas=[{"topic": doc["topic"]}]
    )
print("✅ ChromaDB ready (Physics KB)")

# ============================================================
# 4. STATE DEFINITION
# ============================================================
class PhysicsState(TypedDict):
    question: str
    messages: Annotated[List, add_messages]
    route: Literal["retrieve", "tool", "skip"]
    retrieved: str
    sources: List[dict]
    tool_result: str
    answer: str
    faithfulness: float
    eval_retries: int
    user_name: str

def create_initial_state(question: str) -> PhysicsState:
    return {
        "question": question,
        "messages": [],
        "route": "retrieve",
        "retrieved": "",
        "sources": [],
        "tool_result": "",
        "answer": "",
        "faithfulness": 0.0,
        "eval_retries": 0,
        "user_name": "",
    }

# ============================================================
# 5. NODE FUNCTIONS
# ============================================================
def call_llm(prompt: str, temperature: float = 0.0) -> str:
    response = llm.invoke(prompt)
    return response.content

def memory_node(state: PhysicsState):
    messages = state.get("messages", [])
    messages.append({"role": "user", "content": state["question"]})
    if len(messages) > 6:
        messages = messages[-6:]
    user_name = state.get("user_name", "")
    q_lower = state["question"].lower()
    if "my name is" in q_lower:
        parts = q_lower.split("my name is")
        if len(parts) > 1:
            user_name = parts[1].strip().split()[0].capitalize()
    elif "call me" in q_lower:
        parts = q_lower.split("call me")
        if len(parts) > 1:
            user_name = parts[1].strip().split()[0].capitalize()
    return {"messages": messages, "user_name": user_name}

def router_node(state: PhysicsState):
    q_lower = state["question"].lower()
    
    # Memory-only questions
    if any(phrase in q_lower for phrase in ["what is my name", "who am i"]):
        return {"route": "skip"}
    
    # Tool for calculations (contains numbers, operators, or keywords)
    if any(word in q_lower for word in ["calculate", "solve", "evaluate", "=", "+", "-", "*", "/", "sqrt", "power"]) or any(c.isdigit() for c in state["question"]):
        return {"route": "tool"}
    
    # Force retrieve for concept questions
    if any(phrase in q_lower for phrase in ["what is", "explain", "define", "state", "describe", "derive", "law", "formula", "equation"]):
        return {"route": "retrieve"}
    
    # Fallback to LLM router
    prompt = f"""You are a router for a physics tutor bot. Decide:
- 'retrieve' if the question asks about concepts, laws, formulas, definitions.
- 'tool' if it asks for a calculation or numerical answer.
- 'skip' if it's a greeting, thank you, or memory-only.
Question: {state['question']}
Answer only one word: retrieve, tool, or skip."""
    route = call_llm(prompt, temperature=0.0).strip().lower()
    if route not in ["retrieve", "tool", "skip"]:
        route = "retrieve"
    return {"route": route}

def retrieval_node(state: PhysicsState):
    q_lower = state["question"].lower()
    
    # Quick keyword fallback for common questions (ensures retrieval works even if embedding fails)
    keyword_answers = {
        "newton's second law": "Newton's second law: Force = mass × acceleration (F = ma).",
        "newton second law": "Newton's second law: F = ma.",
        "second law": "Newton's second law: F = ma.",
        "newton's first law": "Newton's first law: An object at rest stays at rest, and an object in motion stays in motion unless acted by an external force (inertia).",
        "newton's third law": "Newton's third law: For every action, there is an equal and opposite reaction.",
        "ohms law": "Ohm's law: V = IR (Voltage = Current × Resistance).",
        "kinematics": "Kinematics equations: v = u + at, s = ut + ½at², v² = u² + 2as.",
        "work-energy": "Work-Energy Theorem: Work done = change in kinetic energy (W = ΔKE).",
    }
    for key, answer in keyword_answers.items():
        if key in q_lower:
            return {"retrieved": answer, "sources": [{"topic": "Physics Concept"}]}
    
    # Normal ChromaDB retrieval
    emb = embedder.encode(state["question"]).tolist()
    results = collection.query(emb, n_results=5)
    docs = results['documents'][0]
    metas = results['metadatas'][0]
    if not docs:
        return {"retrieved": "No relevant physics information found.", "sources": []}
    context = "\n\n".join([f"[{m['topic']}] {d}" for d, m in zip(docs, metas)])
    return {"retrieved": context, "sources": metas}

def skip_retrieval_node(state: PhysicsState):
    return {"retrieved": "", "sources": []}

def tool_node(state: PhysicsState):
    """Safe calculator tool – evaluates math expressions"""
    q = state["question"].lower()
    # Try to extract expression after keywords
    match = re.search(r'(?:calculate|what is|solve|evaluate)\s*(.+?)(?:\?|$)', q, re.IGNORECASE)
    if match:
        expr = match.group(1).strip()
    else:
        # Remove common words and keep math characters
        expr = re.sub(r'[^0-9+\-*/().%sqrt^pi e]', '', q)
        if not expr:
            expr = q
    expr = expr.replace('^', '**')
    allowed_names = {"sqrt": math.sqrt, "pi": math.pi, "e": math.e}
    try:
        result = eval(expr, {"__builtins__": {}}, allowed_names)
        # Format result nicely
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return {"tool_result": f"Calculation result: {result}"}
    except Exception as e:
        return {"tool_result": f"Could not calculate. Please provide a valid math expression."}

def answer_node(state: PhysicsState):
    user_name = state.get("user_name", "")
    q_lower = state["question"].lower()
    
    # Direct answer for name query
    if "what is my name" in q_lower or "who am i" in q_lower:
        if user_name:
            return {"answer": f"Your name is {user_name}."}
        else:
            return {"answer": "I don't know your name yet. Please tell me: 'My name is ...'"}
    
    system = """You are a physics tutor. Answer ONLY using the provided context.
If the context does NOT contain the answer, say: "I don't know. Please ask your professor or check your textbook."
Never invent formulas or values. Be helpful but concise."""
    
    if state.get("retrieved"):
        context = state["retrieved"]
    elif state.get("tool_result"):
        context = f"Tool result: {state['tool_result']}"
    else:
        context = "No context provided."
    
    # If user just stated their name, acknowledge it directly
    if user_name and ("my name is" in q_lower or "call me" in q_lower):
        return {"answer": f"Nice to meet you, {user_name}! Ask me any physics question."}
    
    greeting = f"Student name is {user_name}. " if user_name else ""
    full_prompt = f"{system}\n\n{greeting}Context:\n{context}\n\nQuestion: {state['question']}\nAnswer:"
    answer = call_llm(full_prompt, temperature=0.1)
    return {"answer": answer}

def eval_node(state: PhysicsState):
    if not state.get("retrieved"):
        return {"faithfulness": 1.0, "eval_retries": state.get("eval_retries", 0) + 1}
    prompt = f"""Rate faithfulness 0-1. 1 = answer uses ONLY context.
Context: {state['retrieved']}
Answer: {state['answer']}
Score only:"""
    try:
        score = float(call_llm(prompt, temperature=0.0).strip())
    except:
        score = 0.5
    return {"faithfulness": score, "eval_retries": state.get("eval_retries", 0) + 1}

def save_node(state: PhysicsState):
    messages = state.get("messages", [])
    messages.append({"role": "assistant", "content": state["answer"]})
    return {"messages": messages}

# ============================================================
# 6. GRAPH ASSEMBLY
# ============================================================
def route_decision(state: PhysicsState) -> Literal["retrieve", "skip", "tool"]:
    return state["route"]

def eval_decision(state: PhysicsState) -> Literal["answer", "save"]:
    if state["faithfulness"] >= 0.7 or state["eval_retries"] >= 2:
        return "save"
    else:
        return "answer"

graph = StateGraph(PhysicsState)
graph.add_node("memory", memory_node)
graph.add_node("router", router_node)
graph.add_node("retrieve", retrieval_node)
graph.add_node("skip", skip_retrieval_node)
graph.add_node("tool", tool_node)
graph.add_node("answer", answer_node)
graph.add_node("eval", eval_node)
graph.add_node("save", save_node)

graph.set_entry_point("memory")
graph.add_edge("memory", "router")
graph.add_conditional_edges("router", route_decision, {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
graph.add_edge("retrieve", "answer")
graph.add_edge("skip", "answer")
graph.add_edge("tool", "answer")
graph.add_edge("answer", "eval")
graph.add_conditional_edges("eval", eval_decision, {"answer": "answer", "save": "save"})
graph.add_edge("save", END)

app = graph.compile(checkpointer=MemorySaver())
print("✅ LangGraph compiled successfully (Physics Tutor).\n")

def ask(question: str, thread_id: str = "default_user") -> str:
    initial = create_initial_state(question)
    result = app.invoke(initial, config={"configurable": {"thread_id": thread_id}})
    return result["answer"]

if __name__ == "__main__":
    print(ask("What is Newton's second law?"))
    print(ask("My name is Vaibhav", "user1"))
    print(ask("What is my name?", "user1"))
    print(ask("Calculate 5 * 9.8 * 2"))
    print(ask("What is the capital of France?")
