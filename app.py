"""
Gemma-Responder: Offline Disaster Intelligence System
Uses Gemma 4 E2B/E4B via Ollama for edge deployment
"""

import json
import base64
import datetime
import os
from pathlib import Path
from typing import Optional

# ── Ollama client (pip install ollama) ──────────────────────────────────────
import ollama

# ── FastAPI for the local web server (pip install fastapi uvicorn) ──────────
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ── ChromaDB for offline RAG (pip install chromadb sentence-transformers) ───
import chromadb
from chromadb.utils import embedding_functions

app = FastAPI(title="Gemma-Responder")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────────────────────
MODEL = "gemma3:4b"          # swap to gemma3:2b for E2B / gemma3:8b for larger
EMBED_MODEL = "all-MiniLM-L6-v2"   # local embedding model — no internet needed


# ──────────────────────────────────────────────────────────────────────────────
# OFFLINE RAG — build a local knowledge base from disaster-response docs
# ──────────────────────────────────────────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path="./chroma_db")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBED_MODEL
)

collection = chroma_client.get_or_create_collection(
    name="disaster_kb",
    embedding_function=embed_fn,
)

DISASTER_KNOWLEDGE = [
    # Flood response
    {"id": "flood_1", "text": "During floods, move immediately to higher ground. Do not walk in moving water — 6 inches can knock you down, 12 inches can carry away a vehicle. Cut electricity at the breaker if water is rising indoors."},
    {"id": "flood_2", "text": "Flood evacuation routes: always pre-identify two exits from your area. Avoid underpasses, bridges, and drainage channels. If trapped in a vehicle, exit and climb to the roof only if water is rising."},
    {"id": "flood_3", "text": "Post-flood safety: do not return until authorities clear the area. Wear rubber boots and gloves. Boil all water before drinking. Watch for structural instability in buildings."},
    # Earthquake response
    {"id": "eq_1", "text": "During an earthquake: Drop, Cover, and Hold On. Get under a sturdy table or desk. Stay away from windows, exterior walls, and anything that could fall. Do NOT run outside."},
    {"id": "eq_2", "text": "After an earthquake: check for injuries, gas leaks (smell), and structural damage (cracks in walls/floors). If you smell gas, open windows and leave immediately. Do not use matches or electrical switches."},
    {"id": "eq_3", "text": "Earthquake aftershocks: expect multiple aftershocks after the main quake. They can still cause structural collapse. Stay in open areas away from buildings."},
    # Medical triage
    {"id": "med_1", "text": "Triage priority (START method): Red — life-threatening, needs immediate care. Yellow — serious but stable. Green — minor injuries, can wait. Black — deceased or unsurvivable injuries."},
    {"id": "med_2", "text": "Wound care without medical supplies: apply firm direct pressure to bleeding wounds. Use clean cloth. Do NOT remove impaled objects. Elevate injured limbs above heart level if no fracture is suspected."},
    {"id": "med_3", "text": "Signs of shock: pale/cold/clammy skin, rapid weak pulse, confusion, shallow breathing. Lay person flat, elevate legs 12 inches, keep warm, do not give food or water."},
    # General survival
    {"id": "surv_1", "text": "Emergency water: humans need minimum 1 litre per day for survival, 3L for normal activity. Collect rainwater in clean containers. Boil for 1 minute at altitude, 3 minutes at sea level."},
    {"id": "surv_2", "text": "Signaling for rescue: use a mirror or phone screen to reflect sunlight. Create a large SOS symbol (10m x 10m minimum) visible from air using rocks or debris. Whistle blasts: 3 short = distress."},
    {"id": "surv_3", "text": "Shelter priorities: protection from wind and rain first, then insulation from ground. A debris hut or lean-to can retain body heat. Never sleep directly on bare ground — use leaves, cardboard, or clothing."},
]

def seed_knowledge_base():
    """Populate the local ChromaDB with disaster-response knowledge."""
    existing = collection.get(ids=[k["id"] for k in DISASTER_KNOWLEDGE])
    existing_ids = set(existing["ids"])
    new_docs = [k for k in DISASTER_KNOWLEDGE if k["id"] not in existing_ids]
    if new_docs:
        collection.add(
            ids=[k["id"] for k in new_docs],
            documents=[k["text"] for k in new_docs],
        )
        print(f"✅ Seeded {len(new_docs)} knowledge entries into local vector DB.")
    else:
        print("✅ Knowledge base already populated.")

seed_knowledge_base()


# ──────────────────────────────────────────────────────────────────────────────
# OFFLINE FUNCTION CALLING — local tools the model can invoke
# ──────────────────────────────────────────────────────────────────────────────

def get_offline_map_data(location: str, disaster_type: str) -> dict:
    """
    Simulates an offline GPS/map database query.
    In production: replace with a local SQLite DB containing OSM data
    (download via osmconvert and store offline).
    """
    # Hardcoded demo data — in production this queries a local OSM SQLite DB
    routes = {
        "flood": {
            "primary_route": "Head NORTH on NH-44 toward higher elevation. Avoid river crossings.",
            "shelter": "Government High School (2.3 km NE) — confirmed flood shelter, capacity 400.",
            "hazards": "Railway underpass at 1.1km FLOODED — do not attempt.",
            "coordinates": {"shelter_lat": 28.7041, "shelter_lon": 77.1025},
        },
        "earthquake": {
            "primary_route": "Move to nearest open ground — avoid all buildings.",
            "shelter": "District Sports Ground (1.8 km W) — open area, no structural risk.",
            "hazards": "Old bridge on MG Road — structural integrity unknown, avoid.",
            "coordinates": {"shelter_lat": 28.6929, "shelter_lon": 77.0896},
        },
        "default": {
            "primary_route": "Follow marked civil defence evacuation signs.",
            "shelter": "Nearest community centre or school.",
            "hazards": "Check with local authorities for specific hazards.",
            "coordinates": {},
        },
    }
    key = disaster_type.lower() if disaster_type.lower() in routes else "default"
    return {"location": location, "disaster_type": disaster_type, **routes[key]}


def check_local_weather_sensor() -> dict:
    """
    Reads from a local weather station (simulated).
    In production: reads from a USB weather sensor or local IoT device.
    """
    return {
        "temperature_c": 31,
        "humidity_pct": 87,
        "wind_speed_kmh": 45,
        "wind_direction": "SW",
        "barometric_pressure_hpa": 998,
        "rainfall_last_hour_mm": 34,
        "alert": "HIGH RAINFALL — flood risk elevated in low-lying areas.",
        "timestamp": datetime.datetime.now().isoformat(),
    }


def get_resource_inventory() -> dict:
    """
    Returns current emergency supply inventory from a local JSON store.
    In production: syncs with a local SQLite DB managed by relief coordinators.
    """
    inventory_file = Path("./inventory.json")
    if inventory_file.exists():
        with open(inventory_file) as f:
            return json.load(f)
    # Default demo inventory
    return {
        "water_litres": 450,
        "food_rations": 120,
        "first_aid_kits": 15,
        "blankets": 80,
        "flashlights": 30,
        "radio_sets": 4,
        "last_updated": datetime.datetime.now().isoformat(),
        "location": "Primary Relief Camp — District Collectorate",
    }


# Tool registry — maps function names to callables
TOOLS = {
    "get_offline_map_data": get_offline_map_data,
    "check_local_weather_sensor": check_local_weather_sensor,
    "get_resource_inventory": get_resource_inventory,
}

# Tool schemas for Gemma 4 native function calling
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_offline_map_data",
            "description": "Query the offline GPS/map database for evacuation routes, nearby shelters, and known hazards for a given location and disaster type.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "The current location or area name."},
                    "disaster_type": {"type": "string", "description": "Type of disaster: flood, earthquake, fire, etc."},
                },
                "required": ["location", "disaster_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_local_weather_sensor",
            "description": "Read current weather data from the local weather sensor. Returns temperature, humidity, wind, rainfall, and any weather alerts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_resource_inventory",
            "description": "Check current emergency supply inventory at the local relief camp.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# OFFLINE RAG — retrieve relevant knowledge before answering
# ──────────────────────────────────────────────────────────────────────────────

def retrieve_knowledge(query: str, n_results: int = 3) -> str:
    """Query local vector DB and return relevant disaster-response knowledge."""
    results = collection.query(query_texts=[query], n_results=n_results)
    docs = results.get("documents", [[]])[0]
    if not docs:
        return ""
    return "\n".join(f"- {doc}" for doc in docs)


# ──────────────────────────────────────────────────────────────────────────────
# CORE INFERENCE — agentic loop with function calling + RAG
# ──────────────────────────────────────────────────────────────────────────────

def run_gemma_agent(user_message: str, image_base64: Optional[str] = None) -> dict:
    """
    Full agentic loop:
    1. Retrieve relevant knowledge (offline RAG)
    2. Call Gemma 4 with system prompt + knowledge + user message (+ optional image)
    3. If Gemma calls a tool → execute it locally → feed result back
    4. Return final response + metadata
    """
    # Step 1: Offline RAG
    knowledge = retrieve_knowledge(user_message)

    system_prompt = f"""You are Gemma-Responder, an offline disaster intelligence assistant running entirely on a local device with NO internet connection.

You have access to local tools and a knowledge base. Use them to provide life-saving, accurate guidance.

RETRIEVED KNOWLEDGE (from local disaster-response database):
{knowledge if knowledge else "No specific entries found — rely on your training."}

CRITICAL RULES:
- Be concise and actionable. People may be in danger.
- Always prioritize life safety over property.
- When uncertain, err on the side of caution.
- If you need map data or weather info, call the appropriate tool.
- Format responses clearly with priority levels: 🔴 IMMEDIATE / 🟡 IMPORTANT / 🟢 WHEN SAFE."""

    # Build message content
    content = []
    if image_base64:
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": image_base64,
            },
        })
    content.append({"type": "text", "text": user_message})

    messages = [{"role": "user", "content": content if image_base64 else user_message}]

    tools_used = []
    iterations = 0
    max_iterations = 5  # prevent infinite loops

    while iterations < max_iterations:
        iterations += 1

        # Call Gemma 4 via Ollama
        response = ollama.chat(
            model=MODEL,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            # NOTE: Ollama's Gemma 4 supports native function calling
            # tools=TOOL_SCHEMAS,  # uncomment when Ollama version supports it
        )

        assistant_message = response["message"]
        messages.append(assistant_message)

        # Check for tool calls (native function calling)
        if hasattr(assistant_message, "tool_calls") and assistant_message.get("tool_calls"):
            for tool_call in assistant_message["tool_calls"]:
                fn_name = tool_call["function"]["name"]
                fn_args = tool_call["function"].get("arguments", {})

                if fn_name in TOOLS:
                    tool_result = TOOLS[fn_name](**fn_args)
                    tools_used.append(fn_name)
                    messages.append({
                        "role": "tool",
                        "content": json.dumps(tool_result),
                    })
        else:
            # No more tool calls — we have the final answer
            break

    return {
        "response": assistant_message["content"],
        "tools_used": tools_used,
        "knowledge_retrieved": bool(knowledge),
        "model": MODEL,
        "offline": True,
        "timestamp": datetime.datetime.now().isoformat(),
    }


# ──────────────────────────────────────────────────────────────────────────────
# API ENDPOINTS
# ──────────────────────────────────────────────────────────────────────────────

@app.post("/api/query")
async def query_endpoint(
    message: str = Form(...),
    image: Optional[UploadFile] = File(None),
):
    """Main query endpoint — accepts text and optional image."""
    image_b64 = None
    if image:
        img_bytes = await image.read()
        image_b64 = base64.b64encode(img_bytes).decode("utf-8")

    result = run_gemma_agent(message, image_b64)
    return JSONResponse(result)


@app.post("/api/triage-image")
async def triage_image(image: UploadFile = File(...)):
    """Dedicated endpoint for structural/medical image triage."""
    img_bytes = await image.read()
    image_b64 = base64.b64encode(img_bytes).decode("utf-8")

    triage_prompt = """Analyze this image for disaster response triage.
    
    Assess:
    1. STRUCTURAL DAMAGE: Rate severity (none/minor/moderate/severe/catastrophic). Identify visible damage types.
    2. MEDICAL INJURIES (if people visible): Apply START triage — Red/Yellow/Green/Black priority.
    3. IMMEDIATE HAZARDS: List any visible dangers (fire, flooding, unstable structures, downed power lines).
    4. RECOMMENDED ACTION: What should responders do first?
    
    Be specific and clinical. Lives depend on accuracy."""

    result = run_gemma_agent(triage_prompt, image_b64)
    return JSONResponse(result)


@app.get("/api/weather")
async def weather_endpoint():
    """Get local weather sensor data."""
    return JSONResponse(check_local_weather_sensor())


@app.get("/api/inventory")
async def inventory_endpoint():
    """Get emergency supply inventory."""
    return JSONResponse(get_resource_inventory())


@app.get("/api/map")
async def map_endpoint(location: str = "current", disaster: str = "flood"):
    """Get offline map/evacuation data."""
    return JSONResponse(get_offline_map_data(location, disaster))


@app.get("/api/health")
async def health():
    """System health check."""
    try:
        models = ollama.list()
        model_names = [m["name"] for m in models.get("models", [])]
        gemma_ready = any("gemma" in m for m in model_names)
    except Exception:
        gemma_ready = False

    return {
        "status": "online",
        "offline_capable": True,
        "model": MODEL,
        "gemma_ready": gemma_ready,
        "knowledge_base_entries": collection.count(),
        "timestamp": datetime.datetime.now().isoformat(),
    }


# ──────────────────────────────────────────────────────────────────────────────
# SERVE STATIC FRONTEND
# ──────────────────────────────────────────────────────────────────────────────

if os.path.exists("./frontend"):
    app.mount("/", StaticFiles(directory="./frontend", html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    print("🚨 Starting Gemma-Responder — Offline Disaster Intelligence System")
    print(f"📡 Model: {MODEL} | Mode: FULLY OFFLINE")
    print("🌐 Open http://localhost:8000 in your browser")
    uvicorn.run(app, host="0.0.0.0", port=8000)
