"""
gemma_responder_demo.py
────────────────────────────────────────────────────────────────────────────
Standalone demo — run this to test Gemma-Responder WITHOUT starting a server.

Requirements:
    pip install ollama chromadb sentence-transformers

Then pull the model:
    ollama pull gemma3:4b

Then run:
    python gemma_responder_demo.py
"""

import json
import datetime
from pathlib import Path

# ── Try importing dependencies with clear error messages ───────────────────
try:
    import ollama
except ImportError:
    raise SystemExit("❌ Install ollama: pip install ollama")

try:
    import chromadb
    from chromadb.utils import embedding_functions
except ImportError:
    raise SystemExit("❌ Install chromadb: pip install chromadb sentence-transformers")


# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
MODEL = "gemma3:4b"   # E4B variant — optimised for edge (4-bit quantised via Ollama)
                       # Use "gemma3:2b" for E2B on very low-resource hardware


# ──────────────────────────────────────────────────────────────────────────────
# OFFLINE VECTOR KNOWLEDGE BASE  (no internet needed after first setup)
# ──────────────────────────────────────────────────────────────────────────────
print("📚 Initialising offline knowledge base...")
client = chromadb.PersistentClient(path="./demo_chroma_db")
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"   # tiny, fast, runs fully offline
)
kb = client.get_or_create_collection("disaster_kb", embedding_function=embed_fn)

KNOWLEDGE = [
    ("flood_1", "During floods, move immediately to higher ground. 6 inches of moving water can knock an adult down."),
    ("flood_2", "Avoid underpasses, bridges, and drainage channels during floods. Never drive through flooded roads."),
    ("eq_1",   "During earthquake: Drop, Cover, Hold On. Get under sturdy furniture. Stay away from windows."),
    ("eq_2",   "After earthquake: check for gas leaks, structural cracks. Do NOT use matches or electrical switches."),
    ("med_1",  "START triage: Red=life-threatening, Yellow=serious/stable, Green=minor, Black=deceased/unsurvivable."),
    ("med_2",  "Bleeding: apply firm direct pressure with clean cloth. Never remove impaled objects. Elevate limb."),
    ("surv_1", "Minimum water for survival: 1 litre/day. Boil water 3 minutes at sea level before drinking."),
    ("surv_2", "SOS signal: 3 whistle blasts or 3 fires in a triangle. Mirror flash visible up to 16km."),
]

existing_ids = set(kb.get(ids=[k[0] for k in KNOWLEDGE])["ids"])
new = [(k, v) for k, v in KNOWLEDGE if k not in existing_ids]
if new:
    kb.add(ids=[k for k, _ in new], documents=[v for _, v in new])
    print(f"  ✅ Added {len(new)} knowledge entries to local vector DB")
else:
    print("  ✅ Knowledge base already ready")


# ──────────────────────────────────────────────────────────────────────────────
# LOCAL TOOLS  (simulating offline function calling)
# ──────────────────────────────────────────────────────────────────────────────

def get_offline_map_data(location: str, disaster_type: str) -> dict:
    """
    In production: queries a local SQLite DB with OpenStreetMap data.
    Demo: returns realistic hardcoded data.
    
    WHY THIS APPROACH: Pre-downloaded OSM data (via osmconvert) stored in SQLite
    enables sub-10ms geospatial queries with zero network dependency.
    """
    routes = {
        "flood": {
            "evacuation_route": "HEAD NORTH — NH-44, avoid all river crossings",
            "nearest_shelter": "Government High School, 2.3km NE (capacity: 400 people)",
            "known_hazards": ["Railway underpass 1.1km S — FLOODED", "Ring Road bridge — weakened"],
            "gps_coords": {"shelter": [28.7041, 77.1025]},
        },
        "earthquake": {
            "evacuation_route": "Move to nearest OPEN GROUND immediately",
            "nearest_shelter": "District Sports Ground, 1.8km W (open area, no structural risk)",
            "known_hazards": ["Old MG Road bridge — structural integrity unknown", "Gas main on Civil Lines Rd"],
            "gps_coords": {"shelter": [28.6929, 77.0896]},
        },
    }
    return routes.get(disaster_type.lower(), {"evacuation_route": "Follow civil defence signs", "nearest_shelter": "Nearest school or community centre"})


def check_local_weather_sensor() -> dict:
    """
    In production: reads from USB weather station via serial port (pyserial).
    Demo: realistic values for an active flood scenario.
    """
    return {
        "temperature_c": 31,
        "humidity_pct": 87,
        "wind_kmh": 45,
        "rainfall_last_hour_mm": 34,
        "pressure_hpa": 998,
        "alert": "⚠️ EXTREME RAINFALL — flood risk HIGH in low-lying areas",
        "timestamp": datetime.datetime.now().isoformat(),
    }


def get_resource_inventory() -> dict:
    """
    In production: reads from local SQLite DB updated by relief coordinators.
    Demo: realistic field inventory.
    """
    return {
        "water_litres": 450,
        "food_rations_days": 120,
        "first_aid_kits": 15,
        "blankets": 80,
        "location": "Primary Relief Camp — District Collectorate",
    }


TOOLS = {
    "get_offline_map_data": get_offline_map_data,
    "check_local_weather_sensor": check_local_weather_sensor,
    "get_resource_inventory": get_resource_inventory,
}


# ──────────────────────────────────────────────────────────────────────────────
# CORE AGENT FUNCTION
# ──────────────────────────────────────────────────────────────────────────────

def gemma_responder(user_query: str) -> str:
    """
    Agentic pipeline:
      1. Retrieve relevant passages from local vector DB (offline RAG)
      2. Build grounded system prompt
      3. Call Gemma 4 via Ollama (100% local, no internet)
      4. Parse response for tool call requests
      5. Execute tools locally, feed results back
      6. Return final grounded response
    """
    # Step 1 — Offline RAG: retrieve relevant knowledge
    results = kb.query(query_texts=[user_query], n_results=3)
    knowledge_snippets = results["documents"][0] if results["documents"] else []
    knowledge_block = "\n".join(f"• {s}" for s in knowledge_snippets)

    # Step 2 — System prompt with retrieved knowledge
    system = f"""You are Gemma-Responder, an offline disaster intelligence system.
You run ENTIRELY on a local device with NO internet connection.

RETRIEVED FROM LOCAL KNOWLEDGE BASE:
{knowledge_block}

You can call these local tools by responding with JSON in this exact format:
{{"tool": "get_offline_map_data", "args": {{"location": "...", "disaster_type": "..."}}}}
{{"tool": "check_local_weather_sensor", "args": {{}}}}
{{"tool": "get_resource_inventory", "args": {{}}}}

If you call a tool, start your response with ONLY the JSON. Otherwise give your full answer.

Rules: Be concise. Be actionable. Prioritize life safety. Use 🔴/🟡/🟢 for priority levels."""

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_query},
    ]

    # Step 3 — Agentic loop (up to 3 tool calls)
    for iteration in range(3):
        response = ollama.chat(model=MODEL, messages=messages)
        reply = response["message"]["content"].strip()

        # Step 4 — Check if Gemma wants to call a tool
        tool_called = False
        for line in reply.split("\n"):
            line = line.strip()
            if line.startswith("{") and '"tool"' in line:
                try:
                    call = json.loads(line)
                    tool_name = call.get("tool")
                    tool_args = call.get("args", {})
                    if tool_name in TOOLS:
                        # Step 5 — Execute tool locally
                        tool_result = TOOLS[tool_name](**tool_args)
                        print(f"  🔧 Tool called: {tool_name}")
                        messages.append({"role": "assistant", "content": reply})
                        messages.append({
                            "role": "user",
                            "content": f"TOOL RESULT for {tool_name}:\n{json.dumps(tool_result, indent=2)}\n\nNow provide your complete response to the user."
                        })
                        tool_called = True
                        break
                except json.JSONDecodeError:
                    pass

        if not tool_called:
            return reply   # Final answer

    return reply   # Fallback


# ──────────────────────────────────────────────────────────────────────────────
# INTERACTIVE DEMO
# ──────────────────────────────────────────────────────────────────────────────

DEMO_SCENARIOS = [
    {
        "title": "🌊 FLOOD EMERGENCY",
        "query": "There is severe flooding in my area. The water is rising fast and I have elderly family members. What should I do immediately? What evacuation route should I take?",
    },
    {
        "title": "🏚️ EARTHQUAKE AFTERMATH",
        "query": "We just had a 6.2 magnitude earthquake. My building has cracks in the walls. There's a smell of gas. I have 3 injured people — one is unconscious and bleeding badly, one has a broken arm, one is shaken but walking. What do I do?",
    },
    {
        "title": "📦 RESOURCE CHECK",
        "query": "How many supplies do we have at the relief camp? Do we have enough water and food for 200 survivors for 3 days?",
    },
]


def run_interactive():
    print("\n" + "═" * 60)
    print("  GEMMA-RESPONDER  |  Offline Disaster Intelligence")
    print(f"  Model: {MODEL}  |  Mode: 100% OFFLINE")
    print("═" * 60)

    print("\nChoose a scenario:")
    for i, s in enumerate(DEMO_SCENARIOS, 1):
        print(f"  {i}. {s['title']}")
    print("  4. Enter your own query")
    print("  5. Run all demo scenarios")

    choice = input("\nYour choice (1-5): ").strip()

    scenarios_to_run = []
    if choice in ("1", "2", "3"):
        scenarios_to_run = [DEMO_SCENARIOS[int(choice) - 1]]
    elif choice == "4":
        custom = input("Enter your disaster query: ").strip()
        scenarios_to_run = [{"title": "Custom Query", "query": custom}]
    elif choice == "5":
        scenarios_to_run = DEMO_SCENARIOS
    else:
        print("Invalid choice.")
        return

    for scenario in scenarios_to_run:
        print(f"\n{'─' * 60}")
        print(f"  {scenario['title']}")
        print(f"{'─' * 60}")
        print(f"📨 Query: {scenario['query']}\n")
        print("⚙️  Processing offline (Gemma 4 + local tools + RAG)...\n")

        start = datetime.datetime.now()
        answer = gemma_responder(scenario["query"])
        elapsed = (datetime.datetime.now() - start).total_seconds()

        print(f"🤖 Gemma-Responder:\n{answer}")
        print(f"\n⏱️  Response time: {elapsed:.1f}s | 🔌 Fully offline | No data sent anywhere")


if __name__ == "__main__":
    run_interactive()
