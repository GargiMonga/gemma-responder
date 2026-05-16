# 🛡️ Gemma-Responder
### Offline Disaster Intelligence System powered by Gemma 4

> *When the internet goes down, the stakes go up.*

Gemma-Responder is a **fully offline** disaster intelligence system that runs Gemma 4 E4B locally on a laptop — providing life-saving guidance, multimodal triage, evacuation routing, and resource coordination **with zero internet dependency**.

---

## 🎯 The Problem

During disasters — floods, earthquakes, landslides — **internet and mobile networks fail first**. This is precisely when communities need AI the most: to triage injuries, find evacuation routes, coordinate supplies, and make critical decisions under pressure.

Cloud AI becomes useless the moment the disaster strikes.

## 💡 The Solution

Gemma-Responder runs **entirely on local hardware** using Gemma 4's E2B/E4B variants. A responder with a laptop can deploy this in a disaster zone and have:

- 🗣️ **Natural language disaster Q&A** grounded in local knowledge
- 📷 **Multimodal triage** — analyze structural damage or medical injuries from photos
- 🗺️ **Offline map queries** — evacuation routes from pre-downloaded OSM data
- 📡 **Local sensor integration** — weather station data for flood/storm warnings
- 📦 **Supply tracking** — real-time inventory from local SQLite
- 🧠 **Offline RAG** — answers grounded in a local vector knowledge base

**No data ever leaves the device. No API key. No cloud. No internet.**

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    GEMMA-RESPONDER                           │
│                  (100% local device)                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐    ┌─────────────────────────────────┐   │
│  │   Frontend   │    │         FastAPI Backend           │   │
│  │  (HTML/JS)   │◄──►│         (Python / local)          │   │
│  └──────────────┘    └────────────┬────────────────────┘   │
│                                   │                          │
│          ┌────────────────────────┤                          │
│          │                        │                          │
│   ┌──────▼──────┐    ┌───────────▼──────────┐              │
│   │  Ollama API  │    │    ChromaDB (local)   │              │
│   │  (local)     │    │    Offline RAG        │              │
│   └──────┬──────┘    └──────────────────────┘              │
│          │                                                    │
│   ┌──────▼──────────────────────────┐                       │
│   │      Gemma 4 E4B                │                       │
│   │  (4-bit quantised, ~2.5GB RAM)  │                       │
│   │  • Native function calling      │                       │
│   │  • Multimodal (text + image)    │                       │
│   └─────────────────────────────────┘                       │
│                                                              │
│   ┌─────────────────────────────────┐                       │
│   │       Local Tool Registry        │                       │
│   │  • get_offline_map_data()        │                       │
│   │    → SQLite + OSM data           │                       │
│   │  • check_local_weather_sensor()  │                       │
│   │    → USB weather station         │                       │
│   │  • get_resource_inventory()      │                       │
│   │    → Local SQLite DB             │                       │
│   └─────────────────────────────────┘                       │
└─────────────────────────────────────────────────────────────┘
```

---

## ⚡ Why Gemma 4 E4B?

| Feature | Why It Matters |
|---|---|
| **4B parameters** | Runs on 8GB RAM laptops — standard field hardware |
| **4-bit quantisation (Q4_K_M)** | ~2.5GB VRAM usage — runs on integrated graphics |
| **Native function calling** | Model invokes local tools directly, no prompt hacks |
| **Multimodal (vision)** | Analyze injury/damage photos without cloud APIs |
| **Ollama integration** | One-command deployment on any OS |

---

## 🚀 Quick Start

### Prerequisites

| Tool | Purpose | Install |
|---|---|---|
| [Ollama](https://ollama.com) | Local LLM runtime | Download from ollama.com |
| Python 3.10+ | Backend server | python.org |

### Step 1 — Install Ollama and pull Gemma 4

```bash
# Download Ollama from https://ollama.com/download
# Then pull the model (one-time, ~2.5GB download):
ollama pull gemma3:4b

# Optional: build the custom Gemma-Responder variant with baked-in system prompt
ollama create gemma-responder -f Modelfile
```

### Step 2 — Install Python dependencies

```bash
pip install -r requirements.txt
```

> **Note on sentence-transformers**: The first run will download the embedding model (~90MB). After that, everything runs offline permanently.

### Step 3 — Run the server

```bash
python app.py
```

Open **http://localhost:8000** in your browser.

### Alternative: Run the standalone CLI demo

```bash
python gemma_responder_demo.py
```

No browser needed — great for testing in the field on minimal hardware.

---

## 🧪 Testing the Key Features

### 1. Offline RAG (Grounded Answers)

Ask: *"What should I do if I smell gas after an earthquake?"*

The system retrieves relevant passages from the local ChromaDB before answering, ensuring responses are grounded in vetted disaster-response protocols — not hallucinated.

### 2. Offline Function Calling (Map + Weather + Inventory)

Ask: *"There's flooding. What's the evacuation route and nearest shelter?"*

Gemma 4 will call `get_offline_map_data()` locally and integrate the results into its response. Watch the event log in the right panel.

### 3. Multimodal Triage

Click the 📷 button and attach a photo of:
- Structural damage (cracked walls, collapsed beams)
- An injury

Gemma 4 will apply START triage methodology and give priority guidance.

### 4. Multi-casualty Triage

Ask: *"I have 15 injured: 3 severe bleeding, 2 unconscious, 4 broken bones, 5 cuts. I only have 2 first-aid kits. How do I prioritize?"*

---

## 📁 Repository Structure

```
gemma-responder/
├── app.py                    # FastAPI backend — main server
├── gemma_responder_demo.py   # Standalone CLI demo (no server needed)
├── Modelfile                 # Ollama custom model configuration
├── requirements.txt          # Python dependencies
├── inventory.json            # Local supply inventory (editable)
├── frontend/
│   └── index.html            # Single-file web UI (emergency ops dashboard)
├── chroma_db/                # Created on first run — local vector DB
└── README.md
```

---

## 🔧 Key Technical Decisions

### Why Ollama over direct model loading?
Ollama provides a standardised local inference API with automatic GPU acceleration detection, 4-bit quantisation (Q4_K_M), and cross-platform support. A relief worker can install and run Gemma 4 in under 5 minutes.

### Why ChromaDB for RAG?
ChromaDB with `sentence-transformers` runs 100% offline after initial setup. The `all-MiniLM-L6-v2` embedding model (~90MB) is tiny and fast (~10ms per query), making it viable on CPU-only hardware.

### Why 4-bit quantisation?
Gemma 4 E4B at full precision requires ~16GB VRAM. At Q4_K_M quantisation, it requires ~2.5GB — enabling deployment on standard 8GB RAM laptops with integrated graphics that are common in field operations.

### Why local tools over prompt-only?
Pure LLM responses can hallucinate evacuation routes or supply counts. Local function calling allows Gemma 4 to query real data sources (offline maps, weather sensors, inventory DBs) and integrate verified data into its responses.

---

## 🌍 Real-World Deployment

In a production deployment:
- **Offline maps**: Pre-downloaded OSM data via `osmconvert` stored in SQLite, queried with `spatialite`
- **Weather sensor**: USB Davis Vantage Pro weather station, read via `pyserial`
- **Inventory**: SQLite DB synced via local WiFi mesh between relief coordinators' devices
- **Model delivery**: Gemma 4 weights distributed on USB drives before disaster strikes
- **Hardware target**: Any laptop from 2018+, Raspberry Pi 5 (E2B), or Android phone via Termux

---

## 🏆 Competition Track

**Primary: Global Resilience** — Offline, edge-based disaster response

**Special Technology: Ollama** — Local deployment via Ollama with custom Modelfile

---

## 📄 License

MIT License — use freely, deploy widely, save lives.
