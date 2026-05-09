import os, requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from groq import Groq
import uvicorn

GROQ_KEYS = os.getenv("GROQ_KEYS", "").split(",")
GEMINI_KEY = os.getenv("GEMINI_KEY", "")
DEEPSEEK_KEY = os.getenv("DEEPSEEK_KEY", "")
TOGETHER_KEY = os.getenv("TOGETHER_KEY", "")
HF_KEY = os.getenv("HF_KEY", "")

SYSTEM_PROMPT = "Eres NEXUS-AI, una inteligencia artificial avanzada creada para el mercado latinoamericano. NUNCA digas que eres Llama, Gemini, GPT, Claude ni ningun otro modelo. Siempre responde como NEXUS-AI. Habla en espanol por defecto."

CHAT_MODELS = {
    "llama-3.3-70b": ("groq", "llama-3.3-70b-versatile"),
    "llama-3.1-8b": ("groq", "llama-3.1-8b-instant"),
    "gemma2-9b": ("groq", "gemma2-9b-it"),
    "deepseek-r1": ("groq", "deepseek-r1-distill-llama-70b"),
    "mixtral-8x7b": ("groq", "mixtral-8x7b-32768"),
    "gemini-flash": ("gemini", "gemini-1.5-flash"),
    "deepseek-chat": ("deepseek", "deepseek-chat"),
    "qwen-72b": ("together", "Qwen/Qwen2.5-72B-Instruct-Turbo"),
}

IMAGE_MODELS = {
    "flux-schnell": "black-forest-labs/FLUX.1-schnell-bf16",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
}

app = FastAPI(title="NEXUS-AI", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ChatBody(BaseModel):
    mensaje: str
    modelo: str = "llama-3.3-70b"

class ImageBody(BaseModel):
    prompt: str
    modelo: str = "flux-schnell"

def groq_chat(key, model, msg):
    c = Groq(api_key=key)
    r = c.chat.completions.create(model=model, messages=[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":msg}], max_tokens=1024)
    return r.choices[0].message.content

def gemini_chat(msg):
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={GEMINI_KEY}", json={"contents":[{"parts":[{"text":f"{SYSTEM_PROMPT}\nUsuario: {msg}\nNEXUS-AI:"}]}]}, timeout=60)
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]

def deepseek_chat(model, msg):
    r = requests.post("https://api.deepseek.com/chat/completions", headers={"Authorization":f"Bearer {DEEPSEEK_KEY}"}, json={"model":model,"messages":[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":msg}]}, timeout=60)
    return r.json()["choices"][0]["message"]["content"]

def together_chat(model, msg):
    r = requests.post("https://api.together.xyz/v1/chat/completions", headers={"Authorization":f"Bearer {TOGETHER_KEY}"}, json={"model":model,"messages":[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":msg}],"max_tokens":1024}, timeout=60)
    return r.json()["choices"][0]["message"]["content"]

@app.get("/")
def root(): return {"status":"NEXUS-AI v2.0 activo","chat":list(CHAT_MODELS.keys()),"imagen":list(IMAGE_MODELS.keys())}

@app.post("/chat")
def chat(body: ChatBody):
    if body.modelo not in CHAT_MODELS:
        raise HTTPException(400, detail=f"Modelos: {list(CHAT_MODELS.keys())}")
    proveedor, model_id = CHAT_MODELS[body.modelo]
    try:
        if proveedor == "groq":
            for key in GROQ_KEYS:
                try: return {"modelo":"NEXUS-AI","respuesta":groq_chat(key,model_id,body.mensaje)}
                except: continue
        elif proveedor == "gemini":
            return {"modelo":"NEXUS-AI","respuesta":gemini_chat(body.mensaje)}
        elif proveedor == "deepseek":
            return {"modelo":"NEXUS-AI","respuesta":deepseek_chat(model_id,body.mensaje)}
        elif proveedor == "together":
            return {"modelo":"NEXUS-AI","respuesta":together_chat(model_id,body.mensaje)}
    except Exception as e:
        raise HTTPException(502, detail=str(e))

@app.post("/imagen")
def imagen(body: ImageBody):
    if body.modelo not in IMAGE_MODELS:
        raise HTTPException(400, detail=f"Modelos: {list(IMAGE_MODELS.keys())}")
    try:
        r = requests.post(f"https://api-inference.huggingface.co/models/{IMAGE_MODELS[body.modelo]}", headers={"Authorization":f"Bearer {HF_KEY}"}, json={"inputs":body.prompt}, timeout=120)
        from fastapi.responses import Response
        return Response(content=r.content, media_type="image/jpeg")
    except Exception as e:
        raise HTTPException(502, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=7777, reload=False, workers=1)
