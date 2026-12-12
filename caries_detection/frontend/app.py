from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import torch
import torch.nn.functional as F
from PIL import Image
import io
import os

import config
from model import MobileNetV2
from torchvision import transforms

# ─── App Init ─────────────────────────────────────────
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Serve Frontend Static Files ──────────────────────
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

# ─── Device ───────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Load Model ───────────────────────────────────────
model = MobileNetV2(
    num_classes=config.NUM_CLASSES,
    width_mult=config.WIDTH_MULT,
    dropout=0.0,
).to(device)

checkpoint = torch.load(config.BEST_MODEL, map_location=device)
state = checkpoint.get("model_state", checkpoint)
model.load_state_dict(state)
model.eval()

print("✅ Model loaded successfully")

# ─── Image Transform ──────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# ─── Routes ───────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/metrics")
def metrics():
    return {
        "model": "MobileNetV2",
        "status": "ready"
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        img_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_tensor)
            probs = F.softmax(logits, dim=1)

        healthy_prob = probs[0][0].item()
        caries_prob = probs[0][1].item()

        if caries_prob > 0.5:
            prediction = "Caries"
            confidence = caries_prob
        else:
            prediction = "No Caries"
            confidence = healthy_prob

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        return {"error": str(e)}