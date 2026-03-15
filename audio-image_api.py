import io
import os
import tempfile
from typing import Optional

import librosa
import nltk
import numpy as np
import soundfile as sf
import torch
from diffusers import KandinskyPipeline, KandinskyPriorPipeline
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

logger.add("audio-image_api.log", rotation="500 MB", level="INFO")

nltk.download("vader_lexicon")

app = FastAPI()

# load model and tokenizer audio
# Anglais seulement avec facebook/wav2vec2-base-960h
# Multi lingue avec  facebook/wav2vec2-large-xlsr-53
# stt_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
# stt_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")
stt_processor = Wav2Vec2Processor.from_pretrained(
    "facebook/wav2vec2-large-xlsr-53-french"
)
stt_model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-large-xlsr-53-french")

""" en fait Wav2Vec2 n'accepte que du 16 KHz"""
SAMPLE_RATE = 16000
"""Si GPU sur le poste on l'utilise sinon cpu de la machine"""
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# class Texte(BaseModel):
#    texte: str


@app.get("/")
def root():
    return {"message": "root API"}


# -------------------------------------------
# Endpoint 1: transcription audio vers texte FR
# --------------------------------------------
def transcript(audio_bytes: bytes) -> str:
    """
    Runs Wav2Vec2 inference on raw audio bytes and returns transcribed text.
    ATTENTION: Wav2Vec2 attend du 16 kHz mono. On convertit si besoin.
    """
    # Lecture des bytes (essaye d'abord soundfile; fallback librosa si problème)
    try:
        audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
    except Exception:
        # Certains formats (webm/m4a) ne passent pas via soundfile -> on écrit un fichier tmp
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        audio_array, sample_rate = librosa.load(tmp_path, sr=None, mono=False)
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    # Convertir en mono si stéréo
    if isinstance(audio_array, np.ndarray) and audio_array.ndim > 1:
        audio_array = np.mean(audio_array, axis=1)

    # Resample si nécessaire → 16 kHz
    if sample_rate != SAMPLE_RATE:
        audio_array = librosa.resample(
            y=audio_array.astype(np.float32),
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE,
        )

    # Normalisation (optionnel mais souvent utile)
    if np.max(np.abs(audio_array)) > 0:
        audio_array = audio_array / np.max(np.abs(audio_array))

    # Préparer les inputs pour Wav2Vec2
    inputs = stt_processor(
        audio_array,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    input_values = inputs.input_values.to(DEVICE)

    # Inférence
    with torch.no_grad():
        logits = stt_model(input_values).logits

    predicted_ids = torch.argmax(logits, dim=-1)

    # Décodage
    transcription = stt_processor.batch_decode(predicted_ids)[0]
    return transcription.lower().strip()


@app.post("/analyse_speech-to-text/")
async def analyse_speech_to_t(file: UploadFile = File(...)):
    """
    Reçoit un fichier audio (form-data 'file') et retourne la transcription JSON {"text": "..."}.
    """
    logger.info(f"Analyse de l'audio: {UploadFile}")
    logger.info(f"Type de fichier: {type(UploadFile)}")
    try:
        audio_bytes = await file.read()

        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Fichier audio vide.")

        text = transcript(audio_bytes)
        logger.info(f"Résultats de la conversion: {text}")
        if not text:
            text = ""

        return JSONResponse({"text": text})

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=415, detail=f"Impossible de décoder/transcrire l'audio: {e}"
        )


# -------------------------------------------
# Endpoint 2: generation image depuis texte FR
# --------------------------------------------
class ImageRequest(BaseModel):
    prompt_en_francais: str


def _pick_device_and_dtype(prefer_bf16_on_cpu: bool = False):
    """
    Retourne (device, dtype, use_amp) adaptés au backend dispo.
    - Sur CPU: float32 (ou bfloat16 si explicitement souhaité et ops compatibles)
    - Sur CUDA: float16 + autocast
    - Sur MPS: float32 (autocast partiel possible mais on reste prudent)
    """
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16, True
    # MPS (Apple Silicon)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return (
            torch.device("mps"),
            torch.float32,
            True,
        )  # reste en FP32 pour la stabilité
    # CPU
    if prefer_bf16_on_cpu and hasattr(torch, "bfloat16"):
        # Attention: toutes les ops ne supportent pas bfloat16 sur CPU.
        return torch.device("cpu"), torch.bfloat16, False
    return torch.device("cpu"), torch.float32, False


def generate_image_from_french2(
    prompt_fr: str,
    output_path: str = "result.png",
    negative_prompt: Optional[str] = "low quality, bad quality",
    height: int = 100,
    width: int = 100,
    prior_repo: str = "kandinsky-community/kandinsky-2-1-prior",
    decoder_repo: str = "kandinsky-community/kandinsky-2-1",
    num_inference_steps: int = 40,  # plus il y a d'étapes, meilleurs les résultats, mais plus lent
    guidance_scale: float = 3.5,  # importance accordée au prompt (ajuste selon ton goût)
) -> bytes:
    logger.info(f"fonction generate_image, prompt reçu: {prompt_fr}")
    """
    Génère une image à partir d'un prompt FR avec Kandinsky 2.1 et renvoie des bytes PNG.
    - CUDA : float16 + autocast
    - CPU/MPS : float32 (jamais float16 CPU)
    """
    device, dtype, use_amp = _pick_device_and_dtype(prefer_bf16_on_cpu=False)

    # Charger les pipelines avec un dtype compatible
    prior_pipeline = KandinskyPriorPipeline.from_pretrained(
        prior_repo, torch_dtype=dtype
    ).to(device)

    decoder_pipeline = KandinskyPipeline.from_pretrained(
        decoder_repo, torch_dtype=dtype
    ).to(device)

    # (optionnel) réduction RAM GPU
    try:
        decoder_pipeline.enable_attention_slicing()
    except Exception:
        pass

    prompt = prompt_fr
    prior_guidance = 1.0  # conforme à ta logique

    # --- 1) Génération des embeddings (prior) ---
    if use_amp and device.type == "cuda":
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=torch.float16),
        ):
            image_embeds, negative_image_embeds = prior_pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                guidance_scale=prior_guidance,
            ).to_tuple()
    else:
        with torch.inference_mode():
            image_embeds, negative_image_embeds = prior_pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                guidance_scale=prior_guidance,
            ).to_tuple()

    # --- 2) Décodage (decoder) ---
    if use_amp and device.type == "cuda":
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=torch.float16),
        ):
            out = decoder_pipeline(
                prompt=prompt,
                image_embeds=image_embeds,
                negative_prompt=negative_prompt,
                negative_image_embeds=negative_image_embeds,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            )
    else:
        with torch.inference_mode():
            out = decoder_pipeline(
                prompt=prompt,
                image_embeds=image_embeds,
                negative_prompt=negative_prompt,
                negative_image_embeds=negative_image_embeds,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
            )

    image = out.images[0]  # PIL.Image

    # Sauvegarde disque (si souhaitée)
    try:
        image.save(output_path)
    except Exception:
        pass

    # Retour en bytes PNG (pour StreamingResponse)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


@app.post("/generate_image")
async def generate_image(req: ImageRequest):
    """
    Reçoit {prompt_en_francais} au format JSON et retourne une image PNG (stream binaire).
    """
    try:
        prompt = (req.prompt_en_francais or "").strip()
        logger.info(f"terminaison API, réception du prompt à convertir: {prompt!r}")

        if not prompt:
            raise HTTPException(
                status_code=400, detail="Champ 'prompt_en_francais' manquant ou vide."
            )

        image_bytes = generate_image_from_french2(prompt)

        return StreamingResponse(
            io.BytesIO(image_bytes),
            media_type="image/png",
            headers={"Content-Disposition": "inline; filename=generated.png"},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Erreur pendant la génération d'image")
        raise HTTPException(status_code=500, detail=f"Erreur génération d'image: {e}")
