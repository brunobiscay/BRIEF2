# Fonction pour ajouter une citation
import time

import requests
import streamlit as st
from loguru import logger

logger.add("audio-image_streamlit.log", rotation="500 MB", level="INFO")

API_URL = "http://127.0.0.1:9000"


def add_citation(citation, url_api):
    try:
        response = requests.post(
            f"{url_api}/analyse_sentiment/", json={"texte": citation}
        )
        response.raise_for_status()
        logger.info(response)
        # p = response.content

    except requests.exceptions.RequestException as e:
        st.error(f"Erreur de connexion à l'API : {e}")
        logger.error(f"Erreur de connexion à l'API : {e}")

        raise SystemExit(e) from None
    except Exception as e:
        st.error(f"Une erreur est survenue: {e}")
        logger.error(f"Une erreur est survenue: {e}")

    return response.json()


def speech_to_text_api(url_api, audiofile_wav):
    try:
        response = requests.post(f"{url_api}/analyse_speech-to-text/", audiofile_wav)
        response.raise_for_status()
        logger.info(response)

    except requests.exceptions.RequestException as e:
        st.error(f"Erreur de connexion à l'API : {e}")
        logger.error(f"Erreur de connexion à l'API : {e}")

        raise SystemExit(e) from None
    except Exception as e:
        st.error(f"Une erreur est survenue: {e}")
        logger.error(f"Une erreur est survenue: {e}")

    return response.json()


st.title("🎤 Audio → Texte → Image")
# st.header("This is the header")
# st.markdown("This is the markdown")
# st.subheader("This is the subheader")
# st.caption("This is the caption")
# st.code("x = 2021")
# st.latex(r""" a+a r^1+a r^2+a r^3 """)
# st.number_input("Pick a number", 0, 10)
# st.text_input("Email address")
# st.date_input("Traveling date")
# st.time_input("School time")
# st.text_area("Description")
# st.file_uploader("Upload a photo")
# st.color_picker("Choose your favorite color")

# st.header("audio,image")


# --- 1. ENREGISTREMENT AUDIO ---
st.subheader("1️⃣ Enregistre un audio (max 30 secondes)")

audio_value = st.audio_input(
    "Appuie pour enregistrer en français (30 sec max)", sample_rate=16000
)

if audio_value:
    st.success("Audio enregistré !")
    st.audio(audio_value, format="audio/wav")


# Variable de session pour stocker le texte transcrit
if "transcript" not in st.session_state:
    st.session_state.transcript = ""


# --- 2. BOUTON POUR CONVERTIR EN TEXTE ---
if audio_value:
    try:
        progress = st.progress(0)
        for i in range(30):
            time.sleep(0.02)
            progress.progress(min(100, (i + 1) * 3))

        files = {
            "file": (
                audio_value.name or "audio.wav",
                audio_value.getvalue(),
                audio_value.type or "audio/wav",
            )
        }
        resp = requests.post(
            f"{API_URL}/analyse_speech-to-text", files=files, timeout=120
        )

        progress.progress(100)

        if resp.status_code == 200:
            st.session_state.transcript = resp.json().get("text", "")
            if not st.session_state.transcript:
                st.info("Transcription vide.")
            else:
                st.success("Transcription terminée ✔️")
        else:
            st.error(f"Erreur transcription: {resp.status_code} - {resp.text}")

    except Exception as e:
        st.error(f"Exception transcription: {e}")


# --- 3. ZONE TEXTE MODIFIABLE ---
if st.session_state.transcript:
    st.subheader("2️⃣ Texte obtenu (modifiable)")
    edited_text = st.text_area("Texte :", value=st.session_state.transcript, height=100)
    st.session_state.transcript = edited_text

# --- 4. BOUTON POUR CONVERTIR EN IMAGE ---
if st.session_state.transcript:
    st.subheader("3️⃣ Génération d'image à partir du texte précédent (PNG 100x100)")

    if st.button("🖼️ Génération, patience"):
        try:
            progress = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress.progress(i + 1)

            payload = {
                "prompt_en_francais": st.session_state.transcript,
                # "width": 300,
                # "height": 200,
            }

            resp = requests.post(f"{API_URL}/generate_image", json=payload, timeout=360)
            logger.info(f"POST /generate_image payload = {payload}")

            progress.progress(100)

            if resp.status_code == 200:
                st.image(resp.content, caption="Image générée")
                st.success("Image générée ✔️")
            else:
                st.error(f"Erreur génération image: {resp.status_code} - {resp.text}")

        except Exception as e:
            st.error(f"Exception génération image: {e}")
