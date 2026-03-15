Pour le speech-to-text, français, usage du Pretrained Wav2Vec2ForCTC :: facebook/wav2vec2-large-xlsr-53-french)

Pour la generation d'image utilisation de Kandinsky 2.1 (2.2 et 3 trop "lourd" en local): image en 100x100 avec un nombre d'iterations  limité  en dur pour accélerer la génération

lancement de l'api:
uv run uvicorn audio-image_api:app --reload --port 9000

Lancement du web:
uv run streamlit run audio-image__streamlit.py
