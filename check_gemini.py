"""Quick check that your Gemini key works and which models you can use."""
import os
from google import genai

key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
print("key set:", bool(key))
client = genai.Client(api_key=key)
names = [m.name.replace("models/", "") for m in client.models.list()
         if "generateContent" in (m.supported_actions or [])]
print("models you can use:", [n for n in names if "flash" in n][:15])
model = os.environ.get("ES_GEMINI_MODEL", "gemini-4-hydrogen")
try:
    print(f"test with {model}:", client.models.generate_content(model=model, contents="Say OK").text)
except Exception as e:
    print(f"FAILED with {model}:", e)
