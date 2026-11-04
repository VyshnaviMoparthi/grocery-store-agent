"""Shared Gemini client (chat + embeddings)."""
from google import genai

from .config import GEMINI_API_KEY

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
