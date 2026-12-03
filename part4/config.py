"""Configuration de la partie 4 (Azure AI Vision). Les secrets restent dans des variables d'environnement."""
import os

VM_HOST = os.getenv("VM_HOST", "9.160.33.52")
VM_PORT = int(os.getenv("VM_PORT", "5000"))
VM_USER = os.getenv("VM_USER", "student")
SSH_KEY = os.getenv("SSH_KEY", r"C:\Users\YASSINE.DESKTOP-6I3STBG\Desktop\yassine.pem")

PRICE_PER_HOUR = float(os.getenv("PRICE_PER_HOUR", "0.10"))   # VM
# Prix estimé d'un appel Azure AI Vision (Tags + People = 2 transactions) : À VÉRIFIER sur la page Pricing d'Azure
AI_PRICE_PER_CALL = float(os.getenv("AI_PRICE_PER_CALL", "0.002"))

AZURE_VISION_ENDPOINT = os.getenv("AZURE_VISION_ENDPOINT", "")   # jamais en dur dans le code
AZURE_VISION_KEY = os.getenv("AZURE_VISION_KEY", "")

REMOTE_DIR = "part4_results"
INTERVAL = 5.0