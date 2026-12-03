"""
Configuration de la partie 3. Chaque valeur peut être remplacée par une
variable d'environnement du même nom (ex. PowerShell : $env:VM_HOST="1.2.3.4").
"""
import os

VM_HOST = os.getenv("VM_HOST", "9.160.33.52")          # IP publique de la VM
VM_PORT = int(os.getenv("VM_PORT", "5000"))
VM_USER = os.getenv("VM_USER", "student")
SSH_KEY = os.getenv("SSH_KEY", r"C:\Users\YASSINE.DESKTOP-6I3STBG\Desktop\yassine.pem")

# Prix horaire de la VM (D2s v4) : à vérifier dans le portail Azure pour ta région
PRICE_PER_HOUR = float(os.getenv("PRICE_PER_HOUR", "0.10"))

REMOTE_DIR = "part3_results"     # dossier des résultats sur la VM (dans ~)
INTERVAL = 5.0                   # 1 image toutes les 5 s par caméra
