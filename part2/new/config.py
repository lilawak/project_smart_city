"""
Part 2 settings shared by client.py (laptop) and server.py (VM).
Every value can be overridden with an environment variable.
"""
import os

# Azure VM: used for the TCP connection and for scp
SSH_HOST = os.getenv("VM_HOST", "9.160.33.52")
SSH_USER = os.getenv("VM_USER", "student")
SSH_KEY = os.getenv("VM_SSH_KEY", r"C:\Users\YASSINE.DESKTOP-6I3STBG\Desktop\yassine.pem")

# Results folder on the VM, relative to the user's home (the server writes there, scp reads there)
REMOTE_DIR = os.getenv("VM_RESULTS_DIR", "results").removeprefix("~/").rstrip("/")

# Local destination: <LOCAL_DIR>/<run_id>/
LOCAL_DIR = os.getenv("LOCAL_RESULTS_DIR", "results_client")

# VM price per hour for the cost section (empty = section skipped)
PRICE_PER_HOUR = float(os.getenv("VM_PRICE_PER_HOUR") or 0) or None
