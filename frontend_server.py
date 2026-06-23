"""
frontend_server.py — Flask server that serves the frontend as a proper web application.

Run this alongside the FastAPI backend:
  Terminal 1 (backend):  cd backend && uvicorn app.main:app --reload --port 8000
  Terminal 2 (frontend): python frontend_server.py

Then open: http://localhost:5000
"""

import os
from flask import Flask, send_from_directory

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")

app = Flask(__name__, static_folder=FRONTEND_DIR)


@app.route("/")
def index():
    """Serve the main chat page."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/login")
def login():
    """Serve the login page."""
    return send_from_directory(FRONTEND_DIR, "login.html")


@app.route("/profile")
def profile():
    """Serve the profile page."""
    return send_from_directory(FRONTEND_DIR, "profile.html")


@app.route("/css/<path:filename>")
def serve_css(filename):
    return send_from_directory(os.path.join(FRONTEND_DIR, "css"), filename)


@app.route("/js/<path:filename>")
def serve_js(filename):
    response = send_from_directory(os.path.join(FRONTEND_DIR, "js"), filename)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


if __name__ == "__main__":
    print("=" * 50)
    print("  InsightBot — Frontend Server")
    print("  Running at: http://localhost:5000")
    print("  Login page:  http://localhost:5000/login")
    print("  Make sure FastAPI backend is at: http://localhost:8000")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=True)
