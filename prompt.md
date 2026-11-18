Act as an Expert Multimodal Robotics and AI Systems Engineer. I am developing an autonomous quadruped robot project named "Duckmini". 

I need a complete, modular, and production-ready Python codebase and directory structure for VS Code that integrates three core pillars:
1. Reinforcement Learning Locomotion (MuJoCo simulation engine + Gymnasium environment + Stable-Baselines3 PPO policy for walking forward, backward, and turning).
2. Multimodal Vision & Reasoning (Integration with the Google Gemini API to process live camera frames/images for environmental awareness and obstacle detection).
3. Voice Command Interface & Agentic Control Loop (Listening to voice commands, transcribing them, combining them with visual context via Gemini to reason about the next move, and mapping the output to locomotion control policies).

Please provide:
1. A clean, modular project directory structure (e.g., separating simulation, vision, audio/voice, agent reasoning, and the main execution entry point).
2. A custom Gymnasium environment class for Duckmini with a properly shaped reward function for walking behaviors.
3. A multimodal reasoning agent script that captures a camera frame, takes a text/voice command, queries the Gemini API for structured reasoning/JSON actions (e.g., {"command": "walk_forward", "reason": "Path is clear"}), and safety-checks the output.
4. A main integration loop (`main.py` or `run_robot.py`) that ties the voice/vision LLM decision-maker with the MuJoCo/SB3 control execution.
5. A `requirements.txt` file and clear step-by-step instructions on setting up and running this environment within a Python virtual environment (.venv) on Windows inside VS Code.


Act as a Full-Stack AI and Robotics Systems Engineer. I want to build and structure the complete production-ready codebase for my project "Duckmini" using the following architecture:
- Backend: Python + FastAPI, configured to run on Hugging Face Spaces (listening on port 7860, with proper CORS middleware).
- Frontend: React / Vite responsive landing page with a futuristic dark obsidian & neon-red AI aesthetic (glassmorphism cards, clean glowing accents), ready for Vercel deployment.
- Core AI/Robotics Logic: MuJoCo simulation loop, Stable-Baselines3 PPO policy execution, Gemini API multimodal vision reasoning (with frame compression to avoid timeouts), and voice command handling using `sounddevice` and Python's `wave` module (avoiding PyAudio/C++ build errors).

Please generate:
1. Directory structure separating `backend/` (FastAPI, agent logic, vision/audio handlers, simulation interface) and `frontend/` (React/Vite app).
2. The core FastAPI `main.py` file configured for Hugging Face (port 7860) with endpoints for running simulation steps, handling voice commands, and processing camera frames via Gemini.
3. A `requirements.txt` containing only lightweight dependencies (fastapi, uvicorn, mujoco, gymnasium, stable-baselines3, google-generativeai, sounddevice, numpy, opencv-python-headless, pydantic).
4. The frontend React files or Tailwind CSS styling instructions matching the high-end dark neon-red AI platform aesthetic.
5. Clear instructions on how to structure the repository for deploying the backend to Hugging Face and the frontend to Vercel.