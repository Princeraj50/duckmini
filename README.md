# Duckmini

Duckmini pairs a two-legged MuJoCo simulation with a React control panel. Movement buttons and browser voice commands directly drive the robot inside a bounded 3D room; they do not depend on Gemini or webcam access. The webcam preview and the Gemini-assisted photo endpoint remain optional. This project does not control physical hardware.

## Project structure

```text
backend/
  main.py                 FastAPI endpoints, CORS, request validation
  requirements.txt        Render backend dependencies
frontend/
  api/[...path].js        Vercel server-side API proxy
  src/App.jsx             React landing page and browser controls
  src/main.jsx            React entry point
  package.json            Vite scripts and dependencies
  vite.config.js          Local API proxy
  vercel.json             Vercel build configuration
duckmini/
  agent/                  Command validation and action mapping
  simulation/             MuJoCo humanoid environment and PPO training
  vision/                 Gemini, camera, and compositor
  voice/                  sounddevice/wave microphone capture
Dockerfile                Render backend container
render.yaml               Render Blueprint configuration
```

The backend uses Google's current `google-genai` SDK because the existing vision implementation calls `google.genai`; `google-generativeai` is a different, legacy SDK and is not API-compatible.

## Run locally

Use two CMD terminals from the project root. In the backend terminal, activate `PythonEnv` and start FastAPI. Local development defaults to the `local-dev-token` API token and allows the two Vite origins below; no environment-variable commands are required:

```cmd
C:\PythonEnv\Scripts\activate
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 7860
```

In the second terminal, start Vite; its development proxy uses the same default token:

```cmd
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal (normally `http://127.0.0.1:5173`) and choose a movement or voice command. Commands move the robot directly in the virtual room; the webcam is an optional local preview. The Gemini key is read by Python from the root `.env` file only for the optional photo-reasoning endpoint; never place it in a `VITE_` variable or commit it. The key previously shared in chat should be revoked and replaced.

Run the backend API and rendering tests from the project root:

```cmd
python -m unittest discover -s tests
```

### API overview

- `GET /health` and `GET /api/status` — health and simulation status.
- `POST /api/room/command` and `GET /api/room/frame` — direct command-to-motion control and rendered frames from the bounded 3D MuJoCo room.
- `POST /api/command` — optional Gemini-assisted decision from a captured camera image.
- `POST /api/voice` — reason over a browser-recognized transcript and the attached fresh frame.
- `POST /api/voice/transcribe` — optionally record/transcribe from a microphone connected to the Python host using `sounddevice`, `wave`, and SpeechRecognition.
- `POST /api/simulation/step` and `GET /api/frame` — advance the kinematic MuJoCo simulation and return a JPEG composite.

The browser uses the Web Speech API for its own microphone and maps simple movement phrases locally. The server-side `sounddevice` endpoint is useful only when the Python host has an audio input; a hosted Space normally has no microphone device.

### PPO policy

The simulation runs safely with a deterministic command-to-action fallback when no policy is configured. To execute a compatible Stable-Baselines3 PPO policy, train the biped policy and set `DUCKMINI_PPO_PATH` to its checkpoint. The backend checks that the checkpoint observation and action shapes match `DuckMiniEnv` before loading it. The old `models/duckmini_ppo.zip` is not assumed to be compatible.

## Deploy the backend to Render

1. Push this repository to GitHub and create a Render **Web Service** from it, or use the included `render.yaml` Blueprint.
2. Select the Docker runtime; Render builds the root `Dockerfile` and supplies the listening port through `PORT`.
3. Configure `CORS_ALLOW_ORIGINS` with the exact Vercel production origin, such as `https://your-project.vercel.app`. Add any custom domain as another comma-separated origin.
4. Render generates `DUCKMINI_API_TOKEN` through the Blueprint. Copy that value from the Render environment settings into Vercel's server-side `DUCKMINI_API_TOKEN`.
5. Add `GEMINI_API_KEY` in Render only if Gemini-assisted camera requests are needed. `DUCKMINI_PPO_PATH` is optional.

The backend refuses to start on Render if `DUCKMINI_API_TOKEN` or `CORS_ALLOW_ORIGINS` is missing. Do not commit `.env` or put the token in a `VITE_` variable.

## Deploy the frontend to Vercel

1. Import the GitHub repository in Vercel and set **Root Directory** to `frontend`.
2. Vercel detects Vite and builds `dist/` using `npm run build`.
3. Configure these Vercel server-side environment variables (not `VITE_` variables):
   - `DUCKMINI_API_URL=https://your-render-service.onrender.com`
   - `DUCKMINI_API_TOKEN` — the same token configured in Render.
4. Add the exact Vercel production URL and any custom domain to Render's `CORS_ALLOW_ORIGINS`.

`frontend/api/[...path].js` proxies browser requests to Render and attaches the token on the server, so the token and Gemini key are not bundled into React. Configure the Vercel function duration to accommodate Gemini inference; the API currently allows a 60-second Gemini request. Vercel plan limits may require a shorter inference timeout or a higher-duration plan.

## Standalone MuJoCo preview

For an offline humanoid gait preview without Gemini or a camera:

```cmd
python main.py --demo-walk
```

For a one-shot camera decision and composite recording:

```cmd
python main.py --command walk_forward --camera-index 0 --show-vision --simulation-steps 500 --record-video
```

The visual gait is kinematic rather than an actuated, contact-driven walking simulation, while the free-joint balls use MuJoCo contact and floor physics. The red ball sits in the forward lane and rolls when the robot's leg hits it; blue and yellow balls are offset as distractors. The elevated room camera tracks the robot above the low perimeter walls, and turns use alternating knee flexion with visible metallic knee hinges. The browser's default view is the actual MuJoCo room render; the optional camera preview does not replace the room or influence movement.

## Next-session handoff

- The default browser controls send commands directly to `POST /api/room/command`; frames come from `GET /api/room/frame`. This path bypasses Gemini and does not require the webcam.
- The humanoid gait and root motion are still kinematic. MuJoCo advances contact physics for the free-joint balls while preserving the commanded robot pose, so walking into the red ball rolls it. Blue and yellow are side-lane distractors. There is no separate kick command or learned kicking policy yet.
- The red ball starts at `(1.1, 0, 0.18)`; blue and yellow start at `(1.9, 0.8, 0.18)` and `(1.9, -0.8, 0.18)`. One 50-frame forward command is enough to contact and move the red ball from the initial pose.
- The in-room camera uses an elevated tracking view (`distance=5.4`, `azimuth=135`, `elevation=-40`); low perimeter walls and knee hinges are intentional for visibility.
- Last verified on 2026-11-14: all 6 Python tests pass with `python -B -m unittest discover -s tests -v`; `npm run build` succeeds. The contact test checks that a forward walk moves the red ball while the blue ball stays in place.
- Start FastAPI on `127.0.0.1:7860` and Vite on `127.0.0.1:5173` using the local-run instructions above. The Vite development proxy supplies the API token server-side; do not move it into a `VITE_` variable.

