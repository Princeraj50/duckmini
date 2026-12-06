# Duckmini

Duckmini provides a React control panel for a fixed MuJoCo virtual room. Users can command the simulated robot with movement buttons or browser speech recognition, and adjust ball-ground friction. The deployed frontend and FastAPI backend use only this room: there is no webcam option, camera input, Gemini endpoint, or physical robot control.

## Project structure

```text
backend/
  main.py                 Room-only FastAPI API, CORS, and request validation
  requirements.txt        Render backend dependencies
frontend/
  api/[...path].js        Vercel server-side API proxy
  src/App.jsx             React landing page and room controls
  src/main.jsx            React entry point
  package.json            Vite scripts and dependencies
  vite.config.js          Local API proxy
  vercel.json             Vercel build configuration
duckmini/
  simulation/             MuJoCo humanoid environment and room physics
  web_server.py           Lazy room controller and persistent renderer
Dockerfile                Render backend container
render.yaml               Render Blueprint configuration
```

## Run locally

Use two terminals from the project root. In the backend terminal, activate the Python environment and start FastAPI. Local development defaults to the `local-dev-token` API token:

```cmd
C:\PythonEnv\Scripts\activate
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 7860
```

In the second terminal, start Vite; its development proxy supplies the same default token:

```cmd
cd frontend
npm install
npm run dev
```

Open the Vite URL (normally `http://127.0.0.1:5173`) and use the room controls. Browser voice recognition maps supported phrases to those same movement commands.

Run backend tests from the project root:

```cmd
python -m unittest discover -s tests
```

## API

- `GET /health` — public liveness check.
- `GET /api/status` — room status without initializing MuJoCo.
- `POST /api/room/command` — execute the first portion of a validated movement command and return its room image plus remaining steps.
- `POST /api/room/reset` — stop motion and restore the robot and room objects to their default positions.
- `GET /api/room/frame` — advance the command and return the next rendered keyframe.
- `POST /api/room/physics` — set the ball-ground friction coefficient.

The room API requires a bearer token and an allowed browser origin. Generated OpenAPI and documentation endpoints are disabled to keep startup and memory use low on Render's free instance.

## Deploy the backend to Render

1. Create a Render Web Service from this repository or use the included Blueprint.
2. Select the Docker runtime; Render builds the root `Dockerfile` and supplies the listening port through `PORT`.
3. Configure `CORS_ALLOW_ORIGINS` with the exact Vercel production origin, such as `https://duckmini.vercel.app`. Add custom domains as comma-separated origins.
4. Render generates `DUCKMINI_API_TOKEN` through the Blueprint. Copy it to the Vercel environment as a server-side variable.

The backend requires `DUCKMINI_API_TOKEN` and `CORS_ALLOW_ORIGINS` on Render. Do not commit credentials or expose the token through a `VITE_` variable.

The MuJoCo model and 320x240 renderer are initialized only when the room is first requested. The renderer is reused for subsequent frames.

## Deploy the frontend to Vercel

1. Import the GitHub repository and set **Root Directory** to `frontend`.
2. Build with Vite using `npm run build`.
3. Configure these server-side environment variables:
   - `DUCKMINI_API_URL=https://your-render-service.onrender.com`
   - `DUCKMINI_API_TOKEN` — the same token configured in Render.
4. Add the exact Vercel production URL and any custom domain to Render's `CORS_ALLOW_ORIGINS`.

`frontend/api/[...path].js` forwards browser API requests to Render and attaches the token server-side. It applies a bounded timeout and returns JSON errors for upstream failures.

## Simulation details

The robot uses a kinematic gait while free-joint balls use MuJoCo contact and floor physics. The red ball sits in the forward lane; blue and yellow balls are offset as distractors. The room renderer uses an elevated tracking view and runs at 320x240. Each 50-step command is shown in eight real MuJoCo keyframes; the frontend requests each frame separately to stay within the serverless proxy timeout. A bundled default-room image appears immediately while the live backend connects. The simulation does not control physical hardware.
