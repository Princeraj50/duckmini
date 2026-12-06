import { useEffect, useRef, useState } from "react";
import "../styles.css";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
const apiUrl = (path) => `${API_BASE_URL}${path}`;
const API_TIMEOUT_MS = 12000;
const DEFAULT_BALL_GROUND_FRICTION = 0.6;
const DEFAULT_ROOM_IMAGE = "/room-default.jpg";

function fetchApi(path, options = {}) {
  return fetch(apiUrl(path), {
    ...options,
    signal: AbortSignal.timeout(API_TIMEOUT_MS),
  });
}

function commandFromTranscript(transcript) {
  const text = transcript.toLowerCase();
  if (/\b(stop|halt|freeze)\b/.test(text)) return "stop";
  if (/\b(back|backward|reverse)\b/.test(text)) return "walk_backward";
  if (/\b(left|counter[\s-]?clockwise)\b/.test(text)) return "turn_left";
  if (/\b(right|clockwise)\b/.test(text)) return "turn_right";
  if (/\b(look|scan|around|rotate)\b/.test(text)) return "look_around";
  if (/\b(forward|ahead|advance)\b/.test(text)) return "walk_forward";
  return null;
}

async function readJson(response) {
  let payload = {};
  const body = await response.text();
  if (body) {
    try {
      payload = JSON.parse(body);
    } catch (error) {
      if (!(error instanceof SyntaxError)) throw error;
      if (response.ok) throw new Error("Backend returned an invalid JSON response.");
    }
  }
  if (!response.ok) {
    throw new Error(
      payload.detail || payload.error || `Backend request failed with HTTP ${response.status}.`,
    );
  }
  return payload;
}

function imageUrlFromBase64(encodedImage) {
  const binary = atob(encodedImage);
  const imageBytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
  return URL.createObjectURL(new Blob([imageBytes], { type: "image/jpeg" }));
}

export default function App() {
  const [lightTheme, setLightTheme] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [apiReady, setApiReady] = useState(false);
  const [checkingStatus, setCheckingStatus] = useState(true);
  const [statusRetry, setStatusRetry] = useState(0);
  const [serviceStatus, setServiceStatus] = useState("Connecting to Render backend…");
  const [busy, setBusy] = useState(false);
  const [voiceListening, setVoiceListening] = useState(false);
  const [decision, setDecision] = useState({ command: "WAITING", reason: "Choose an action to move in the virtual room." });
  const [actionStatus, setActionStatus] = useState("Simulation idle");
  const [actionState, setActionState] = useState("");
  const [simulationStatus, setSimulationStatus] = useState("Showing the default room position while connecting to MuJoCo…");
  const [simulationImage, setSimulationImage] = useState(DEFAULT_ROOM_IMAGE);
  const [ballFriction, setBallFriction] = useState(DEFAULT_BALL_GROUND_FRICTION);
  const [frictionStatus, setFrictionStatus] = useState("Default friction is applied.");

  const voiceRecognitionRef = useRef(null);
  const requestSequenceRef = useRef(0);
  const busyRef = useRef(false);

  useEffect(() => {
    document.body.classList.toggle("light-theme", lightTheme);
    const themeColor = document.querySelector('meta[name="theme-color"]');
    if (themeColor) themeColor.content = lightTheme ? "#f7f6f7" : "#09090d";
  }, [lightTheme]);

  useEffect(() => {
    let active = true;
    const connect = async () => {
      setCheckingStatus(true);
      setServiceStatus(statusRetry === 0 ? "Connecting to Render backend…" : "Reconnecting to Render backend…");
      try {
        const status = await readJson(
          await fetchApi("/api/status", { cache: "no-store" }),
        );
        if (!active) return;
        setApiReady(true);
        setServiceStatus(`${status.simulation || "Duckmini backend"} connected`);
        setSimulationStatus("Refreshing the live MuJoCo room…");
        let lastError;
        for (let attempt = 0; attempt < 3; attempt += 1) {
          try {
            const response = await fetchApi("/api/room/frame", { cache: "no-store" });
            if (!response.ok) await readJson(response);
            const image = await response.blob();
            if (image.size === 0) throw new Error("Backend returned an empty room frame.");
            if (!active) return;
            setSimulationImage(URL.createObjectURL(image));
            setSimulationStatus("Room ready. Walk into the red ball to roll it; blue and yellow are side-lane distractors.");
            return;
          } catch (error) {
            lastError = error;
            if (attempt < 2) {
              await new Promise((resolve) => setTimeout(resolve, 750 * (attempt + 1)));
            }
          }
        }
        if (active) setSimulationStatus(`Room preview unavailable: ${lastError.message}`);
      } catch (error) {
        if (!active) return;
        setApiReady(false);
        setServiceStatus(`Backend unavailable: ${error.message}`);
        setActionStatus(error.message);
      } finally {
        if (active) setCheckingStatus(false);
      }
    };
    void connect();

    return () => {
      active = false;
      if (voiceRecognitionRef.current) {
        voiceRecognitionRef.current.onresult = null;
        voiceRecognitionRef.current.onend = null;
        voiceRecognitionRef.current.stop();
        voiceRecognitionRef.current = null;
      }
    };
  }, [statusRetry]);

  useEffect(() => {
    if (!simulationImage.startsWith("blob:")) return undefined;
    return () => URL.revokeObjectURL(simulationImage);
  }, [simulationImage]);

  function updateActionStatus(message, state = "") {
    setActionStatus(message);
    setActionState(state);
  }

  async function applyBallFriction() {
    setFrictionStatus("Applying ball-ground friction…");
    try {
      const response = await fetchApi("/api/room/physics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ friction_coefficient: ballFriction }),
      });
      const result = await readJson(response);
      setBallFriction(result.friction_coefficient);
      setFrictionStatus(
        `Applied μ=${result.friction_coefficient.toFixed(2)}; restitution e≈${result.restitution_coefficient.toFixed(2)}.`,
      );
    } catch (error) {
      setFrictionStatus(`Unable to apply friction: ${error.message}`);
    }
  }

  async function resetRoom() {
    if (!apiReady) return;
    if (voiceRecognitionRef.current) {
      const recognition = voiceRecognitionRef.current;
      voiceRecognitionRef.current = null;
      recognition.onresult = null;
      recognition.stop();
      setVoiceListening(false);
    }

    const sequence = ++requestSequenceRef.current;
    busyRef.current = true;
    setBusy(true);
    updateActionStatus("Resetting the virtual room", "busy");
    setSimulationStatus("Returning the robot and room to their default positions.");

    try {
      const response = await fetchApi("/api/room/reset", { method: "POST" });
      const result = await readJson(response);
      if (requestSequenceRef.current !== sequence) return;

      setDecision({
        command: result.decision.command.replace(/_/g, " ").toUpperCase(),
        reason: result.decision.reason,
      });
      if (!result.image) throw new Error("Backend returned no reset room image.");
      setSimulationImage(imageUrlFromBase64(result.image));
      setSimulationStatus("Robot and room returned to their default positions.");
      busyRef.current = false;
      setBusy(false);
      updateActionStatus("Room reset", "complete");
    } catch (error) {
      if (requestSequenceRef.current === sequence) {
        busyRef.current = false;
        setBusy(false);
        updateActionStatus(error.message || "The room could not be reset.");
        setSimulationStatus("The room could not be reset.");
      }
    }
  }

  async function sendCommand(command) {
    const isStop = command === "stop";
    if (!apiReady || (!isStop && busyRef.current)) return;
    if (isStop && voiceRecognitionRef.current) {
      const recognition = voiceRecognitionRef.current;
      voiceRecognitionRef.current = null;
      recognition.onresult = null;
      recognition.stop();
      setVoiceListening(false);
    }

    const sequence = ++requestSequenceRef.current;
    busyRef.current = true;
    setBusy(true);
    updateActionStatus(isStop ? "Stopping virtual robot" : "Executing room command", "busy");
    setSimulationStatus(isStop ? "Stopping the robot in the virtual room." : "Moving the robot directly in the MuJoCo room.");

    try {
      const response = await fetchApi("/api/room/command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command }),
      });
      const result = await readJson(response);
      if (requestSequenceRef.current !== sequence) return;

      setDecision({
        command: result.decision.command.replace(/_/g, " ").toUpperCase(),
        reason: result.decision.reason,
      });
      if (!result.image) throw new Error("Backend returned no updated room image.");
      setSimulationImage(imageUrlFromBase64(result.image));
      let stepsRemaining = Number(result.steps_remaining);
      if (!Number.isInteger(stepsRemaining) || stepsRemaining < 0) {
        throw new Error("Backend returned an invalid room animation state.");
      }

      while (stepsRemaining > 0) {
        setSimulationStatus("Rendering the next MuJoCo motion frame…");
        const frameResponse = await fetchApi("/api/room/frame", {
          cache: "no-store",
        });
        if (!frameResponse.ok) await readJson(frameResponse);
        const frame = await frameResponse.blob();
        if (frame.size === 0) throw new Error("Backend returned an empty room frame.");
        const remainingHeader = frameResponse.headers.get("x-steps-remaining");
        const nextStepsRemaining = Number(remainingHeader);
        if (
          remainingHeader === null
          || !Number.isInteger(nextStepsRemaining)
          || nextStepsRemaining < 0
          || nextStepsRemaining >= stepsRemaining
        ) {
          throw new Error("Backend returned an invalid room animation frame.");
        }
        if (requestSequenceRef.current !== sequence) return;
        setSimulationImage(URL.createObjectURL(frame));
        stepsRemaining = nextStepsRemaining;
      }

      setSimulationStatus(
        isStop
          ? "Robot stopped in the virtual room."
          : "Movement completed in the MuJoCo room.",
      );
      if (requestSequenceRef.current === sequence) {
        busyRef.current = false;
        setBusy(false);
        updateActionStatus(isStop ? "Robot stopped" : "Room command complete", "complete");
      }
    } catch (error) {
      if (requestSequenceRef.current === sequence) {
        busyRef.current = false;
        setBusy(false);
        updateActionStatus(error.message || "The command did not complete.");
        setSimulationStatus("The command did not complete.");
      }
    }
  }

  function beginVoiceCommand() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      updateActionStatus("Browser speech recognition is unavailable. Use the movement controls instead.");
      return;
    }
    const recognition = new SpeechRecognition();
    voiceRecognitionRef.current = recognition;
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    recognition.onresult = (event) => {
      if (voiceRecognitionRef.current !== recognition) return;
      const transcript = event.results[0][0].transcript.trim();
      if (!transcript) return;
      const command = commandFromTranscript(transcript);
      if (command) {
        void sendCommand(command);
      } else {
        updateActionStatus(`Couldn't map “${transcript}” to a room command. Try forward, backward, left, right, look around, or stop.`);
      }
    };
    recognition.onerror = (event) => {
      if (voiceRecognitionRef.current === recognition) {
        updateActionStatus(`Voice input failed: ${event.error}`);
      }
    };
    recognition.onend = () => {
      if (voiceRecognitionRef.current !== recognition) return;
      voiceRecognitionRef.current = null;
      setVoiceListening(false);
    };
    try {
      setVoiceListening(true);
      updateActionStatus("Listening for a voice command", "busy");
      recognition.start();
    } catch (error) {
      voiceRecognitionRef.current = null;
      setVoiceListening(false);
      updateActionStatus(error.message || "Could not start voice recognition.");
    }
  }

  const setMenu = (open) => {
    setMenuOpen(open);
  };
  const canMove = apiReady && !busy && !voiceListening;

  return (
    <main className="site-shell">
      <header className="topbar">
        <a className="brand" href="#home" aria-label="Duckmini home">
          <span className="brand-mark" aria-hidden="true">D</span><span>DUCKMINI</span>
        </a>
        <button
          className="menu-toggle"
          type="button"
          aria-expanded={menuOpen}
          aria-label={menuOpen ? "Close navigation" : "Open navigation"}
          onClick={() => setMenu(!menuOpen)}
        >
          <span /><span />
        </button>
        <nav className={`navigation${menuOpen ? " open" : ""}`} aria-label="Main navigation">
          {[
            ["Home", "#home"],
            ["Capabilities", "#capabilities"],
            ["Control", "#control"],
            ["System", "#system"],
            ["Technology", "#technology"],
          ].map(([label, href]) => (
            <a className="nav-link" href={href} key={href} onClick={() => setMenu(false)}>{label}</a>
          ))}
        </nav>
        <div className="top-actions">
          <button
            className="theme-toggle"
            type="button"
            aria-label={lightTheme ? "Switch to dark theme" : "Switch to light theme"}
            onClick={() => setLightTheme((value) => !value)}
          >
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="12" r="3.5" /><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" />
            </svg>
          </button>
          <a className="button button-primary header-cta" href="#control">Open controls <span aria-hidden="true">↗</span></a>
        </div>
      </header>

      <section className="hero" id="home">
        <div className="hero-copy">
          <div className="eyebrow"><span className="status-dot" /> AUTONOMY, BUILT TO MOVE</div>
          <h1>Direct control.<br />Safer <span>motion.</span></h1>
          <p className="hero-description">
            Meet Duckmini: direct movement commands bring a two-legged humanoid to life inside
            a fixed virtual MuJoCo room.
          </p>
          <div className="hero-actions">
            <a className="button button-primary" href="#control">Open live controls <span aria-hidden="true">→</span></a>
            <a className="button button-quiet" href="#system">See how it works <span aria-hidden="true">↗</span></a>
          </div>
          <div className="hero-footnote"><span className="pulse-ring"><span /></span><span>Built for simulation first. Designed for the real world.</span></div>
        </div>

        <div className="hero-visual" aria-label="Illustration of the Duckmini robot in a simulated room">
          <div className="orbit orbit-one" /><div className="orbit orbit-two" /><div className="orbit orbit-three" />
          <article className="float-panel analytics-panel">
            <div className="panel-top"><span>GAIT ANALYTICS</span><span className="live-label">LIVE</span></div>
            <div className="chart-value">0.82 <small>stability</small></div>
            <svg className="line-chart" viewBox="0 0 170 44" preserveAspectRatio="none" aria-hidden="true">
              <path className="chart-area" d="M0 36 L18 30 L34 34 L50 18 L67 25 L84 11 L101 19 L117 7 L135 16 L151 5 L170 9 L170 44 L0 44Z" />
              <path className="chart-line" d="M0 36 L18 30 L34 34 L50 18 L67 25 L84 11 L101 19 L117 7 L135 16 L151 5 L170 9" />
            </svg>
          </article>
          <article className="float-panel vision-panel">
            <div className="panel-top"><span>ROOM STATE</span><span className="vision-status"><i /> SIMULATED</span></div>
            <div className="vision-radar"><span className="radar-sweep" /><span className="radar-target target-one" /><span className="radar-target target-two" /></div>
            <div className="panel-caption">MuJoCo environment</div>
          </article>
          <article className="float-panel command-panel">
            <div className="panel-top"><span>VOICE COMMAND</span><span className="voice-wave"><i /><i /><i /><i /><i /></span></div>
            <div className="command-text">“Walk forward”</div>
            <div className="command-result"><span>ROOM ACTION</span><b>walk_forward</b></div>
          </article>
          <article className="float-panel motion-panel">
            <div className="panel-top"><span>ROOM PHYSICS</span><span>MuJoCo</span></div>
            <div className="motion-bars"><i /><i /><i /><i /><i /><i /><i /><i /></div>
            <div className="panel-caption">Robot and ball motion</div>
          </article>
          <div className="platform-glow" />
          <div className="robot-stage"><div className="stage-ring stage-ring-outer" /><div className="stage-ring stage-ring-inner" /><div className="stage-core" /></div>
          <svg className="robot-art" viewBox="0 0 400 400" role="img" aria-label="A red-accented Duckmini humanoid robot">
            <defs>
              <linearGradient id="shell" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#f4f3f5" /><stop offset=".5" stopColor="#b9b8c2" /><stop offset="1" stopColor="#73747f" /></linearGradient>
              <linearGradient id="visor" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#181a22" /><stop offset="1" stopColor="#06070b" /></linearGradient>
              <filter id="robotShadow" x="-30%" y="-30%" width="160%" height="170%"><feDropShadow dx="0" dy="15" stdDeviation="13" floodColor="#000" floodOpacity=".5" /></filter>
            </defs>
            <g filter="url(#robotShadow)" strokeLinecap="round" strokeLinejoin="round">
              <path d="m174 249-10 43 2 43q1 13 14 14l15-1q11-1 10-13l-2-45 10-43M226 249l10 43-2 43q-1 13-14 14l-15-1q-11-1-10-13l2-45-10-43" fill="#6e707a" stroke="#d3d2db" strokeWidth="5" />
              <path d="M169 328q-13 3-12 16l2 9h38q11-1 10-13l-2-11M231 328q13 3 12 16l-2 9h-38q-11-1-10-13l2-11" fill="#252630" stroke="#a8a8b2" strokeWidth="4" />
              <path d="m150 158-24 34-13 31q-5 12 6 19l9 5q11 6 18-6l20-34 17-17M250 158l24 34 13 31q5 12-6 19l-9 5q-11 6-18-6l-20-34-17-17" fill="#777984" stroke="#d3d2db" strokeWidth="5" />
              <path d="M152 154q8-16 26-18h44q18 2 26 18l9 70q2 20-16 31l-19 12h-44l-19-12q-18-11-16-31Z" fill="url(#shell)" stroke="#f1eff5" strokeWidth="6" />
              <path d="M179 243h42M184 254h32" fill="none" stroke="#f63143" strokeWidth="4" opacity=".8" />
              <path d="M145 83q0-25 23-34l25-9q25-9 47 5l15 10q15 11 15 30v26q0 24-21 34l-22 10q-22 10-44 0l-17-8q-21-10-21-33Z" fill="url(#shell)" stroke="#f3f1f7" strokeWidth="6" />
              <rect x="160" y="77" width="80" height="43" rx="18" fill="url(#visor)" stroke="#30313b" strokeWidth="5" />
              <path d="M174 96q7-10 15 0M211 96q7-10 15 0" fill="none" stroke="#ff4351" strokeWidth="5" />
              <circle cx="158" cy="159" r="9" fill="#f73847" stroke="#ffc2c6" strokeWidth="3" /><circle cx="242" cy="159" r="9" fill="#f73847" stroke="#ffc2c6" strokeWidth="3" />
            </g>
          </svg>
          <div className="visual-caption"><span className="caption-dot" /><span>DUCKMINI <b>MK.01</b></span><span className="caption-divider" /><span>SIMULATION READY</span></div>
        </div>
      </section>

      <section className="control-section" id="control" aria-labelledby="control-title">
        <div className="control-heading">
          <span className="eyebrow"><span className="status-dot" /> LOCAL SIMULATION CONSOLE</span>
          <h2 id="control-title">See it. <span>Move it.</span></h2>
          <p>Movement commands run directly in the fixed 3D MuJoCo room. No camera access or external reasoning service is used.</p>
        </div>
        <div className="control-toolbar">
          <div className="service-state">
            <span className={`service-light ${apiReady ? "online" : "offline"}`} />
            <span role="status">{serviceStatus}</span>
          </div>
          <div className="connection-actions">
            {!apiReady && (
              <button
                className="button button-quiet"
                type="button"
                onClick={() => setStatusRetry((attempt) => attempt + 1)}
                disabled={checkingStatus}
              >
                {checkingStatus ? "Connecting…" : "Retry connection"}
              </button>
            )}
          </div>
        </div>
        <div className="control-main-layout">
          <div className="control-preview-grid">
            <article className="control-card">
              <div className="control-card-heading"><div><span className="control-step">01</span><h3>Virtual 3D room</h3></div><span className="control-tag simulation-tag">MUJOCO</span></div>
              <div className="control-media room-media">
                {simulationImage ? (
                  <img className="room-render" src={simulationImage} alt="Duckmini inside the virtual MuJoCo room" />
                ) : (
                  <div className="media-placeholder"><span className="placeholder-eye" aria-hidden="true">◉</span><span>Loading the MuJoCo room and robot setup…</span></div>
                )}
              </div>
              <p className="media-note">{simulationStatus}</p>
            </article>
          </div>
          <div className="command-controls">
            <div className="command-heading"><span className="control-step">02</span><div><h3>Choose an action</h3><p>Commands move the simulated robot directly in the room.</p></div></div>
            <div className="command-grid">
              <button className="command-button" type="button" disabled={!canMove} onClick={() => void sendCommand("walk_forward")}><span>↑</span> Walk forward</button>
              <button className="command-button" type="button" disabled={!canMove} onClick={() => void sendCommand("walk_backward")}><span>↓</span> Walk backward</button>
              <button className="command-button" type="button" disabled={!canMove} onClick={() => void sendCommand("turn_left")}><span>↶</span> Turn left</button>
              <button className="command-button" type="button" disabled={!canMove} onClick={() => void sendCommand("turn_right")}><span>↷</span> Turn right</button>
              <button className="command-button" type="button" disabled={!canMove} onClick={() => void sendCommand("look_around")}><span>◎</span> Look around</button>
              <button className="command-button" type="button" disabled={!canMove} onClick={beginVoiceCommand}><span>◖</span>{voiceListening ? "Listening…" : "Voice command"}</button>
              <button className="command-button command-stop" type="button" disabled={!apiReady} onClick={() => void sendCommand("stop")}><span>■</span> Stop</button>
              <button className="command-button command-reset" type="button" disabled={!apiReady} onClick={() => void resetRoom()}><span>↻</span> Reset room</button>
            </div>
            <p className="media-note">Voice commands use browser speech recognition and map to the same room controls.</p>
          </div>
          <aside className="decision-card" aria-live="polite">
            <div className="decision-top"><span>ROOM COMMAND</span><span id="decision-command">{decision.command}</span></div>
            <p>{decision.reason}</p>
            <div className="decision-footer"><span className={`decision-indicator ${actionState}`} /><span>{actionStatus}</span></div>
          </aside>
          <div className="physics-controls">
            <div className="physics-control-heading">
              <label htmlFor="ball-ground-friction">Ball-ground friction coefficient μ</label>
              <output htmlFor="ball-ground-friction" aria-live="polite">{ballFriction.toFixed(2)}</output>
            </div>
            <input
              id="ball-ground-friction"
              type="range"
              min="0.05"
              max="1"
              step="0.05"
              value={ballFriction}
              onChange={(event) => setBallFriction(Number(event.currentTarget.value))}
              aria-describedby="ball-friction-help"
            />
            <div className="physics-control-footer">
              <p id="ball-friction-help">Lower friction lets the ball coast farther. Restitution uses a fixed, documented setting; ball-floor contact solref damping is 0.6.</p>
              <button className="button button-primary" type="button" onClick={() => void applyBallFriction()} disabled={!apiReady}>Apply friction</button>
            </div>
            <p className="physics-status" role="status">{frictionStatus}</p>
          </div>
        </div>
        <p className="control-disclaimer">Duckmini uses a kinematic gait with MuJoCo ball collisions in a fixed virtual room. It does not access a webcam or control physical hardware.</p>
      </section>

      <section className="capabilities" id="capabilities" aria-label="Duckmini capabilities">
        <a className="capability-card featured-card" href="#control"><span className="cap-icon icon-red">✳</span><span className="card-arrow">↗</span><h2>Direct movement</h2><p>Choose from validated commands for the virtual robot.</p></a>
        <a className="capability-card" href="#control"><span className="cap-icon">◖</span><span className="card-arrow">↗</span><h2>Browser voice</h2><p>Map spoken movement phrases to the same room controls.</p></a>
        <a className="capability-card" href="#control"><span className="cap-icon">◎</span><span className="card-arrow">↗</span><h2>Room physics</h2><p>See the robot interact with simulated balls and floor friction.</p></a>
        <a className="capability-card" href="#system"><span className="cap-icon">⌁</span><span className="card-arrow">↗</span><h2>Fixed simulation</h2><p>All actions stay inside the hardcoded MuJoCo room.</p></a>
      </section>
      <section className="technology" id="technology">
        <p>BUILT WITH OPEN ROBOTICS TOOLS</p>
        <div className="tech-logos" aria-label="Technology stack"><span className="tech-mujoco">MuJoCo</span><span className="tech-gym">Gymnasium</span><span className="tech-opencv">OpenCV</span></div>
      </section>
      <section className="system-section" id="system">
        <div className="system-heading"><span className="eyebrow"><span className="status-dot" /> THE DUCKMINI ROOM</span><h2>One room. <span>Three steps.</span></h2><p>Every interaction stays inside the same fixed MuJoCo simulation.</p></div>
        <div className="system-flow">
          <article><span>01</span><h3>Choose</h3><p>Select a movement button or speak a supported command.</p></article><div className="flow-arrow" aria-hidden="true">→</div>
          <article><span>02</span><h3>Validate</h3><p>Only known room commands are accepted.</p></article><div className="flow-arrow" aria-hidden="true">→</div>
          <article><span>03</span><h3>Simulate</h3><p>MuJoCo renders each action inside the virtual room.</p></article>
        </div>
      </section>
      <footer className="footer"><a className="brand" href="#home"><span className="brand-mark">D</span><span>DUCKMINI</span></a><span>Robotics, one careful step at a time.</span><a href="#home">Back to top ↑</a></footer>
    </main>
  );
}
