const themeButton = document.querySelector(".theme-toggle");
const menuButton = document.querySelector(".menu-toggle");
const navigation = document.querySelector(".navigation");

themeButton.addEventListener("click", () => {
  document.body.classList.toggle("light-theme");
  const isLight = document.body.classList.contains("light-theme");
  themeButton.setAttribute("aria-label", isLight ? "Switch to dark theme" : "Switch to light theme");
  document.querySelector('meta[name="theme-color"]').content = isLight ? "#f7f6f7" : "#09090d";
});

menuButton.addEventListener("click", () => {
  const isOpen = navigation.classList.toggle("open");
  menuButton.setAttribute("aria-expanded", String(isOpen));
  menuButton.setAttribute("aria-label", isOpen ? "Close navigation" : "Open navigation");
});

navigation.addEventListener("click", (event) => {
  if (event.target.closest("a")) {
    navigation.classList.remove("open");
    menuButton.setAttribute("aria-expanded", "false");
    menuButton.setAttribute("aria-label", "Open navigation");
  }
});

const controlPanel = document.querySelector(".control-section");

if (controlPanel) {
  const serviceLight = document.querySelector("#service-light");
  const serviceStatus = document.querySelector("#service-status");
  const cameraStart = document.querySelector("#camera-start");
  const cameraStop = document.querySelector("#camera-stop");
  const cameraStatus = document.querySelector("#camera-status");
  const cameraPlaceholder = document.querySelector("#camera-placeholder");
  const cameraVideo = document.querySelector("#webcam-preview");
  const captureCanvas = document.querySelector("#capture-canvas");
  const simulationImage = document.querySelector("#simulation-preview");
  const simulationPlaceholder = document.querySelector("#simulation-placeholder");
  const simulationStatus = document.querySelector("#simulation-status");
  const decisionCommand = document.querySelector("#decision-command");
  const decisionReason = document.querySelector("#decision-reason");
  const actionStatus = document.querySelector("#action-status");
  const decisionIndicator = document.querySelector(".decision-indicator");
  const commandButtons = [...document.querySelectorAll(".command-button")];

  let apiReady = false;
  let cameraStream = null;
  let requestSequence = 0;
  let analysisPending = false;
  let simulationActive = false;
  let previousImageUrl = null;

  function setActionStatus(message, state = "") {
    actionStatus.textContent = message;
    decisionIndicator.className = `decision-indicator ${state}`.trim();
  }

  function updateButtons() {
    commandButtons.forEach((button) => {
      const isStop = button.dataset.command === "stop";
      button.disabled = !apiReady || (isStop
        ? false
        : !cameraStream || analysisPending || simulationActive);
    });
  }

  async function checkService() {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`Local service returned HTTP ${response.status}.`);
      await response.json();
      apiReady = true;
      serviceLight.className = "service-light online";
      serviceStatus.textContent = "Local simulator connected";
      updateButtons();
    } catch (error) {
      serviceLight.className = "service-light offline";
      serviceStatus.textContent = "Start the Duckmini web server to enable controls";
      setActionStatus(error.message, "");
    }
  }

  function captureFrame() {
    if (!cameraStream || cameraVideo.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) {
      throw new Error("Wait for the webcam preview before sending a command.");
    }
    if (!cameraVideo.videoWidth || !cameraVideo.videoHeight) {
      throw new Error("The webcam has not produced a usable frame yet.");
    }
    const width = Math.min(cameraVideo.videoWidth, 640);
    const height = Math.round(cameraVideo.videoHeight * width / cameraVideo.videoWidth);
    captureCanvas.width = width;
    captureCanvas.height = height;
    const context = captureCanvas.getContext("2d");
    context.drawImage(cameraVideo, 0, 0, width, height);
    return captureCanvas.toDataURL("image/jpeg", 0.78);
  }

  function showComposite(blob) {
    const nextUrl = URL.createObjectURL(blob);
    const oldUrl = previousImageUrl;
    simulationImage.onload = () => {
      if (oldUrl) URL.revokeObjectURL(oldUrl);
    };
    simulationImage.src = nextUrl;
    previousImageUrl = nextUrl;
    simulationImage.hidden = false;
    simulationPlaceholder.hidden = true;
  }

  async function pollSimulation(sequence) {
    simulationActive = true;
    updateButtons();
    let active = true;
    let renderedFrames = 0;
    while (active && sequence === requestSequence) {
      const response = await fetch("/api/frame", { cache: "no-store" });
      if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || `Simulation returned HTTP ${response.status}.`);
      }
      const image = await response.blob();
      if (sequence !== requestSequence) return;
      showComposite(image);
      renderedFrames += 1;
      active = response.headers.get("X-Simulation-Active") === "true";
      if (active) {
        setActionStatus("Duckmini is moving in simulation", "busy");
        await new Promise((resolve) => setTimeout(resolve, 20));
      }
    }
    if (sequence === requestSequence) {
      simulationActive = false;
      simulationStatus.textContent = `Updated the composite with ${renderedFrames} simulation frame${renderedFrames === 1 ? "" : "s"}.`;
    }
  }

  async function sendCommand(command) {
    if (!apiReady || (command !== "stop" && (!cameraStream || analysisPending || simulationActive))) {
      return;
    }

    const sequence = ++requestSequence;
    analysisPending = command !== "stop";
    simulationActive = false;
    updateButtons();
    setActionStatus(command === "stop" ? "Stopping simulation" : "Capturing a fresh frame", "busy");
    simulationStatus.textContent = command === "stop"
      ? "Applying an immediate simulation stop."
      : "Capturing a fresh webcam image for this command.";

    try {
      let image = null;
      if (cameraStream) {
        try {
          image = captureFrame();
        } catch (error) {
          if (command !== "stop") throw error;
        }
      }
      if (command !== "stop" && !image) {
        throw new Error("Enable the webcam before requesting movement.");
      }

      if (sequence === requestSequence && image) {
        cameraPlaceholder.hidden = true;
      }
      if (sequence === requestSequence && command !== "stop") {
        setActionStatus("Asking Gemini to assess the captured scene", "busy");
      }

      const response = await fetch("/api/command", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ command, image }),
      });
      const payload = await response.json();
      if (sequence !== requestSequence) return;
      if (!response.ok) throw new Error(payload.error || `Local service returned HTTP ${response.status}.`);

      const decision = payload.decision;
      decisionCommand.textContent = decision.command.replace(/_/g, " ").toUpperCase();
      decisionReason.textContent = decision.reason;
      analysisPending = false;
      if (payload.simulation_frames > 0) {
        setActionStatus("Rendering the robot over the captured photo", "busy");
        await pollSimulation(sequence);
      } else {
        simulationActive = false;
        simulationStatus.textContent = "Stopped. Enable the webcam to show a composite.";
      }
      if (sequence === requestSequence && !simulationActive) {
        setActionStatus(command === "stop" ? "Simulation stopped" : "Simulation step complete", "complete");
      }
    } catch (error) {
      if (sequence === requestSequence) {
        setActionStatus(error.message, "");
        simulationStatus.textContent = "The command did not complete.";
      }
    } finally {
      if (sequence === requestSequence) {
        analysisPending = false;
        simulationActive = false;
        updateButtons();
      }
    }
  }

  cameraStart.addEventListener("click", async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      cameraStatus.textContent = "UNAVAILABLE";
      setActionStatus("This browser does not support webcam access.", "");
      return;
    }
    cameraStart.disabled = true;
    cameraStatus.textContent = "CONNECTING";
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
      });
      cameraVideo.srcObject = cameraStream;
      await cameraVideo.play();
      cameraStatus.textContent = "LIVE";
      cameraPlaceholder.hidden = true;
      cameraStop.disabled = false;
      simulationStatus.textContent = "Ready. Choose a movement to capture a frame.";
      setActionStatus("Camera ready", "complete");
      updateButtons();
    } catch (error) {
      cameraStream = null;
      cameraStatus.textContent = "CAMERA ERROR";
      setActionStatus(error.message || "Unable to access the webcam.", "");
      cameraStart.disabled = false;
      updateButtons();
    }
  });

  cameraStop.addEventListener("click", () => {
    if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
    cameraVideo.srcObject = null;
    cameraStatus.textContent = "OFFLINE";
    cameraPlaceholder.hidden = false;
    cameraStop.disabled = true;
    cameraStart.disabled = false;
    updateButtons();
  });

  commandButtons.forEach((button) => {
    button.addEventListener("click", () => sendCommand(button.dataset.command));
  });

  checkService();
}
