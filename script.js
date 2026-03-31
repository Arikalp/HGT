const video = document.getElementById("inputVideo");
const canvas = document.getElementById("overlayCanvas");
const ctx = canvas.getContext("2d", { alpha: true });
const fpsEl = document.getElementById("fps");
const gestureEl = document.getElementById("gesture");
const cameraStatusEl = document.getElementById("cameraStatus");
const startCameraBtn = document.getElementById("startCameraBtn");

const LANDMARK_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17]
];

const STATE = {
  hands: [],
  gestures: {},
  particles: [],
  ripples: [],
  smoothedByHand: {},
  prevWristByHand: {},
  pinchStateByHand: {},
  fps: 0,
  lastFpsTime: performance.now(),
  frameCount: 0,
  inferBusy: false,
  frameIndex: 0,
  maxParticles: 520,
  started: false,
  handsModel: null
};

function hasLiveVideoTrack() {
  const stream = video.srcObject;
  if (!stream) {
    return false;
  }

  return stream.getVideoTracks().some((track) => track.readyState === "live" && track.enabled);
}

function markCameraStopped(message = "Camera stopped. Click Enable Camera to restart.") {
  STATE.started = false;
  STATE.inferBusy = false;
  STATE.hands = [];
  STATE.gestures = {};
  gestureEl.textContent = "Gesture: waiting...";
  cameraStatusEl.textContent = message;
  startCameraBtn.disabled = false;
  startCameraBtn.textContent = "Enable Camera";
}

function stopExistingStream() {
  const stream = video.srcObject;
  if (!stream) {
    return;
  }

  for (const track of stream.getTracks()) {
    track.stop();
  }

  video.srcObject = null;
}

class Particle {
  constructor(x, y, options = {}) {
    this.x = x;
    this.y = y;
    this.vx = options.vx ?? (Math.random() - 0.5) * 1.4;
    this.vy = options.vy ?? (Math.random() - 0.5) * 1.4;
    this.radius = options.radius ?? (Math.random() * 2.3 + 0.8);
    this.life = options.life ?? 1;
    this.decay = options.decay ?? (Math.random() * 0.025 + 0.02);
    this.hue = options.hue ?? (Math.random() > 0.5 ? 195 : 260);
  }

  update() {
    this.x += this.vx;
    this.y += this.vy;
    this.vx *= 0.986;
    this.vy *= 0.986;
    this.life -= this.decay;
  }

  draw(context) {
    const alpha = Math.max(this.life, 0);
    const color = `hsla(${this.hue}, 100%, 68%, ${alpha})`;

    context.save();
    context.shadowBlur = 14;
    context.shadowColor = color;
    context.fillStyle = color;
    context.beginPath();
    context.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
    context.fill();
    context.restore();
  }
}

class Ripple {
  constructor(x, y, color = "rgba(120, 210, 255, 0.85)") {
    this.x = x;
    this.y = y;
    this.radius = 8;
    this.life = 1;
    this.color = color;
  }

  update() {
    this.radius += 3.2;
    this.life -= 0.045;
  }

  draw(context) {
    if (this.life <= 0) {
      return;
    }

    context.save();
    context.strokeStyle = this.color.replace("0.85", `${Math.max(this.life, 0)}`);
    context.lineWidth = 2;
    context.shadowBlur = 22;
    context.shadowColor = this.color;
    context.beginPath();
    context.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
    context.stroke();
    context.restore();
  }
}

function resizeCanvasToVideo() {
  const rect = video.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;

  canvas.width = Math.max(1, Math.floor(rect.width * ratio));
  canvas.height = Math.max(1, Math.floor(rect.height * ratio));
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
}

function mirroredX(value) {
  return canvas.clientWidth * (1 - value);
}

function screenY(value) {
  return canvas.clientHeight * value;
}

function cloneLandmarks(landmarks) {
  return landmarks.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z }));
}

function smoothLandmarks(handKey, rawLandmarks, alpha = 0.34) {
  const prev = STATE.smoothedByHand[handKey];

  if (!prev || prev.length !== rawLandmarks.length) {
    const seeded = cloneLandmarks(rawLandmarks);
    STATE.smoothedByHand[handKey] = seeded;
    return seeded;
  }

  const out = prev.map((oldPoint, index) => {
    const next = rawLandmarks[index];
    return {
      x: oldPoint.x + (next.x - oldPoint.x) * alpha,
      y: oldPoint.y + (next.y - oldPoint.y) * alpha,
      z: oldPoint.z + (next.z - oldPoint.z) * alpha
    };
  });

  STATE.smoothedByHand[handKey] = out;
  return out;
}

function landmarkDistance(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = (a.z || 0) - (b.z || 0);
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function fingerExtended(handLandmarks, tip, pip, mcp) {
  const tipToWrist = landmarkDistance(handLandmarks[tip], handLandmarks[0]);
  const mcpToWrist = landmarkDistance(handLandmarks[mcp], handLandmarks[0]);
  const pipToWrist = landmarkDistance(handLandmarks[pip], handLandmarks[0]);

  return tipToWrist > mcpToWrist * 1.15 && tipToWrist > pipToWrist * 1.08;
}

function detectGesture(handLandmarks) {
  const pinchDistance = landmarkDistance(handLandmarks[4], handLandmarks[8]);
  const palmSize = landmarkDistance(handLandmarks[0], handLandmarks[9]);
  const normalizedPinch = pinchDistance / Math.max(palmSize, 0.0001);

  const extendedCount = [
    fingerExtended(handLandmarks, 4, 3, 2),
    fingerExtended(handLandmarks, 8, 7, 5),
    fingerExtended(handLandmarks, 12, 11, 9),
    fingerExtended(handLandmarks, 16, 15, 13),
    fingerExtended(handLandmarks, 20, 19, 17)
  ].filter(Boolean).length;

  if (normalizedPinch < 0.42) {
    return "Pinch";
  }

  if (extendedCount >= 4) {
    return "Open Hand";
  }

  if (extendedCount <= 1) {
    return "Fist";
  }

  return "Tracking";
}

function emitLandmarkParticles(hand, gesture) {
  const colorShift = gesture === "Pinch" ? 290 : (gesture === "Fist" ? 220 : 190);

  for (let i = 0; i < hand.landmarks.length; i += 1) {
    if ((STATE.frameIndex + i) % 2 !== 0) {
      continue;
    }

    const lm = hand.landmarks[i];
    STATE.particles.push(new Particle(lm.x, lm.y, {
      vx: (Math.random() - 0.5) * 0.8,
      vy: (Math.random() - 0.5) * 0.8,
      radius: Math.random() * 1.8 + 0.5,
      decay: Math.random() * 0.03 + 0.02,
      hue: colorShift + Math.random() * 22 - 10
    }));
  }
}

function emitMotionTrail(hand, handKey) {
  const wrist = hand.landmarks[0];
  const prev = STATE.prevWristByHand[handKey];

  if (prev) {
    const dx = wrist.x - prev.x;
    const dy = wrist.y - prev.y;
    const speed = Math.sqrt(dx * dx + dy * dy);

    if (speed > 2) {
      const count = Math.min(8, Math.floor(speed * 0.45));
      for (let i = 0; i < count; i += 1) {
        STATE.particles.push(new Particle(wrist.x, wrist.y, {
          vx: dx * 0.13 + (Math.random() - 0.5) * 1.2,
          vy: dy * 0.13 + (Math.random() - 0.5) * 1.2,
          radius: Math.random() * 2.2 + 0.8,
          decay: Math.random() * 0.02 + 0.017,
          hue: 205 + Math.random() * 40
        }));
      }
    }
  }

  STATE.prevWristByHand[handKey] = { x: wrist.x, y: wrist.y };
}

function triggerPinchBurst(hand) {
  const thumb = hand.landmarks[4];
  const index = hand.landmarks[8];
  const centerX = (thumb.x + index.x) * 0.5;
  const centerY = (thumb.y + index.y) * 0.5;

  STATE.ripples.push(new Ripple(centerX, centerY, "rgba(172, 115, 255, 0.85)"));

  for (let i = 0; i < 44; i += 1) {
    const angle = Math.random() * Math.PI * 2;
    const velocity = Math.random() * 4 + 0.8;

    STATE.particles.push(new Particle(centerX, centerY, {
      vx: Math.cos(angle) * velocity,
      vy: Math.sin(angle) * velocity,
      radius: Math.random() * 2.6 + 0.8,
      decay: Math.random() * 0.03 + 0.015,
      hue: 280 + Math.random() * 30
    }));
  }
}

function updateParticles() {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;

  for (let i = STATE.particles.length - 1; i >= 0; i -= 1) {
    const particle = STATE.particles[i];
    particle.update();

    if (
      particle.life <= 0 ||
      particle.x < -30 ||
      particle.x > width + 30 ||
      particle.y < -30 ||
      particle.y > height + 30
    ) {
      STATE.particles.splice(i, 1);
    }
  }

  if (STATE.particles.length > STATE.maxParticles) {
    STATE.particles.splice(0, STATE.particles.length - STATE.maxParticles);
  }
}

function updateRipples() {
  for (let i = STATE.ripples.length - 1; i >= 0; i -= 1) {
    STATE.ripples[i].update();
    if (STATE.ripples[i].life <= 0) {
      STATE.ripples.splice(i, 1);
    }
  }
}

function drawParticleMesh() {
  const points = STATE.particles;
  const max = Math.min(points.length, 220);

  for (let i = 0; i < max; i += 1) {
    const a = points[i];
    for (let j = i + 1; j < max; j += 1) {
      const b = points[j];
      const dx = a.x - b.x;
      const dy = a.y - b.y;
      const dist2 = dx * dx + dy * dy;

      if (dist2 > 1900) {
        continue;
      }

      const alpha = Math.max(0, 0.17 - dist2 / 12000);
      if (alpha <= 0) {
        continue;
      }

      ctx.save();
      ctx.strokeStyle = `rgba(140, 192, 255, ${alpha})`;
      ctx.lineWidth = 1;
      ctx.shadowBlur = 8;
      ctx.shadowColor = "rgba(130, 180, 255, 0.55)";
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.restore();
    }
  }
}

function drawHands() {
  const now = performance.now();

  for (let i = 0; i < STATE.hands.length; i += 1) {
    const hand = STATE.hands[i];
    const gesture = STATE.gestures[hand.key] || "Tracking";
    const pulse = 0.5 + Math.sin(now * 0.006 + i) * 0.5;

    for (let c = 0; c < LANDMARK_CONNECTIONS.length; c += 1) {
      const [aIndex, bIndex] = LANDMARK_CONNECTIONS[c];
      const a = hand.landmarks[aIndex];
      const b = hand.landmarks[bIndex];

      const grad = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
      grad.addColorStop(0, "rgba(70, 240, 255, 0.85)");
      grad.addColorStop(0.5, "rgba(120, 140, 255, 0.95)");
      grad.addColorStop(1, "rgba(180, 110, 255, 0.88)");

      ctx.save();
      ctx.strokeStyle = grad;
      ctx.lineWidth = 1.6 + pulse * 0.8;
      ctx.shadowBlur = 10 + pulse * 12;
      ctx.shadowColor = "rgba(129, 166, 255, 0.95)";
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
      ctx.restore();
    }

    for (let l = 0; l < hand.landmarks.length; l += 1) {
      const p = hand.landmarks[l];
      const radius = (l % 4 === 0 ? 3.8 : 2.6) + pulse * 0.5;

      const dotGrad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, radius * 3.2);
      dotGrad.addColorStop(0, "rgba(220, 244, 255, 1)");
      dotGrad.addColorStop(0.45, gesture === "Pinch" ? "rgba(210, 140, 255, 0.95)" : "rgba(110, 206, 255, 0.95)");
      dotGrad.addColorStop(1, "rgba(40, 70, 170, 0)");

      ctx.save();
      ctx.fillStyle = dotGrad;
      ctx.shadowBlur = 18;
      ctx.shadowColor = gesture === "Fist" ? "rgba(70, 160, 255, 0.85)" : "rgba(185, 125, 255, 0.82)";
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius * 2.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Hover-like fingertip highlight.
    const fingertip = hand.landmarks[8];
    const tipGlow = ctx.createRadialGradient(fingertip.x, fingertip.y, 4, fingertip.x, fingertip.y, 42);
    tipGlow.addColorStop(0, "rgba(255, 255, 255, 0.9)");
    tipGlow.addColorStop(0.3, "rgba(93, 207, 255, 0.34)");
    tipGlow.addColorStop(1, "rgba(93, 207, 255, 0)");
    ctx.save();
    ctx.fillStyle = tipGlow;
    ctx.beginPath();
    ctx.arc(fingertip.x, fingertip.y, 42, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

function drawEffects() {
  for (let i = 0; i < STATE.particles.length; i += 1) {
    STATE.particles[i].draw(ctx);
  }

  drawParticleMesh();

  for (let i = 0; i < STATE.ripples.length; i += 1) {
    STATE.ripples[i].draw(ctx);
  }
}

function updateFpsCounter() {
  STATE.frameCount += 1;
  const now = performance.now();
  const elapsed = now - STATE.lastFpsTime;

  if (elapsed >= 1000) {
    STATE.fps = (STATE.frameCount * 1000) / elapsed;
    STATE.frameCount = 0;
    STATE.lastFpsTime = now;
    fpsEl.textContent = `FPS: ${STATE.fps.toFixed(1)}`;
  }
}

function renderFrame() {
  if (!STATE.started) {
    return;
  }

  updateFpsCounter();

  const width = canvas.clientWidth;
  const height = canvas.clientHeight;

  // Clear the overlay each frame so it never darkens the live camera image.
  ctx.clearRect(0, 0, width, height);

  updateParticles();
  updateRipples();
  drawEffects();
  drawHands();

  requestAnimationFrame(renderFrame);
}

function onResults(results) {
  const foundHands = [];
  const gestures = {};

  const landmarksList = results.multiHandLandmarks || [];
  const handednessList = results.multiHandedness || [];

  for (let i = 0; i < landmarksList.length; i += 1) {
    const rawLandmarks = landmarksList[i];
    const handInfo = handednessList[i];
    const handLabel = handInfo?.label || `Hand${i}`;

    const smooth = smoothLandmarks(handLabel, rawLandmarks);
    const scaled = smooth.map((lm) => ({ x: mirroredX(lm.x), y: screenY(lm.y), z: lm.z }));
    const hand = { key: handLabel, landmarks: scaled };
    const gesture = detectGesture(smooth);

    gestures[handLabel] = gesture;
    foundHands.push(hand);

    emitLandmarkParticles(hand, gesture);
    emitMotionTrail(hand, handLabel);

    const isPinch = gesture === "Pinch";
    const wasPinch = STATE.pinchStateByHand[handLabel] || false;

    if (isPinch && !wasPinch) {
      triggerPinchBurst(hand);
      gestureEl.textContent = `Gesture: ${handLabel} pinch click`;
    }

    STATE.pinchStateByHand[handLabel] = isPinch;
  }

  if (foundHands.length === 0) {
    gestureEl.textContent = "Gesture: waiting...";
  } else {
    const values = Object.entries(gestures).map(([k, v]) => `${k}: ${v}`);
    gestureEl.textContent = `Gesture: ${values.join(" | ")}`;
  }

  STATE.hands = foundHands;
  STATE.gestures = gestures;
}

async function detectLoop(hands) {
  if (!STATE.started) {
    return;
  }

  if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA && !STATE.inferBusy) {
    STATE.inferBusy = true;
    try {
      await hands.send({ image: video });
      STATE.frameIndex += 1;
    } catch (error) {
      console.error("MediaPipe inference failed", error);
    }
    STATE.inferBusy = false;
  }

  requestAnimationFrame(() => detectLoop(hands));
}

async function setupCamera() {
  stopExistingStream();

  const stream = await navigator.mediaDevices.getUserMedia({
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 }
    },
    audio: false
  });

  video.srcObject = stream;

  for (const track of stream.getVideoTracks()) {
    track.addEventListener("ended", () => {
      markCameraStopped("Camera stream ended. Click Enable Camera to restart.");
    });
  }

  await new Promise((resolve) => {
    video.onloadedmetadata = () => resolve();
  });

  await video.play();
  resizeCanvasToVideo();
}

function isSecureCameraContext() {
  return window.isSecureContext || location.hostname === "localhost" || location.hostname === "127.0.0.1";
}

async function getPermissionHint() {
  if (!navigator.permissions || !navigator.permissions.query) {
    return "unknown";
  }

  try {
    const result = await navigator.permissions.query({ name: "camera" });
    return result.state;
  } catch (_error) {
    return "unknown";
  }
}

function formatCameraError(error) {
  if (!error) {
    return "Unable to access camera";
  }

  if (error.name === "NotAllowedError" || error.name === "PermissionDeniedError") {
    return "Camera permission denied in browser settings";
  }

  if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
    return "No camera device found";
  }

  if (error.name === "NotReadableError" || error.name === "TrackStartError") {
    return "Camera is already in use by another app";
  }

  if (error.name === "SecurityError") {
    return "Camera requires HTTPS or localhost";
  }

  return `Camera error: ${error.name || "UnknownError"}`;
}

async function startExperience() {
  if (STATE.started && hasLiveVideoTrack()) {
    cameraStatusEl.textContent = "Camera already live";
    return;
  }

  if (STATE.started && !hasLiveVideoTrack()) {
    markCameraStopped("Camera lost. Reconnecting...");
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    gestureEl.textContent = "Gesture: Webcam is not supported";
    cameraStatusEl.textContent = "Camera not supported in this browser";
    startCameraBtn.disabled = true;
    startCameraBtn.textContent = "Unsupported";
    return;
  }

  if (!isSecureCameraContext()) {
    gestureEl.textContent = "Gesture: waiting...";
    cameraStatusEl.textContent = "Insecure context. Open from http://localhost:5500";
    return;
  }

  startCameraBtn.disabled = true;
  startCameraBtn.textContent = "Starting...";
  cameraStatusEl.textContent = "Requesting camera permission...";

  try {
    await setupCamera();
  } catch (error) {
    console.error(error);
    gestureEl.textContent = "Gesture: waiting...";
    cameraStatusEl.textContent = formatCameraError(error);
    startCameraBtn.disabled = false;
    startCameraBtn.textContent = "Enable Camera";
    return;
  }

  if (!STATE.handsModel) {
    STATE.handsModel = new Hands({
      locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
    });

    STATE.handsModel.setOptions({
      maxNumHands: 2,
      modelComplexity: 1,
      minDetectionConfidence: 0.68,
      minTrackingConfidence: 0.65
    });

    STATE.handsModel.onResults(onResults);
  }

  window.addEventListener("resize", resizeCanvasToVideo);

  STATE.started = true;
  cameraStatusEl.textContent = "Camera live";
  startCameraBtn.textContent = "Camera On";

  requestAnimationFrame(renderFrame);
  detectLoop(STATE.handsModel);
}

async function setInitialCameraStatus() {
  const secure = isSecureCameraContext();
  const permission = await getPermissionHint();
  const origin = location.origin || "file";

  if (!secure) {
    cameraStatusEl.textContent = `Origin ${origin} is not secure. Use http://localhost:5500`;
    return;
  }

  if (permission === "denied") {
    cameraStatusEl.textContent = "Camera blocked by browser. Allow it in site settings, then retry.";
    return;
  }

  cameraStatusEl.textContent = "Ready. Click Enable Camera to prompt permission.";
}

setInitialCameraStatus();

startCameraBtn.addEventListener("click", () => {
  startExperience();
});
