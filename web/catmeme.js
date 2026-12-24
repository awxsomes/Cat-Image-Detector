// CatMeme Mirror in the browser: webcam frame in, name of a cat out.
//
// This is the only browser implementation. The website uses a copy installed by
// build_web.py, so fix things here and reinstall; never edit the copy.
// handFeatures() mirrors common.py and Decider mirrors decider.py, and tests/
// checks both against fixtures written by the Python side.
//
// Nothing here makes a request except to load its own files from assetBase, and
// no frame is ever stored or sent.

const N_BLENDSHAPES = 52;
const HAND_DIM = 2 + 21 * 3;

/** 65 numbers describing a hand pose, from 21 {x, y, z} landmarks. */
export function handFeatures(points, isLeft, aspect) {
  const sx = isLeft ? -aspect : aspect;
  const p = points.map((q) => [q.x * sx, q.y, q.z * aspect]);
  const [x0, y0, z0] = p[0];
  for (const q of p) { q[0] -= x0; q[1] -= y0; q[2] -= z0; }
  const scale = Math.hypot(...p[9]) + 1e-6; // wrist to middle knuckle
  const out = new Float32Array(HAND_DIM);
  out[0] = 1;
  out[1] = isLeft ? 1 : 0;
  p.forEach((q, i) => q.forEach((v, k) => { out[2 + i * 3 + k] = v / scale; }));
  return out;
}

function unpack(b64) {
  const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  return new Float32Array(bytes.buffer);
}

/** Dense layers with ReLU between them, as written by classifier.py. */
export class Model {
  constructor(json) {
    if (json.format !== 1) throw new Error(`unknown model format ${json.format}`);
    this.classes = json.classes;
    this.other = json.other;
    this.decision = json.decision;
    this.mean = unpack(json.mean);
    this.std = unpack(json.std);
    this.layers = json.layers.map((l) => ({ in: l.in, out: l.out, w: unpack(l.weight), b: unpack(l.bias) }));
  }

  predict(features) {
    let h = Float64Array.from(features, (v, i) => (v - this.mean[i]) / this.std[i]);
    this.layers.forEach((l, n) => {
      const next = new Float64Array(l.out);
      for (let o = 0; o < l.out; o++) {
        let s = l.b[o];
        for (let i = 0; i < l.in; i++) s += l.w[o * l.in + i] * h[i];
        next[o] = n < this.layers.length - 1 ? Math.max(s, 0) : s;
      }
      h = next;
    });
    const top = Math.max(...h);
    const e = Array.from(h, (v) => Math.exp(v - top));
    const sum = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / sum);
  }
}

/** Smooth, threshold, then wait for a few agreeing frames before switching. */
export class Decider {
  constructor(model) {
    this.model = model;
    this.reset();
  }

  reset() {
    this.history = [];
    this.smoothed = null;
    this.shown = this.candidate = "default";
    this.streak = 0;
  }

  /** probs is one value per class, or null when no face was found. */
  update(probs) {
    const { classes, other, decision } = this.model;
    let label = "default";
    if (!probs) {
      this.history = [];
      this.smoothed = null;
    } else {
      this.history.push(probs);
      if (this.history.length > decision.smoothWindow) this.history.shift();
      this.smoothed = classes.map((_, i) => this.history.reduce((s, p) => s + p[i], 0) / this.history.length);
      const top = this.smoothed.indexOf(Math.max(...this.smoothed));
      if (this.smoothed[top] >= decision.confThreshold && classes[top] !== other) label = classes[top];
    }
    if (label === this.candidate) this.streak++;
    else { this.candidate = label; this.streak = 1; }
    if (this.streak >= decision.holdFrames) this.shown = this.candidate;
    return this.shown;
  }
}

/** MediaPipe face + hand landmarkers producing the 117 training features. */
export class FeatureExtractor {
  static async create(assetBase, { delegate = "GPU", runningMode = "VIDEO" } = {}) {
    const base = new URL(assetBase, document.baseURI).href.replace(/\/?$/, "/");
    const { FaceLandmarker, HandLandmarker } = await import(`${base}mediapipe/vision_bundle.mjs`);
    const fileset = {
      wasmLoaderPath: `${base}mediapipe/vision_wasm_internal.js`,
      wasmBinaryPath: `${base}mediapipe/vision_wasm_internal.wasm`,
    };
    const options = (file) => ({ baseOptions: { modelAssetPath: base + file, delegate }, runningMode });
    const self = new FeatureExtractor();
    self.still = runningMode === "IMAGE";
    try {
      self.face = await FaceLandmarker.createFromOptions(fileset,
        { ...options("face_landmarker.task"), numFaces: 1, outputFaceBlendshapes: true });
      self.hand = await HandLandmarker.createFromOptions(fileset,
        { ...options("hand_landmarker.task"), numHands: 1 });
    } catch (e) {
      self.close();
      throw e;
    }
    return self;
  }

  /**
   * source must already be mirrored like a selfie, because the training
   * recordings were. Returns null when there is no face.
   */
  process(source, timestampMs) {
    const run = (task) => (this.still ? task.detect(source) : task.detectForVideo(source, timestampMs));
    const blendshapes = run(this.face).faceBlendshapes?.[0]?.categories;
    if (blendshapes?.length !== N_BLENDSHAPES) return null;
    const features = new Float32Array(N_BLENDSHAPES + HAND_DIM);
    blendshapes.forEach((c, i) => { features[i] = c.score; });
    const hand = run(this.hand);
    if (hand.landmarks[0]) {
      const isLeft = hand.handedness[0]?.[0]?.categoryName === "Left";
      features.set(handFeatures(hand.landmarks[0], isLeft, source.width / source.height), N_BLENDSHAPES);
    }
    return features;
  }

  close() {
    this.face?.close();
    this.hand?.close();
    this.face = this.hand = null;
  }
}

/**
 * Owns the camera and the loop.
 *
 *   const mirror = new CatMemeMirror({ assetBase: "catmeme/", canvas, onFrame });
 *   await mirror.start();   // asks for the camera
 *   mirror.stop();          // releases it
 *
 * canvas receives the mirrored preview. onFrame gets
 * { shown, probs, face, hand } where shown is a class name or "default".
 * onEnd fires if the camera goes away by itself (unplugged, permission revoked).
 */
export class CatMemeMirror {
  // Inference blocks the page for ~35 ms a frame on a laptop GPU. This leaves
  // room for scrolling and animation; smoothing then spans about half a second.
  static MAX_FPS = 20;

  constructor({ assetBase, canvas, onFrame, onEnd = () => {}, onStage = () => {} }) {
    Object.assign(this, { assetBase, canvas, onFrame, onEnd, onStage });
    this.run = 0; // bumped by stop(), so a slow start() can tell it was cancelled
  }

  /** Resolves true once running, false if stop() was called meanwhile. */
  async start() {
    this.stop();
    const run = this.run;
    const cancelled = () => run !== this.run;
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new DOMException("no camera API (needs https or localhost)", "NotSupportedError");
    }
    try {
      this.onStage("camera");
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      });
      if (cancelled()) { stream.getTracks().forEach((t) => t.stop()); return false; }
      this.stream = stream;
      stream.getVideoTracks()[0].addEventListener("ended", () => {
        if (!cancelled()) { this.stop(); this.onEnd(); }
      });
      const video = this.video = document.createElement("video");
      video.muted = video.playsInline = true;
      video.srcObject = stream;
      await video.play();
      if (cancelled()) return false;

      this.onStage("model");
      await this.#load();
      if (cancelled()) return false;
    } catch (e) {
      if (cancelled()) return false;
      this.stop();
      throw e;
    }
    this.decider = new Decider(this.model);
    this.#loop(run);
    return true;
  }

  /** Turns the camera off. The loaded model is kept so a restart is instant. */
  stop() {
    this.run++;
    cancelAnimationFrame(this.raf);
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.video) this.video.srcObject = null;
    this.stream = this.video = null;
    this.canvas.getContext("2d").clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  /** Loads once. A failed load is forgotten, so the next start() retries. */
  #load() {
    this.loading ??= (async () => {
      const r = await fetch(new URL("model.json", new URL(this.assetBase, document.baseURI)));
      if (!r.ok) throw new Error(`model.json: HTTP ${r.status}`);
      this.model = new Model(await r.json());
      this.extractor = await FeatureExtractor.create(this.assetBase)
        .catch(() => FeatureExtractor.create(this.assetBase, { delegate: "CPU" }));
    })().catch((e) => { this.loading = null; throw e; });
    return this.loading;
  }

  #loop(run) {
    const ctx = this.canvas.getContext("2d");
    let last = -Infinity, lastVideoTime = -1;
    const tick = (now) => {
      if (run !== this.run) return;
      this.raf = requestAnimationFrame(tick);
      const v = this.video;
      if (now - last < 1000 / CatMemeMirror.MAX_FPS - 4 || v.currentTime === lastVideoTime || !v.videoWidth) return;
      last = now;
      lastVideoTime = v.currentTime;
      if (this.canvas.width !== v.videoWidth) this.canvas.width = v.videoWidth;
      if (this.canvas.height !== v.videoHeight) this.canvas.height = v.videoHeight;
      ctx.setTransform(-1, 0, 0, 1, this.canvas.width, 0);
      ctx.drawImage(v, 0, 0);
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      let features;
      try {
        features = this.extractor.process(this.canvas, now);
      } catch (e) {
        this.stop();
        this.onEnd(e);
        return;
      }
      const shown = this.decider.update(features && this.model.predict(features));
      this.onFrame({ shown, probs: this.decider.smoothed, face: !!features, hand: features?.[N_BLENDSHAPES] === 1 });
    };
    this.raf = requestAnimationFrame(tick);
  }
}
