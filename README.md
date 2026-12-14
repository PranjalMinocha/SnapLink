# SnapLink — Hand Gesture Control

**Live demo: [snaplink-gesture-control.vercel.app](https://snaplink-gesture-control.vercel.app/)**

SnapLink translates hand gestures into volume, scrolling, and silent-mode commands. This repository includes the original Python desktop/Android prototype and a browser adaptation.

## Browser demo

- Real webcam hand tracking runs locally with **MediaPipe Tasks Vision 1.4.0**, replacing the original PyTorch landmark models.
- Pinch and move vertically to change an on-page volume slider. Point upward and move vertically to scroll a reading panel. Hold a closed fist for 650 ms to toggle a simulated phone's silent mode; release before toggling again.
- Controls affect this page only. They do not change system volume, connect to a phone, or play sound. Face authentication and remote device control are omitted.
- Camera frames and landmarks are not uploaded or saved. No microphone is requested. Stop camera releases its tracks; hiding the tab stops camera input too.
- Labeled simulation buttons animate synthetic landmarks through the same gesture engine. They do not run or validate camera inference.
- Model/runtime loading and camera permission have timeouts and useful failure messages. The simulation and manual controls work without the model.

Keep one hand upright and fully visible in good light. Gesture heuristics are orientation-sensitive and are not a universal sign-language recognizer. The browser rules use hand-size-relative motion thresholds, smoothing, stable gesture timing, and a release latch for the fist. These adapt the original rules rather than reproducing its pixel/frame thresholds exactly.

## Run and deploy

Run `python -m http.server 8000 --directory web` from this repository, then open http://localhost:8000. Camera access requires HTTPS or localhost.

On Vercel, import the repository root, framework **Other**, no dependency installation, build command `node --check web/app.js`, output directory `web`. Settings are in `vercel.json`. No backend or API key is needed.

Check JavaScript with `node --check web/app.js`; run the gesture tests with `node --test tests/gestures.test.cjs`. `Check hand tracker` in the UI loads the actual model and performs blank-frame inference without requesting a camera. Camera recognition should also be checked with a real hand on the target device.

## Bundled model and runtime

`web/vendor/` contains the pinned official `@mediapipe/tasks-vision` 1.4.0 browser runtime and its Apache-2.0 LICENSE/NOTICE. `web/models/hand_landmarker.task` is the official float16 Hand Landmarker model, revision 1, from https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task . Asset hashes are recorded in `web/assets.json`. Assets are served by the demo itself; browser inference does not depend on a third-party CDN or an inference API. Initial model/runtime downloads can take time on slow connections.

Reference: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker?tab=Web . Model and runtime licenses are separate from this project's MIT license.

## Original Python prototype

`src/util/gesture_recognizer.py` uses the included BlazePalm and BlazeHand PyTorch weights. `src/script.py` drives desktop volume/scroll/mute through PyAutoGUI after a local face match. `src/snaplink_app/main.py` queues commands in memory; the Android poller uses Termux:API to receive them. These components are retained for local experimentation and are not deployed by the browser demo.

Historical setup instructions are in [docs/ORIGINAL_README.md](docs/ORIGINAL_README.md). Set `SNAPLINK_API_URL` for desktop/phone scripts (defaults to http://127.0.0.1:8000), and `PUSHOVER_USER_KEY` / `PUSHOVER_APP_TOKEN` only if using the original notification endpoint. No notification is sent by the browser demo.

Previously committed notification credentials were removed from the current source. Rotate any still-active credentials; removing them here does not erase Git history. The original face matcher is an experimental DCT similarity check without liveness detection, not secure authentication. The missing-face path now relocks after its grace period. The original unauthenticated command API should remain local until authentication and pairing are implemented.
