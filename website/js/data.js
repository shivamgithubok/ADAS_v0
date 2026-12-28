/* Technical content for the ADAS cluster walkthrough.
   Unknowns stay as placeholders rather than invented specifics. */

window.ADAS = {
  nodes: {
    source: {
      title: "Input sources",
      layer: "ingest",
      file: "src/ui/worker.py · open_capture()",
      role: "Opens a video file, USB/V4L2 camera, Jetson CSI camera, or an arbitrary GStreamer pipeline. Live cameras retry if the device drops.",
      inputs: "CLI: --video, --camera 0 | csi | gst:<pipeline>",
      outputs: "BGR frames into InferenceWorker",
      notes: "USB capture requests 1280×720 MJPG. CSI needs OpenCV built with GStreamer (setup.sh --system-opencv).",
    },
    sim: {
      title: "SimulationWorker",
      layer: "ingest",
      file: "src/ui/sim_source.py",
      role: "60-second scripted scenario that emits the same frame_processed signal as live perception. LDW/FCW still run through the real AdasWarningTracker.",
      inputs: "--sim",
      outputs: "Synthetic lanes, objects, CIPO, speed",
      notes: "Used for demos, --screenshots, and cluster logic without TensorRT engines.",
    },
    speed: {
      title: "Speed source",
      layer: "ingest",
      file: "src/utils/speed_source.py",
      role: "Supplies ego speed for LDW/FCW arming, dash scroll, and time-headway. Independent of TensorRT availability.",
      inputs: "--speed auto | json | none | fixed:65mph | obd[:port]",
      outputs: "speed_mps per frame",
      notes: "LDW arms above 25 mph; FCW above 15 mph. auto uses a per-frame JSON log (Garmin HUD OCR) when present.",
    },
    laneview: {
      title: "OpenLane road warp",
      layer: "perception",
      file: "src/utils/openlane_view.py · src/inference/lane_preprocess.py",
      role: "Rebuilds the dashcam frame so the road matches the OpenLane training camera, then prepares the 480×360 NCHW tensor and mask.",
      inputs: "Source BGR frame + ground calibration",
      outputs: "img (1×3×360×480), mask (1×1×360×480)",
      notes: "Lane P stays locked to OpenLane extrinsics. Sky crop of 20% remains the fallback CameraTransform path documented in MANUAL.md.",
    },
    lanes: {
      title: "Anchor3DLane TensorRT",
      layer: "perception",
      file: "models/anchor3dlane_raw.engine · src/inference/postprocess.py",
      role: "3D lane proposals. Engine I/O: img + mask → reg_proposals (1×4431×86) and anchors (1×4431×65).",
      inputs: "Preprocessed lane tensors",
      outputs: "Filtered 3D lane polylines with category logits",
      notes: "FP16 engine built on-device. Lateral X is unscaled by LANE_X_SCALE before geometry gates.",
    },
    road: {
      title: "RoadStateEstimator",
      layer: "track",
      file: "src/tracking/road_state.py · lane_world.py · lane_association.py",
      role: "Temporal lane tracks, ego-centred LaneWorld slots (−2…+2), and a fail-closed corridor snapshot: CONFIRMED, PREDICTED, or UNKNOWN.",
      inputs: "Raw lane proposals, dt, speed",
      outputs: "visual_lanes, safety lanes, ego_left/right, lane_world",
      notes: "CIPO and LDW consume the validated corridor. Immediate visual lanes are for drawing continuity only.",
    },
    yolo: {
      title: "YOLOv8 + ByteTrack",
      layer: "perception",
      file: "src/inference/object_detector.py · bytetrack_lowfps.yaml",
      role: "Vehicle detection at imgsz 640. Also classifies traffic lights from the same detector output.",
      inputs: "Full source frame (pycuda context popped so Ultralytics can use the GPU)",
      outputs: "Vehicle boxes, track IDs, traffic-light state",
      notes: "Ego-hood boxes are dropped. Missing engine: detector is skipped and the cluster reports vehicles off.",
    },
    cipo: {
      title: "CIPOTracker",
      layer: "track",
      file: "src/inference/cipo_tracker.py · src/utils/ground_gate.py",
      role: "Ground-plane ranging, constant-velocity Kalman coast, and closest-in-path object selection against the ego corridor.",
      inputs: "YOLO detections, safety lanes, LaneWorld, ground calibration",
      outputs: "processed_objs, cipo_obj, cipo_status",
      notes: "Lane geometry uses OpenLane P. Object ranging uses measured/generic ground calibration, retunable from UI pitch/height sliders.",
    },
    isa: {
      title: "Signs + LPRNet + ISA",
      layer: "perception",
      file: "traffic_sign_detector.py · lprnet.py · speed_limit_tracker.py",
      role: "YOLO11n traffic signs every 4th frame; LPRNet OCR on speed-limit plates (48×96); SpeedLimitTracker confirms the posted limit.",
      inputs: "Source frame",
      outputs: "ISA snapshot: posted limit, confirmation state",
      notes: "LPRNet mph wins when OCR returns a limit; YOLO class digits remain the fallback.",
    },
    warn: {
      title: "LDW / FCW",
      layer: "adas",
      file: "src/inference/ldw_fcw.py",
      role: "Level-0 warning decisions. LDW uses lookahead gap to ego lines; FCW uses TTC and range on the CIPO lead.",
      inputs: "Ego lines, road status, CIPO, speed, nearby objects",
      outputs: "ldw, fcw, ttc, obj, priority",
      notes: "FCW TTC 2.7 s; FCW+ TTC 1.4 s or range < 8 m. This module decides warnings; threat.py only decides how they are drawn.",
    },
    plan: {
      title: "Advisory planner",
      layer: "adas",
      file: "src/planning/",
      role: "Safe-path suggestion drawn for the driver. Default: IDM + MOBIL + Frenet. Alternate: K-means template cost map. Never steers or brakes.",
      inputs: "LaneWorld, tracked objects, speed, optional scene context",
      outputs: "PlanResult (path, decision, explain, level)",
      notes: "ADAS_PLANNER=0 disables. ADAS_PLANNER_KIND=behavior|templates. Cluster key P toggles the path band. Template toggle is currently parked in the cluster UI.",
    },
    qwen: {
      title: "Qwen-Drive bridge",
      layer: "adas",
      file: "src/planning/qwen_drive/",
      role: "Optional localhost client. Background thread posts a clip or file path to a Thor server and adapts trajectories into PlanResult.",
      inputs: "Front frames or video path, ego speed, nav",
      outputs: "PlanResult that can replace the local planner output",
      notes: "Default http://127.0.0.1:8000. ADAS_QWEN=0 leaves the local planner only. A dead server only changes the status line.",
    },
    threat: {
      title: "ThreatAssessor",
      layer: "display",
      file: "src/adas/threat.py",
      role: "Maps perception into green/yellow/red per object, lane-line states, one banner, and one audio cue. Hysteresis prevents flicker.",
      inputs: "Objects, CIPO, LDW/FCW snapshot, speed, dt",
      outputs: "Threat map consumed by the HUD and 3D scene",
      notes: "THW 2.0/1.0 s, TTC 4.0/2.6 s, downgrade hold 0.5 s, red min hold 1.0 s. Unit-tested in tests/test_threat.py.",
    },
    ctrl: {
      title: "ClusterController",
      layer: "display",
      file: "src/ui/cluster_app.py",
      role: "Qt glue: receives frame_processed, runs threat + planner fallback, drives the 3D scene, camera tile, earcons, and the hud map.",
      inputs: "Worker signal (12-tuple)",
      outputs: "cluster.hud, image://camera, BevSceneDriver updates",
      notes: "Same controller for InferenceWorker and SimulationWorker.",
    },
    qml: {
      title: "Cluster.qml",
      layer: "display",
      file: "src/ui/qml/Cluster.qml · BevScene.qml",
      role: "GPU instrument cluster: speed, telltales, 3D traffic scene, front camera, banners, trip/FPS/latency. Authored at 1920×976 and scaled.",
      inputs: "context property cluster.hud",
      outputs: "Driver display (Qt Quick + Qt Quick 3D, OpenGL RHI)",
      notes: "Colour is reserved for state: green/yellow/red threat, cyan information, orange degraded. Classic widget UI remains via --ui classic.",
    },
  },

  edges: [
    ["source", "laneview"],
    ["source", "yolo"],
    ["source", "isa"],
    ["source", "speed"],
    ["sim", "ctrl"],
    ["speed", "road"],
    ["speed", "warn"],
    ["laneview", "lanes"],
    ["lanes", "road"],
    ["yolo", "cipo"],
    ["road", "cipo"],
    ["road", "warn"],
    ["cipo", "warn"],
    ["road", "plan"],
    ["cipo", "plan"],
    ["source", "qwen"],
    ["warn", "threat"],
    ["cipo", "threat"],
    ["isa", "threat"],
    ["plan", "ctrl"],
    ["qwen", "ctrl"],
    ["threat", "ctrl"],
    ["ctrl", "qml"],
  ],

  workflow: [
    {
      id: "ingest",
      title: "Ingest a frame",
      file: "InferenceWorker.run()",
      summary: "Read the next BGR frame from file or camera. Live sources measure wall-clock dt; files use container timestamps. Speed is observed even if engines failed to load.",
      detail: [
        "Live camera miss: retry open once per second rather than emitting blank frames.",
        "File EOF: rewind, reset lane draw and planner, keep the UI alive.",
        "Simulation bypasses this path and emits the same signal contract.",
      ],
      code: "cap, live = open_capture(path)\nret, frame = cap.read()\nspeed_src.observe(frame, frame_i)\nspeed_mps = speed_src.get_mps(frame_i)",
    },
    {
      id: "lanes",
      title: "3D lanes",
      file: "OpenLaneView → TensorRT → postprocess",
      summary: "Warp the road into the training camera, run Anchor3DLane, decode proposals, then update RoadStateEstimator.",
      detail: [
        "Engine tensors: img 1×3×360×480 and mask 1×1×360×480.",
        "Outputs: reg_proposals 1×4431×86, anchors 1×4431×65.",
        "Road state is fail-closed: CONFIRMED, PREDICTED, or UNKNOWN.",
      ],
      code: "img, mask, _, xform, meta = preprocess_frame(frame, lane_view)\ntrt_context.execute_async_v3(stream.handle)\nraw, scores = postprocess_onnx_output(h_reg_proposals)\nroad = road_state_estimator.update(raw, dt, speed_mps)",
    },
    {
      id: "objects",
      title: "Vehicles and CIPO",
      file: "YOLO → CIPOTracker",
      summary: "Pop the lane CUDA context, detect and track vehicles, then associate them to lanes and pick the closest in-path object.",
      detail: [
        "A second TensorRT runtime deadlocks if the lane pycuda context stays current — the worker pops it around YOLO/sign inference.",
        "Range is monocular ground-plane estimation; accuracy depends on calibration.",
        "Tracks coast on a constant-velocity model when YOLO misses.",
      ],
      code: "cuda_ctx.pop()\ndets = detector.detect(frame)\ncuda_ctx.push()\nobjs, cipo = tracker.process_detections(dets, safety_lanes, lane_world=...)",
    },
    {
      id: "isa",
      title: "Posted speed limit",
      file: "signs every 4 frames → LPRNet → ISA",
      summary: "Detect traffic signs, OCR US speed-limit plates, and confirm a posted limit before the cluster treats it as active.",
      detail: [
        "Sign inference is decimated (_sign_every = 4) to protect frame time.",
        "LPRNet input is fixed 48×96.",
        "ISA confirmation requires repeated hits (confirm_hits=3).",
      ],
      code: "if frame_i % 4 == 0:\n    sign_dets = sign_detector.detect(frame)\n    annotate_speed_dets(frame, sign_dets, lpr)\nisa.update(sign_dets, ran_infer=True)",
    },
    {
      id: "warn",
      title: "LDW / FCW decisions",
      file: "AdasWarningTracker.update()",
      summary: "Compute lane-departure and forward-collision status from the validated corridor, CIPO, and ego speed. Nearby-object alert covers adjacent traffic.",
      detail: [
        "LDW needs CONFIRMED road state and speed above 25 mph.",
        "FCW uses TTC; FCW+ is TTC < 1.4 s or range < 8 m.",
        "Priority inside the tracker: FCW+ > FCW > OBJ > LDW.",
      ],
      code: "alerts = warnings.update(\n    ego_left, ego_right, road_status,\n    cipo_obj, cipo_status, speed_mps, dt, objects)",
    },
    {
      id: "plan",
      title: "Advisory path",
      file: "planner.update() · optional Qwen-Drive",
      summary: "Local planner proposes a keep/slow/brake/lane path. If Qwen-Drive returns a fresh plan, it replaces the local PlanResult for display.",
      detail: [
        "Default planner is behaviour: IDM following, MOBIL lane-change advice, Frenet path.",
        "Template planner scores K-means trajectories on a hand-built cost map.",
        "Qwen runs on a background thread so the perception loop only drops the latest frame.",
      ],
      code: "plan = planner.update(lane_world, objs, speed_mps, dt)\nqwen.note_live(frame, speed_mps)\nif qwen.current_plan(): plan = qwen.current_plan()",
    },
    {
      id: "emit",
      title: "Emit to the UI thread",
      file: "frame_processed signal",
      summary: "Annotate the front camera, pack perception into the Qt signal, and hand off to ClusterController.on_frame.",
      detail: [
        "Signal payload: RGB frame, proposals, objects, CIPO, status, corridor, FPS, latency, speed, dt, alerts dict.",
        "alerts carries ISA, road status, model caps, plan, lane_world, traffic light.",
        "Lane paint and planned-path overlays are independently toggleable.",
      ],
      code: "frame_processed.emit(\n    frame_rgb, proposals, objs, cipo, status,\n    left_3d, right_3d, fps, latency_ms,\n    speed_mps, source_dt, alerts)",
    },
    {
      id: "cluster",
      title: "Threat, scene, cluster",
      file: "ThreatAssessor → BevSceneDriver → Cluster.qml",
      summary: "Assess threat with hysteresis, update the 3D scene, refresh the camera provider, and publish one hud map to QML.",
      detail: [
        "One banner and one sound at a time; highest priority wins.",
        "Escalation is immediate; de-escalation waits 0.5 s; red holds at least 1 s.",
        "During any red alert, non-driving chrome dims to 40%.",
      ],
      code: "threat = assessor.update(objs, cipo, status, alerts, speed, dt)\nbev.update(...)\ncamera.set_frame(rgb)\nhud = { speed, limit, banner, telltales, fps, ... }",
    },
  ],

  components: [
    {
      group: "perception",
      title: "Anchor3DLane runtime",
      path: "src/ui/worker.py",
      body: "Loads models/anchor3dlane_raw.engine with system TensorRT and PyCUDA. TensorRT runtimes are retained for process lifetime because destroying them can block the next createInferRuntime on this Jetson.",
    },
    {
      group: "perception",
      title: "Lane post-process and categories",
      path: "src/inference/postprocess.py · lane_category.py",
      body: "Softmax over category logits, confidence gate, far-anchor clip, geometry filter, NMS in metres. Category IDs feed line-type voting (dashed / solid / yellow / curb) for the planner.",
    },
    {
      group: "tracking",
      title: "LaneWorld",
      path: "src/tracking/lane_world.py",
      body: "Ego-centred boundary slots that keep identity through detector re-locks. Shared road shape s(y) = c1 y + c2 y² + c3 y³. Lane change is declared only after a boundary crosses the car centre with dwell, so labels shift without the world jumping.",
    },
    {
      group: "tracking",
      title: "CIPO and ground gate",
      path: "src/inference/cipo_tracker.py · src/utils/ground_gate.py",
      body: "Projects the vehicle contact point onto the ground plane, gates implausible hits, assigns lane index via ObjectLaneAssigner, and selects the closest in-path object. Kalman coast covers short misses.",
    },
    {
      group: "adas",
      title: "Threat assessment",
      path: "src/adas/threat.py",
      body: "Display policy only. Longitudinal threat uses time headway, TTC, and closing speed. Lateral threat uses adjacent-lane range, cut-in vx, and LDW toward an occupied lane. Over-limit uses display-unit margins of 2 and 10.",
    },
    {
      group: "adas",
      title: "Behaviour planner",
      path: "src/planning/behavior_planner.py",
      body: "TrackFilter trusts mature tracks. Per-lane IDM acceleration, MOBIL incentive/safety, then a quintic Frenet path to the chosen lane centre. PlanResult.explain is a one-line reason string. Rear of neighbour lanes is not visible, so lane-change advice never claims the rear is clear.",
    },
    {
      group: "adas",
      title: "Template planner",
      path: "src/planning/planner.py · templates.py · cost_map.py",
      body: "Samples trajectories per speed bin, K-means to 48 templates, scores each point against road and predicted obstacles, then adds comfort, progress, and consistency. Cheapest template is the path; cheap ones form the safe driving area.",
    },
    {
      group: "ui",
      title: "3D scene driver",
      path: "src/ui/bev_quick3d.py · src/ui/qml/BevScene.qml",
      body: "Converts LaneWorld and traffic into GLB vehicles, lane ribbons, gap band, chevrons, and a distance tag. Cluster traffic is a neutral grey material so threat tint reads; ego keeps its own materials.",
    },
    {
      group: "ui",
      title: "Cluster controller and earcons",
      path: "src/ui/cluster_app.py",
      body: "CameraProvider serves image://camera. AlertAudio synthesizes WAV earcons into ~/.cache/adas_cluster/earcons/. Lane-departure tones are panned to the departing side. SoC temperature is polled for the status bar.",
    },
    {
      group: "deploy",
      title: "Setup and engines",
      path: "setup.sh · deploy/adas-cluster.service",
      body: "Detect-and-adapt Jetson setup: CUDA ≤ driver, system TensorRT, venv with system site packages, FP16 engines built on the Orin. systemd user unit starts the cluster full screen on the graphical session.",
    },
  ],

  demos: [
    {
      src: "assets/cluster/01_cruise.png",
      title: "Cruise",
      text: "Lead vehicle at a safe gap. Green band and distance tag. FCW and LDW armed.",
    },
    {
      src: "assets/cluster/02_closing_fast.png",
      title: "Closing fast",
      text: "Yellow band, time gap and closing speed, flowing chevrons toward the lead.",
    },
    {
      src: "assets/cluster/03_brake.png",
      title: "Imminent collision",
      text: "Solid BRAKE banner, red vehicle and band, red vignette. Highest-priority alert.",
    },
    {
      src: "assets/cluster/04_lane_departure.png",
      title: "Lane departure",
      text: "Departing line turns red, ego drifts toward it, LDW telltale Warning.",
    },
    {
      src: "assets/cluster/05_vehicle_alongside.png",
      title: "Vehicle alongside",
      text: "Drifting toward an occupied adjacent lane. That vehicle turns red.",
    },
    {
      src: "assets/cluster/06_over_limit.png",
      title: "Over the posted limit",
      text: "Limit plate outline yellow, then red. One tone per limit change.",
    },
  ],

  mermaid: {
    system: `flowchart TB
  V[Video / USB / CSI] --> L[Anchor3DLane TRT]
  V --> Y[YOLOv8 + ByteTrack]
  V --> I[Signs + LPRNet]
  SP[Speed source] --> R
  L --> R[RoadStateEstimator]
  Y --> C[CIPOTracker]
  R --> C
  I --> ISA[ISA tracker]
  R --> W[LDW / FCW]
  C --> W
  R --> P[Advisory planner]
  C --> P
  V --> Q[Qwen-Drive bridge]
  W --> T[ThreatAssessor]
  C --> T
  ISA --> T
  T --> CC[ClusterController]
  P --> CC
  Q --> CC
  S[SimulationWorker] --> CC
  CC --> UI[Cluster.qml]`,
    pipeline: `sequenceDiagram
  participant Cap as Capture
  participant W as InferenceWorker
  participant TRT as TensorRT engines
  participant RS as Road / CIPO / ISA
  participant AD as LDW FCW Planner
  participant UI as ClusterController
  Cap->>W: BGR frame + dt
  W->>W: speed_src.observe
  W->>TRT: lane 480x360
  TRT-->>W: proposals
  W->>RS: RoadStateEstimator.update
  W->>TRT: YOLO / signs (context popped)
  TRT-->>W: boxes + sign dets
  W->>RS: CIPO + ISA
  W->>AD: warnings + plan
  W-->>UI: frame_processed
  UI->>UI: ThreatAssessor + BEV + hud`,
    qwen: `sequenceDiagram
  participant Loop as Perception loop
  participant Br as QwenDriveBridge
  participant S as Thor server :8000
  Loop->>Br: note_live(frame, speed)
  Note over Br: sample every 0.5 s, keep 4 frames
  Br->>S: GET /health
  S-->>Br: ok / down
  Br->>S: POST /predict multipart clip
  S-->>Br: reasoning + trajectories
  Br->>Br: qwen_to_plan()
  Loop->>Br: current_plan()
  Br-->>Loop: PlanResult or stale hold`,
  },
};
