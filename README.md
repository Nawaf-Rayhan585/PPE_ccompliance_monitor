# AI PPE Compliance Monitor

<img width="1806" height="1016" alt="image" src="https://github.com/user-attachments/assets/7130849e-36e7-4a59-a3cb-ccd4d7a3fa4a" />


Small, reusable computer-vision demo that detects PPE compliance (hardhat,
safety vest) in images and videos using a pretrained Ultralytics YOLO model.

This is a **demo/prototype**, not a certified safety system. It does not
claim 100% accuracy. When the model can't confidently link a PPE item to a
person, the result is marked `UNKNOWN` instead of a false violation.

---

## 1. Get a PPE model file (one-time setup)

This project does **not** train or ship a model. You need a pretrained
`.pt` YOLO file with PPE classes (Person, Hardhat, NO-Hardhat, Safety Vest,
NO-Safety Vest — extra classes are fine, they're just ignored).

Good free options (search and download the `best.pt` / weights file):

- Roboflow "Construction Site Safety" dataset — pretrained YOLOv8 weights
  are shared in several public GitHub repos (search
  `construction site safety ppe yolov8 best.pt` on GitHub).
- Any YOLOv8/YOLO11 model card on Hugging Face trained on a hardhat + vest
  dataset.

Once downloaded:

1. Create a `models/` folder in this project (already included).
2. Put the file inside, e.g. `models/ppe.pt`.
3. Make sure `.env` has `MODEL_PATH=models/ppe.pt` (or `/models/ppe.pt`
   for Docker).

If your model's class names are different (e.g. `"Helmet"` instead of
`"Hardhat"`), just edit the `CLASS_MAP` dictionary at the top of
`utils.py` — nothing else in the app needs to change.

---

## 2. Run with Docker (recommended)

```bash
cp .env.example .env
# put your model at models/ppe.pt first (see step 1)

docker compose up --build
```

Open: **http://localhost:8501**

The model file is mounted as a volume (`./models` → `/models`), so it is
**not** baked into the image — swap models anytime without rebuilding.

---

## 3. Run locally without Docker

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# edit .env -> MODEL_PATH=models/ppe.pt

streamlit run app.py
```

Open: **http://localhost:8501**

---

## 4. Using the app

1. Pick **Image** or **Video** in the sidebar.
2. Set the **Confidence Threshold** (default 0.50). Lower = more
   detections but more false positives. Higher = stricter, fewer
   detections.
3. Upload a file.
4. View:
   - People Detected / Compliant / Violations / Unknown
   - Violation breakdown (No Hardhat / No Safety Vest)
   - Violation events list
   - Download the full result as JSON

For video, an on-screen overlay shows live PERSONS / COMPLIANT /
VIOLATIONS / FPS, plus a per-person box with status and confidence
(e.g. `Person #04 — NO HARDHAT — Confidence: 91%`).

---

## 5. Testing checklist

Try these to sanity-check the system:

1. **Image, everyone compliant** — workers wearing hardhat + vest →
   expect all `COMPLIANT`, 0 violations.
2. **Image, missing helmet** — one worker with no hardhat → expect
   `NO_HARDHAT` for that person only, others unaffected.
3. **Image, missing vest** — same idea for `NO_SAFETY_VEST`.
4. **Image, multiple workers, mixed** — confirms PPE items are matched
   to the *correct* person, not just applied to everyone.
5. **Video with violations** — confirms frame-by-frame processing,
   overlay, and frame-skip performance setting all work.

Accepted formats: `.jpg`, `.jpeg`, `.png`, `.mp4`, `.avi`, `.mov`
(`.avi`/`.mov` are read fine by OpenCV; output video is always written
as `.mp4`).

---

## 6. Project structure

```
ppe-monitor/
├── app.py              # Streamlit dashboard
├── detector.py          # Loads YOLO model, runs inference
├── compliance.py        # Person <-> PPE association + compliance rules
├── video_processor.py   # Frame-by-frame video loop, overlay drawing
├── utils.py              # Class-name mapping, IoU, JSON helpers
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── models/               # put your .pt model file here (gitignored)
└── README.md
```

---

## 7. Known limitations

- Accuracy depends entirely on the pretrained model you provide — this
  is not a custom-trained, client-specific model.
- Video person IDs are per-frame, not tracked across frames (no
  persistent ID tracking). Good enough for a live overlay demo, not
  for unique-person counting over time.
- Association between a person and nearby PPE items is done with
  IoU/distance heuristics, not full pose estimation — in dense crowds
  it can occasionally mark a result `UNKNOWN` rather than guess wrong.
- No email/SMS/push alerting — violations are shown in the UI and in
  the downloadable JSON only.
