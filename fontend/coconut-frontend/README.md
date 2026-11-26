# Coconut Palm AI - Task 3 Frontend

A React + Vite starter for **Task 3, Stage 1 (UI/UX)** of the coconut UAV capstone project.

## Run

Requirements: Node.js 20.19+ or 22.12+ (compatible with Vite 6).

```bash
npm install
npm run dev
```

Visit the local URL printed by Vite (usually http://localhost:5173).

## Included

- Dashboard
- UAV Analysis: JPG / PNG / MP4 file selection and local preview, confidence slider
- Upload history: metadata saved in browser localStorage (not actual predictions)
- Feedback: basic local feedback
- Placeholder result panel for future inference connection
- API integration stub in `src/services/api.js`

## Still required for Task 3 compliance

- Connect actual CV inference (bounding box / segmentation mask and metrics).
- Persist predictions and associated images/videos securely in backend/database.
- Tie thumbs-up/down to a specific prediction.
- Build an Edit Ground Truth tool (edit box/mask/label, save annotated ground truth).
- Add actual processing/error states once API is integrated, and perform usability testing.
- Backend, model optimization and benchmarking are separate tasks.

## Integration

Copy `.env.example` to `.env` and configure `VITE_API_BASE_URL` when the API exists. The current UI intentionally does not call the model or fabricate results.
