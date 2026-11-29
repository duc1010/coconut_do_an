# CoconutVision frontend

React + Vite UI for the final V4 Web product. Requires Node.js 22 and a running backend for actual analysis. It submits recorded MP4 to the FastAPI job API, polls job state, and displays annotated video, counts, gallery, harvest planning, feedback, History and annotation review. No live camera inference or public authentication.

For Docker use the [root README](../../README.md). For native development, from this directory run npm ci and npm run dev; API defaults to local backend via Vite configuration. For a production frontend build run npm run build. Do not launch a native frontend on the same port as Docker. Predictions come from the backend, not fabricated browser data. The old starter description is archived in legacy/docs.
