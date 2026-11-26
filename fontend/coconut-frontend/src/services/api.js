// Integration point for the future FastAPI inference service.
// No fake detection data are generated in the frontend.
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
export async function predict(file, confidence=0.25) {
  const payload = new FormData();
  payload.append('file', file);
  payload.append('confidence', String(confidence));
  const response = await fetch(`${API_BASE_URL}/predict`, {method:'POST',body:payload});
  if(!response.ok) throw new Error(`Prediction failed: ${response.status}`);
  return response.json();
}
