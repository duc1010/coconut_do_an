import { useEffect, useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  FileImage,
  RotateCcw,
  Settings2,
  ShieldAlert,
} from "lucide-react";

import ImageUploader from "../components/ImageUploader.jsx";
import DetectionResult from "../components/DetectionResult.jsx";
import { saveHistory } from "../services/storage.js";

const MAX_SIZE = 100 * 1024 * 1024;

export default function Detection() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [confidence, setConfidence] = useState(0.25);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);

  // Preview file without uploading it to a server.
  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }

    const url = URL.createObjectURL(file);
    setPreview(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  function handleFileChange(selected) {
    setError("");
    setSaved(false);

    if (!selected) {
      setFile(null);
      return;
    }

    const allowedTypes = ["image/jpeg", "image/png", "video/mp4"];

    if (!allowedTypes.includes(selected.type)) {
      setFile(null);
      setError("Invalid file format. Please upload JPG, PNG or MP4.");
      return;
    }

    if (selected.size > MAX_SIZE) {
      setFile(null);
      setError("File size exceeds the 100 MB limit.");
      return;
    }

    setFile(selected);
  }

  function handleSaveUpload() {
    if (!file || saved) return;

    const record = {
      id: crypto.randomUUID(),
      fileName: file.name,
      type: file.type,
      size: file.size,
      uploadedAt: new Date().toISOString(),
      confidence,
      status: "Uploaded (not predicted)",
    };

    try {
      saveHistory(record);
      setSaved(true);
      setError("");
    } catch {
      setError("Unable to save upload history in this browser.");
    }
  }

  function resetAnalysis() {
    setFile(null);
    setPreview("");
    setConfidence(0.25);
    setError("");
    setSaved(false);
  }

  return (
    <div className="uav-page">
      {/* PAGE HEADING */}
      <div className="uav-page-heading">
        <div>
          <div className="eyebrow">COCONUTVISION / AI WORKSPACE</div>

          <h1>UAV Image Analysis</h1>

          <p className="muted">
            Upload aerial imagery and prepare data for coconut palm detection
            and yield estimation.
          </p>
        </div>

        <div className="uav-page-badge">
          <ShieldAlert size={16} />
          AI Offline
        </div>
      </div>

      {/* WORKSPACE */}
      <div className="uav-workspace">
        {/* LEFT: INPUT */}
        <section className="uav-panel">
          <div className="uav-panel-heading">
            <div>
              <h2>Input Data</h2>
              <p>Upload UAV imagery for analysis</p>
            </div>

            <FileImage size={21} />
          </div>

          <ImageUploader file={file} onFileChange={handleFileChange} />

          {error && <div className="uav-error">{error}</div>}

          {/* SETTINGS */}
          <div className="uav-settings">
            <div className="uav-section-title">
              <Settings2 size={18} />
              <h3>Detection Settings</h3>
            </div>

            <div className="uav-slider-top">
              <label htmlFor="confidence">Confidence Threshold</label>

              <strong>{confidence.toFixed(2)}</strong>
            </div>

            <input
              id="confidence"
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={confidence}
              onChange={(e) => {
                setConfidence(Number(e.target.value));
                setSaved(false);
              }}
              className="uav-range"
            />

            <p className="uav-help-text">
              This setting will be passed to the detection model after API
              integration.
            </p>
          </div>

          {/* FILE PREVIEW */}
          <div className="uav-preview-section">
            <h3>Original Preview</h3>

            {file && preview ? (
              <div className="uav-preview">
                {file.type.startsWith("image/") ? (
                  <img src={preview} alt="Original UAV imagery" />
                ) : (
                  <video src={preview} controls preload="metadata" />
                )}
              </div>
            ) : (
              <div className="uav-preview-empty">
                <FileImage size={32} />
                <span>No file selected</span>
              </div>
            )}
          </div>

          {/* ACTIONS */}
          <div className="uav-actions">
            <button
              type="button"
              className="uav-primary-button"
              onClick={handleSaveUpload}
              disabled={!file || saved}
            >
              {saved ? (
                <>
                  <CheckCircle2 size={18} />
                  Upload Recorded
                </>
              ) : (
                <>
                  Save Upload to History
                  <ArrowRight size={18} />
                </>
              )}
            </button>

            <button
              type="button"
              className="uav-secondary-button"
              onClick={resetAnalysis}
            >
              <RotateCcw size={17} />
              Reset
            </button>
          </div>

          <p className="uav-storage-note">
            Only file metadata is saved locally. The original file is not
            uploaded or permanently stored.
          </p>
        </section>

        {/* RIGHT: RESULT */}
        <section className="uav-panel">
          <div className="uav-panel-heading">
            <div>
              <h2>Detection Results</h2>
              <p>AI prediction and visual output</p>
            </div>

            <span className="uav-result-badge">Awaiting Model</span>
          </div>

          <DetectionResult />
        </section>
      </div>
    </div>
  );
}
