import {
  ScanSearch,
  Trees,
  Clock3,
  ChartNoAxesColumn,
  Cpu,
} from "lucide-react";

import FeedbackPanel from "./FeedbackPanel.jsx";

export default function DetectionResult({ prediction = null }) {
  const hasPrediction = Boolean(
    prediction?.id && prediction?.status === "completed",
  );

  const metrics = [
    {
      label: "Detected Palms",
      value:
        hasPrediction && Number.isFinite(prediction.detectedPalms)
          ? prediction.detectedPalms
          : "—",
      icon: Trees,
    },
    {
      label: "Estimated Yield",
      value:
        hasPrediction && prediction.estimatedYield != null
          ? prediction.estimatedYield
          : "—",
      icon: ChartNoAxesColumn,
    },
    {
      label: "Inference Time",
      value:
        hasPrediction && Number.isFinite(prediction.inferenceTimeMs)
          ? `${prediction.inferenceTimeMs} ms`
          : "—",
      icon: Clock3,
    },
  ];

  return (
    <div className="uav-results">
      {/* MODEL STATUS */}
      <div className="uav-results-status">
        <span className="uav-status-dot" />

        <span>
          {hasPrediction ? "Analysis Completed" : "Model Not Connected"}
        </span>
      </div>

      {/* RESULTS CANVAS */}
      <div className="uav-results-canvas">
        {hasPrediction && prediction.resultImageUrl ? (
          <img
            src={prediction.resultImageUrl}
            alt="AI detection result"
            style={{
              display: "block",
              width: "100%",
              maxHeight: 400,
              objectFit: "contain",
            }}
          />
        ) : (
          <div className="uav-results-empty">
            <div className="uav-result-icon">
              <ScanSearch size={34} />
            </div>

            <h3>AI Detection Preview</h3>

            <p>
              The processed image with bounding boxes or segmentation masks will
              appear here after model integration.
            </p>
          </div>
        )}
      </div>

      {/* METRICS */}
      <div className="uav-metrics">
        {metrics.map((metric) => {
          const Icon = metric.icon;

          return (
            <div className="uav-metric" key={metric.label}>
              <Icon size={19} />

              <span>{metric.label}</span>

              <strong>{metric.value}</strong>
            </div>
          );
        })}
      </div>

      {/* MODEL NOTICE */}
      {!hasPrediction && (
        <div className="uav-model-notice">
          <Cpu size={18} />

          <p>
            AI inference is currently unavailable. Connect the detection API
            when the model is finalized.
          </p>
        </div>
      )}

      {/* PREDICTION FEEDBACK */}
      <FeedbackPanel
        key={prediction?.id || "no-prediction"}
        prediction={prediction}
      />
    </div>
  );
}
