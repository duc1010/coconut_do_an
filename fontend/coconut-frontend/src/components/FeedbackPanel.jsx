import { useState } from "react";
import {
  ThumbsUp,
  ThumbsDown,
  MessageSquare,
  CheckCircle2,
  AlertCircle,
  Cpu,
  Send,
} from "lucide-react";

const STORAGE_KEY = "coconut_prediction_feedback";

export default function FeedbackPanel({ prediction = null }) {
  const [vote, setVote] = useState("");
  const [comment, setComment] = useState("");
  const [success, setSuccess] = useState("");
  const [error, setError] = useState("");

  // Only real, completed predictions can be reviewed.
  const canReview = Boolean(
    prediction?.id && prediction?.status === "completed",
  );

  function handleVote(value) {
    if (!canReview) return;

    setVote(value);
    setSuccess("");
    setError("");
  }

  function handleSubmit() {
    setSuccess("");
    setError("");

    if (!canReview) {
      setError("No completed prediction is available.");
      return;
    }

    if (!vote) {
      setError("Please select Correct or Incorrect.");
      return;
    }

    const record = {
      id: crypto.randomUUID(),
      predictionId: prediction.id,
      feedbackType: "prediction",
      vote,
      comment: comment.trim(),
      needsGroundTruthCorrection: vote === "incorrect",
      createdAt: new Date().toISOString(),
    };

    try {
      const existing = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");

      if (!Array.isArray(existing)) {
        throw new Error("Invalid feedback data.");
      }

      localStorage.setItem(STORAGE_KEY, JSON.stringify([record, ...existing]));

      setSuccess(
        vote === "incorrect"
          ? "Feedback saved. Ground Truth correction is pending."
          : "Prediction feedback saved successfully.",
      );

      setVote("");
      setComment("");
    } catch {
      setError("Unable to save prediction feedback.");
    }
  }

  return (
    <section className="prediction-feedback">
      {/* HEADER */}
      <div className="prediction-feedback-header">
        <div>
          <div className="prediction-feedback-title">
            <MessageSquare size={19} />
            <h3>Prediction Feedback</h3>
          </div>

          <p>Is the AI detection result accurate?</p>
        </div>

        <span
          className={
            canReview
              ? "prediction-review-badge ready"
              : "prediction-review-badge pending"
          }
        >
          {canReview ? "Ready for Review" : "Awaiting Prediction"}
        </span>
      </div>

      {/* VOTING */}
      <div className="prediction-vote-grid">
        <button
          type="button"
          disabled={!canReview}
          className={`prediction-vote-button ${
            vote === "correct" ? "selected correct" : ""
          }`}
          onClick={() => handleVote("correct")}
          aria-pressed={vote === "correct"}
        >
          <ThumbsUp size={24} />
          <strong>Correct</strong>
          <small>Accurate prediction</small>
        </button>

        <button
          type="button"
          disabled={!canReview}
          className={`prediction-vote-button ${
            vote === "incorrect" ? "selected incorrect" : ""
          }`}
          onClick={() => handleVote("incorrect")}
          aria-pressed={vote === "incorrect"}
        >
          <ThumbsDown size={24} />
          <strong>Incorrect</strong>
          <small>Needs correction</small>
        </button>
      </div>

      {/* NOT CONNECTED */}
      {!canReview && (
        <div className="prediction-feedback-offline">
          <Cpu size={20} />

          <div>
            <strong>AI Model Not Connected</strong>
            <p>
              Prediction feedback will be enabled after a real AI prediction is
              completed.
            </p>
          </div>
        </div>
      )}

      {/* REVIEW FORM */}
      {canReview && (
        <div className="prediction-feedback-form">
          {vote === "incorrect" && (
            <div className="prediction-correction-notice">
              <AlertCircle size={18} />

              <p>
                This result has been marked incorrect. You can edit its Ground
                Truth after the annotation editor is integrated.
              </p>
            </div>
          )}

          <label htmlFor="prediction-comment">
            Additional Comments (Optional)
          </label>

          <textarea
            id="prediction-comment"
            rows={3}
            maxLength={1000}
            value={comment}
            onChange={(event) => setComment(event.target.value)}
            placeholder="Describe any detection errors..."
          />

          <button
            type="button"
            className="prediction-feedback-submit"
            onClick={handleSubmit}
            disabled={!vote}
          >
            <Send size={17} />
            Submit Prediction Feedback
          </button>
        </div>
      )}

      {error && (
        <div className="feedback-error" role="alert">
          {error}
        </div>
      )}

      {success && (
        <div className="feedback-success" role="status">
          <CheckCircle2 size={18} />
          {success}
        </div>
      )}

      <p className="prediction-feedback-note">
        Feedback is linked to a prediction ID and temporarily stored in this
        browser.
      </p>
    </section>
  );
}
