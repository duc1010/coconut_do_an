import { useState } from "react";
import {
  MessageSquare,
  Star,
  Send,
  CheckCircle2,
  Clock3,
  ClipboardList,
  Cpu,
  ThumbsUp,
} from "lucide-react";

import { getFeedback, saveFeedback } from "../services/storage.js";

const categories = [
  "User Interface",
  "Upload Experience",
  "Navigation",
  "Application Performance",
  "Other",
];

export default function Feedback() {
  const [records, setRecords] = useState(() => getFeedback());

  const [rating, setRating] = useState(0);

  const [category, setCategory] = useState("User Interface");

  const [comment, setComment] = useState("");

  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  // Calculate average rating
  const validRatings = records.filter(
    (item) =>
      Number.isFinite(Number(item.rating)) &&
      Number(item.rating) >= 1 &&
      Number(item.rating) <= 5,
  );

  const averageRating =
    validRatings.length > 0
      ? (
          validRatings.reduce((sum, item) => sum + Number(item.rating), 0) /
          validRatings.length
        ).toFixed(1)
      : "—";

  // Submit feedback
  function handleSubmit(event) {
    event.preventDefault();

    setMessage("");
    setError("");

    // Rating is required
    if (rating === 0) {
      setError("Please select a rating.");
      return;
    }

    // Comment is optional
    const record = {
      id: crypto.randomUUID(),
      feedbackType: "application",
      rating: rating,
      category: category,
      comment: comment.trim(),
      createdAt: new Date().toISOString(),
    };

    try {
      saveFeedback(record);

      // Refresh feedback history
      setRecords(getFeedback());

      // Reset form
      setRating(0);
      setCategory("User Interface");
      setComment("");

      setMessage("Thank you! Your feedback has been submitted successfully.");
    } catch (err) {
      setError("Unable to save feedback. Please try again.");
    }
  }

  // Format date
  function formatDate(value) {
    if (!value) return "—";

    const date = new Date(value);

    return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString();
  }

  return (
    <div className="feedback-page">
      {/* PAGE HEADER */}
      <div className="feedback-heading">
        <div>
          <div className="eyebrow">COCONUTVISION / USER FEEDBACK</div>

          <h1>Feedback Center</h1>

          <p className="muted">
            Share your experience and help us improve the CoconutVision
            platform.
          </p>
        </div>

        <div className="feedback-heading-badge">
          <MessageSquare size={17} />
          User Experience
        </div>
      </div>

      {/* STATISTICS */}
      <div className="feedback-stats">
        {/* Total Feedback */}
        <div className="feedback-stat-card">
          <div className="feedback-stat-icon green">
            <MessageSquare size={21} />
          </div>

          <span>Total Feedback</span>

          <strong>{records.length}</strong>

          <small>Recorded responses</small>
        </div>

        {/* Average Rating */}
        <div className="feedback-stat-card">
          <div className="feedback-stat-icon yellow">
            <Star size={21} />
          </div>

          <span>Average Rating</span>

          <strong>{averageRating}</strong>

          <small>Out of 5 stars</small>
        </div>

        {/* AI Prediction Reviews */}
        <div className="feedback-stat-card">
          <div className="feedback-stat-icon blue">
            <ClipboardList size={21} />
          </div>

          <span>Prediction Reviews</span>

          <strong>—</strong>

          <small>Waiting for AI integration</small>
        </div>
      </div>

      {/* MAIN CONTENT */}
      <div className="feedback-layout">
        {/* SUBMIT FEEDBACK */}
        <section className="feedback-card">
          <div className="feedback-card-heading">
            <div>
              <h2>Submit Your Feedback</h2>

              <p>Rate your experience with our application.</p>
            </div>

            <ThumbsUp size={21} />
          </div>

          <form onSubmit={handleSubmit} className="feedback-form">
            {/* STAR RATING */}
            <div className="feedback-field">
              <label>Overall Experience</label>

              <div className="feedback-stars">
                {[1, 2, 3, 4, 5].map((value) => (
                  <button
                    key={value}
                    type="button"
                    onClick={() => {
                      setRating(value);
                      setError("");
                      setMessage("");
                    }}
                    aria-label={`Rate ${value} stars`}
                    aria-pressed={rating === value}
                    className={
                      value <= rating ? "feedback-star active" : "feedback-star"
                    }
                  >
                    <Star
                      size={31}
                      fill={value <= rating ? "currentColor" : "none"}
                    />
                  </button>
                ))}
              </div>

              <small>
                {rating === 0
                  ? "Select a rating from 1 to 5 stars"
                  : `${rating} out of 5 stars selected`}
              </small>
            </div>

            {/* FEEDBACK CATEGORY */}
            <div className="feedback-field">
              <label htmlFor="feedback-category">Feedback Category</label>

              <select
                id="feedback-category"
                value={category}
                onChange={(event) => setCategory(event.target.value)}
              >
                {categories.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </div>

            {/* OPTIONAL COMMENT */}
            <div className="feedback-field">
              <label htmlFor="feedback-comment">Your Comments (Optional)</label>

              <textarea
                id="feedback-comment"
                placeholder="Share your thoughts (optional)..."
                rows={6}
                maxLength={1000}
                value={comment}
                onChange={(event) => setComment(event.target.value)}
              />

              <small>{comment.length}/1000 characters</small>
            </div>

            {/* ERROR MESSAGE */}
            {error && (
              <div className="feedback-error" role="alert">
                {error}
              </div>
            )}

            {/* SUCCESS MESSAGE */}
            {message && (
              <div className="feedback-success" role="status">
                <CheckCircle2 size={18} />
                {message}
              </div>
            )}

            {/* SUBMIT BUTTON */}
            <button type="submit" className="feedback-submit">
              <Send size={18} />
              Submit Feedback
            </button>
          </form>
        </section>

        {/* FEEDBACK HISTORY */}
        <section className="feedback-card">
          <div className="feedback-card-heading">
            <div>
              <h2>Feedback History</h2>

              <p>Recently submitted feedback</p>
            </div>

            <Clock3 size={21} />
          </div>

          {records.length === 0 ? (
            <div className="feedback-empty">
              <MessageSquare size={42} />

              <h3>No feedback submitted yet</h3>

              <p>Submitted feedback will appear here.</p>
            </div>
          ) : (
            <div className="feedback-record-list">
              {records.map((record, index) => (
                <article key={record.id || index} className="feedback-record">
                  <div className="feedback-record-top">
                    <span className="feedback-category">
                      {record.category || "Application Feedback"}
                    </span>

                    <span className="feedback-record-rating">
                      <Star size={15} fill="currentColor" />
                      {record.rating || "—"}/5
                    </span>
                  </div>

                  {/* Optional comment display */}
                  <p>
                    {record.comment?.trim()
                      ? record.comment
                      : "Star rating only — no written comment"}
                  </p>

                  <small>
                    {formatDate(record.createdAt || record.timestamp)}
                  </small>
                </article>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* AI PREDICTION FEEDBACK */}
      <section className="feedback-ai-notice">
        <div className="feedback-ai-icon">
          <Cpu size={25} />
        </div>

        <div>
          <h3>AI Prediction Feedback</h3>

          <p>
            Thumbs Up / Thumbs Down and Ground Truth correction will be
            available for actual prediction records after model integration.
          </p>
        </div>

        <span>Awaiting Model</span>
      </section>

      {/* STORAGE INFORMATION */}
      <p className="feedback-storage-note">
        Feedback is currently stored locally in this browser. Database
        integration will be added later.
      </p>
    </div>
  );
}
