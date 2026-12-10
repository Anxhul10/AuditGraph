import { useId, useState, type FormEvent } from "react";

import type { RecordReviewRequest, ReviewStatus } from "../../api/types";
import { ALLOWED_REVIEW_MOVES, REVIEW_STATUS_LABELS } from "../../format";

/** Records a human review decision. The server enforces allowed moves and stale views. */
export function ReviewForm({
  currentStatus,
  defaultReviewer,
  disabled,
  onSubmit,
}: {
  currentStatus: ReviewStatus;
  defaultReviewer: string;
  disabled: boolean;
  onSubmit: (review: RecordReviewRequest) => Promise<void>;
}) {
  const id = useId();
  const moves = ALLOWED_REVIEW_MOVES[currentStatus];
  const [reviewer, setReviewer] = useState(defaultReviewer);
  const [decision, setDecision] = useState<ReviewStatus>(moves[0]);
  const [comment, setComment] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!reviewer.trim() || !comment.trim()) {
      setError("Enter your name and a comment explaining the decision.");
      return;
    }
    setError(null);
    setSubmitting(true);
    try {
      await onSubmit({
        reviewer: reviewer.trim(),
        decision: moves.includes(decision) ? decision : moves[0],
        expected_status: currentStatus,
        comment: comment.trim(),
      });
      setComment("");
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : String(failure));
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="stack" onSubmit={(event) => void submit(event)} noValidate aria-label="Review decision">
      <div className="form-row">
        <label className="field" htmlFor={`${id}-reviewer`}>
          Reviewer
          <input id={`${id}-reviewer`} value={reviewer} onChange={(e) => setReviewer(e.target.value)} maxLength={100} />
        </label>
        <label className="field" htmlFor={`${id}-decision`}>
          Decision (from {REVIEW_STATUS_LABELS[currentStatus]})
          <select id={`${id}-decision`} value={decision} onChange={(e) => setDecision(e.target.value as ReviewStatus)}>
            {moves.map((move) => (
              <option key={move} value={move}>
                {REVIEW_STATUS_LABELS[move]}
              </option>
            ))}
          </select>
        </label>
      </div>
      <label className="field field--wide" htmlFor={`${id}-comment`}>
        Comment
        <textarea id={`${id}-comment`} value={comment} onChange={(e) => setComment(e.target.value)} maxLength={4000} />
      </label>
      {error ? (
        <p className="form-error" role="alert">
          {error}
        </p>
      ) : null}
      <div>
        <button type="submit" className="button" disabled={disabled || submitting}>
          {submitting ? "Recording…" : "Record decision"}
        </button>
      </div>
      <p className="small muted">
        Reviewer identity is recorded as entered; this deployment has no sign-in yet.
      </p>
    </form>
  );
}
