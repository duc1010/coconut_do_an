# Ground Truth video — real Web product batch evaluation

Use the running local Docker application (v4-web-013). From repo root:

    python benchmark/ground_truth_web_batch.py --list
    python benchmark/ground_truth_web_batch.py

The client submits each MP4 to POST /api/jobs, waits for completion, verifies frozen profile and checkpoint hashes, and copies annotated MP4, CSV/JSON/audits/logs beside the input under V4_output/. Web History and all original frame images remain in outputs/. No AI code, model weights, or database schema changes. Optional --include-gallery copies gallery images as well; default compact export avoids copying all frame images. A 5 GiB disk floor is checked before each new upload, not a guarantee against disk exhaustion.

Direct MP4 only, exactly one per folder, filename must match folder. Folder labels like 8mature2young are interpreted as supplied reference counts. Folders with NOTE.txt or ambiguous names (e.g. 4mature_01) are evaluated as review only and excluded from counting MAE/RMSE. Confirm actual labels and remove duplicates before reporting. Do not interpret count error as detection F1 or IDF1. Flower structures and uncertain IDs are separate from confirmed fruit count. Aggregate metrics computed over completed eligible videos, not all attempted videos.

Root outputs: V4_batch_results.csv and V4_count_metrics.json. Per-video output: submission.json (resume), job.json, api_results.json, result.mp4, count_evaluation.json, final_results/, run_metadata/, tracking/, execution/. Use the Web URL in CSV to inspect the original frames. If interrupted, rerun the same command to resume saved job IDs; an ambiguous POST without a saved ID stops rather than resubmitting. If input or profile changes, preserve and rename the old V4_output before starting another experiment. A failed job remains recorded; no automatic retries or deletion. Do not upload manually or change source/weights while the batch is running.

## Low disk option

    python benchmark/ground_truth_web_batch.py --compact-history

After each verified completed job (including saved jobs on resume), compress only raw/detection/annotated preview JPEGs to quality 45, preserving pixel dimensions and paths. Original MP4, rendered MP4, crops, Global ID gallery, CSV/JSON/logs and DB are unchanged. Web frame inspection remains available, but preview detail is lossy. A marker prevents repeated compression on normal resume; per-job bytes saved are recorded. A new job still needs enough temporary disk space to finish before compaction, so the 5 GiB safety floor remains. No automatic deletion of history or inputs. This option changes storage only, not AI results or timing recorded during inference. Keep original inputs for full-resolution evidence.

For a new revision, preserve old per-video V4_output folders and old root CSV/JSON before resubmitting. v4-web-011 requires its own evaluation; old jobs remain in Web History.

Use separate output folders and new Web jobs for 012; old History remains unchanged. Adaptive maturity context is part of 012, not the optional legacy toggle.
