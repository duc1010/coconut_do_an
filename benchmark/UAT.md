# UAT and system validation record

Record participant role, date, device, build commit, video, expected and actual result, evidence, pass/fail and issue ID. Do not mark PASS without executing.

| Scenario | Expected | Actual / evidence | Status |
|---|---|---|---|
| Upload MP4 | Job queued and processed | | Not run |
| Invalid upload | Rejected | | Not run |
| Refresh browser | Job remains available | | Not run |
| Video and frames | Consistent labels and IDs | | Not run |
| Global ID gallery | All available representative crops | | Not run |
| Save GT correction | Original predictions unchanged | | Not run |
| Export YOLO | Correct normalized single-class coordinates | | Not run |
| Feedback | Persists after reload | | Not run |
| Worker interruption | Failed after restart | | Not run |
| Two uploads | One worker job at a time | | Not run |
| Docker restart | History and output remain | | Not run |

Compare V1/V2/V3/V3+context on independent labeled videos. Report class F1, detection mAP, count MAE, Re-ID precision/recall, latency and memory. Detector FP16 is opt-in in the offline benchmark; no measured result until the paired trials run. Locust read-only tests at 1/5/10/20 users measure API, not GPU throughput.

## Actual participant survey
Copy uat_responses_template.csv to a local evidence directory; recruit independent representative users/experts. Record anonymous ID, role, build, date and each task pass/fail/not_run. Ask overall satisfaction 1 (very dissatisfied) to 5 (very satisfied). CSAT = percentage rating 4 or 5; record mean separately. Run python benchmark/score_uat.py --input <completed.csv>. No sample scores are supplied. Ask users to explain difficulties and include anonymized feedback in the report.
