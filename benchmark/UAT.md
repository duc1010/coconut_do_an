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

Compare V1/V2/V3/V3+context on independent labeled videos. Report class F1, detection mAP, count MAE, Re-ID precision/recall, latency and memory. FP16 optimization remains unimplemented. Locust read-only tests at 1/5/10/20 users measure API, not GPU throughput.
