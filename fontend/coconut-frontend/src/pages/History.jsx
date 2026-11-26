import { useMemo, useState } from "react";
import {
  Search,
  History as HistoryIcon,
  FileImage,
  Film,
  Eye,
  Download,
  X,
  Database,
} from "lucide-react";

import { getHistory } from "../services/storage.js";

export default function History() {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");
  const [selected, setSelected] = useState(null);

  const records = getHistory();

  const filtered = useMemo(() => {
    return records.filter((item) => {
      const name = String(item.fileName || item.filename || item.name || "");

      const status = String(item.status || "");

      const matchesSearch = name.toLowerCase().includes(search.toLowerCase());

      const matchesFilter =
        filter === "all" ||
        (filter === "uploaded" && status.toLowerCase().includes("uploaded")) ||
        (filter === "completed" && status.toLowerCase() === "completed") ||
        (filter === "failed" && status.toLowerCase() === "failed");

      return matchesSearch && matchesFilter;
    });
  }, [records, search, filter]);

  function formatDate(value) {
    if (!value) return "—";

    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
  }

  function downloadCSV() {
    const headers = ["ID", "Filename", "Type", "Status", "Date"];

    const escapeCSV = (value) => `"${String(value ?? "").replace(/"/g, '""')}"`;

    const rows = filtered.map((item) => [
      item.id || "",
      item.fileName || item.filename || item.name || "",
      item.type || "",
      item.status || "",
      item.uploadedAt || item.createdAt || item.timestamp || "",
    ]);

    const csv = [headers, ...rows]
      .map((row) => row.map(escapeCSV).join(","))
      .join("\r\n");

    const blob = new Blob(["\uFEFF" + csv], {
      type: "text/csv;charset=utf-8;",
    });

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "coconut_prediction_history.csv";
    link.click();

    URL.revokeObjectURL(url);
  }

  return (
    <div className="history-page">
      <div className="history-page-heading">
        <div>
          <div className="eyebrow">COCONUTVISION / DATA RECORDS</div>

          <h1>Prediction History</h1>

          <p className="muted">
            Review uploaded UAV files and analysis records.
          </p>
        </div>

        <div className="history-count">
          <Database size={17} />
          {records.length} Records
        </div>
      </div>

      <div className="history-summary">
        <div>
          <span>Total Records</span>
          <strong>{records.length}</strong>
        </div>

        <div>
          <span>Uploaded Files</span>
          <strong>
            {
              records.filter((r) =>
                String(r.status || "")
                  .toLowerCase()
                  .includes("uploaded"),
              ).length
            }
          </strong>
        </div>

        <div>
          <span>Completed Analyses</span>
          <strong>
            {
              records.filter(
                (r) => String(r.status || "").toLowerCase() === "completed",
              ).length
            }
          </strong>
        </div>
      </div>

      <section className="history-table-card">
        <div className="history-toolbar">
          <div className="history-search">
            <Search size={18} />

            <input
              type="search"
              placeholder="Search by filename..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>

          <select
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            className="history-filter"
          >
            <option value="all">All Status</option>
            <option value="uploaded">Uploaded</option>
            <option value="completed">Completed</option>
            <option value="failed">Failed</option>
          </select>

          <button
            className="history-export"
            onClick={downloadCSV}
            disabled={filtered.length === 0}
          >
            <Download size={17} />
            Export CSV
          </button>
        </div>

        {filtered.length === 0 ? (
          <div className="history-empty">
            <HistoryIcon size={42} />
            <h3>No matching records</h3>
            <p>Try a different search or upload a UAV file.</p>
          </div>
        ) : (
          <div className="history-table-scroll">
            <table className="history-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Type</th>
                  <th>Date</th>
                  <th>Status</th>
                  <th>Action</th>
                </tr>
              </thead>

              <tbody>
                {filtered.map((item, index) => {
                  const filename =
                    item.fileName ||
                    item.filename ||
                    item.name ||
                    "Unnamed File";

                  const isVideo = String(item.type || "").startsWith("video/");

                  return (
                    <tr key={item.id || index}>
                      <td>
                        <div className="history-file">
                          <div className="history-file-icon">
                            {isVideo ? (
                              <Film size={18} />
                            ) : (
                              <FileImage size={18} />
                            )}
                          </div>

                          <span title={filename}>{filename}</span>
                        </div>
                      </td>

                      <td>{item.type || "—"}</td>

                      <td>
                        {formatDate(
                          item.uploadedAt || item.createdAt || item.timestamp,
                        )}
                      </td>

                      <td>
                        <span className="history-status">
                          {item.status || "Unknown"}
                        </span>
                      </td>

                      <td>
                        <button
                          className="history-view"
                          onClick={() => setSelected(item)}
                        >
                          <Eye size={16} />
                          Details
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <p className="history-note">
        Upload metadata is currently stored locally in this browser. AI
        predictions and original files are not yet stored.
      </p>

      {selected && (
        <div
          className="history-modal-backdrop"
          onClick={() => setSelected(null)}
        >
          <div
            className="history-modal"
            role="dialog"
            aria-modal="true"
            aria-label="Record details"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="history-modal-heading">
              <h2>Record Details</h2>

              <button onClick={() => setSelected(null)} aria-label="Close">
                <X size={20} />
              </button>
            </div>

            <div className="history-detail-list">
              <div>
                <span>Filename</span>
                <strong>
                  {selected.fileName ||
                    selected.filename ||
                    selected.name ||
                    "—"}
                </strong>
              </div>

              <div>
                <span>File Type</span>
                <strong>{selected.type || "—"}</strong>
              </div>

              <div>
                <span>File Size</span>
                <strong>
                  {typeof selected.size === "number"
                    ? `${(selected.size / 1024).toFixed(2)} KB`
                    : "—"}
                </strong>
              </div>

              <div>
                <span>Confidence Threshold</span>
                <strong>{selected.confidence ?? "—"}</strong>
              </div>

              <div>
                <span>Status</span>
                <strong>{selected.status || "Unknown"}</strong>
              </div>

              <div>
                <span>Recorded At</span>
                <strong>
                  {formatDate(
                    selected.uploadedAt ||
                      selected.createdAt ||
                      selected.timestamp,
                  )}
                </strong>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
