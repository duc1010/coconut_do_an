import { useRef, useState } from "react";
import { CloudUpload, FileImage, Film, X } from "lucide-react";

export default function ImageUploader({ file, onFileChange }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  function handleFiles(files) {
    const selected = files?.[0];

    if (selected) {
      onFileChange(selected);
    }
  }

  return (
    <div className="uav-upload-wrapper">
      {!file ? (
        <div
          className={`uav-dropzone ${dragging ? "is-dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            setDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
        >
          <div className="uav-upload-icon">
            <CloudUpload size={30} />
          </div>

          <h3>Upload UAV Imagery</h3>

          <p>Drag and drop your file here, or click to browse your computer.</p>

          <span className="uav-upload-button">Browse Files</span>

          <small>JPG, PNG, MP4 • Maximum 100 MB</small>
        </div>
      ) : (
        <div className="uav-selected-file">
          <div className="uav-selected-icon">
            {file.type.startsWith("image/") ? (
              <FileImage size={24} />
            ) : (
              <Film size={24} />
            )}
          </div>

          <div className="uav-file-details">
            <strong title={file.name}>{file.name}</strong>

            <span>
              {(file.size / (1024 * 1024)).toFixed(2)}
              {" MB"}
            </span>
          </div>

          <button
            type="button"
            className="uav-remove-button"
            onClick={() => onFileChange(null)}
            aria-label="Remove selected file"
          >
            <X size={18} />
          </button>
        </div>
      )}

      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.mp4"
        hidden
        onChange={(e) => {
          handleFiles(e.target.files);
          e.target.value = "";
        }}
      />
    </div>
  );
}
