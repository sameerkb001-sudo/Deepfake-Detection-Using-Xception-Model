import React, { useState } from "react";
import "../styles/Home.css";

export default function Home() {
  const [filePreview, setFilePreview] = useState(null);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState("");
  const [confidence, setConfidence] = useState(null);
  const [explanation, setExplanation] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  const handleUpload = (e) => {
    const img = e.target.files[0];
    if (!img) return;
    setFile(img);
    setFilePreview(URL.createObjectURL(img));
    setResult("");
    setConfidence(null);
    setExplanation("");
  };

  const handleDragOver = (e) => { e.preventDefault(); setIsDragging(true); };
  const handleDragLeave = (e) => { e.preventDefault(); setIsDragging(false); };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const img = e.dataTransfer.files[0];
    if (!img) return;
    setFile(img);
    setFilePreview(URL.createObjectURL(img));
    setResult("");
    setConfidence(null);
    setExplanation("");
  };

  const analyze = async () => {
    if (!file) return alert("Please upload an image first!");

    setLoading(true);
    setResult("");
    setConfidence(null);
    setExplanation("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("http://127.0.0.1:8000/predict/", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      const prediction = data.prediction || data.label;
      const conf = data.confidence;

      setLoading(false);
      setResult(prediction);

      const pct = conf <= 1 ? conf * 100 : conf;
      setConfidence(pct.toFixed(2));

      if (prediction?.toLowerCase() === "real") {
        setExplanation("No signs of manipulation detected.");
      } else {
        setExplanation("AI detected patterns commonly found in synthetic images.");
      }

    } catch (err) {
      setLoading(false);
      alert("Backend connection error");
      console.error(err);
    }
  };

  const resetScan = () => {
    setFile(null);
    setFilePreview(null);
    setResult("");
    setConfidence(null);
    setExplanation("");
  };

  const normalizedConfidence =
    confidence !== null ? Math.min(100, Math.max(0, Number(confidence))) : null;

  return (
    <div className="home arctic-theme">
      <div className="home-inner">

        <h1>Authex AI</h1>
        <p className="subtitle">AI Powered Deepfake Image Detection</p>

        <div className="card">

          {/* Upload Box */}
          <div
            className={`upload ${isDragging ? "drag-active" : ""}`}
            onClick={() => document.getElementById("imageInput").click()}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <input
              id="imageInput"
              type="file"
              accept="image/*"
              onChange={handleUpload}
              hidden
            />

            {filePreview ? (
              <img src={filePreview} alt="preview" className="preview" />
            ) : (
              <div className="upload-hint">
                <span className="upload-title">Drop your image</span>
                <span className="upload-sub">or tap to browse</span>
              </div>
            )}
          </div>

          {/* Tagline Below Upload Box */}
          <p className="feature-tagline">
            Detecting truth in every pixel — powered by advanced AI forensics.
          </p>

          {/* Scan Button */}
          {filePreview && !loading && !result && (
            <button className="btn" onClick={analyze}>Scan Image</button>
          )}

          {/* Loading Animation */}
          {loading && (
            <div className="scanner-animation">
              <div className="scan-line"></div>
            </div>
          )}

          {/* Result */}
          {result && (
            <div className="result-box pop">
              <h3 className={result.toLowerCase()}>{result}</h3>

              {normalizedConfidence !== null && (
                <div className="confidence-section">
                  <div
                    className="confidence-ring"
                    style={{
                      background: `conic-gradient(#06b6d4 ${normalizedConfidence}%, #e5edf5 0)`
                    }}
                  >
                    <div className="confidence-inner">
                      <span>{normalizedConfidence}%</span>
                      <small>confidence</small>
                    </div>
                  </div>
                </div>
              )}

              {explanation && <p className="explanation">{explanation}</p>}

              <button className="reset-btn" onClick={resetScan}>
                Scan Another Image
              </button>
            </div>
          )}

        </div>
      </div>
    </div>
  );
}
