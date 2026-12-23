import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL;

const species = [
  { id: "01", name: "CHIMPANZEE" },
  { id: "02", name: "CROW" },
  { id: "03", name: "GOLDFISH" },
  { id: "04", name: "HARE" },
];

const initialMetrics = {
  total_requests: 0,
  waiting_requests: 0,
  processing_requests: 0,
  completed_requests: 0,
  failed_requests: 0,
  average_queue_wait_ms: 0,
  average_inference_time_ms: 0,
  throughput_requests_per_second: 0,
};

function App() {
  const [activeView, setActiveView] = useState("classification");

  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const [metrics, setMetrics] = useState(initialMetrics);
  const [monitorError, setMonitorError] = useState("");

  const fileInputRef = useRef(null);

  // Create and clean up the uploaded image preview.
  useEffect(() => {
    if (!selectedFile) {
      setPreview(null);
      return;
    }

    const objectURL = URL.createObjectURL(selectedFile);
    setPreview(objectURL);

    return () => URL.revokeObjectURL(objectURL);
  }, [selectedFile]);

  // Fetch live scheduler metrics only on the monitoring page.
  useEffect(() => {
    if (activeView !== "monitoring") return;

    let isActive = true;

    const fetchMetrics = async () => {
      try {
        const response = await fetch(
          `${API_BASE}/monitoring/metrics`
        );

        if (!response.ok) {
          throw new Error("Unable to retrieve monitoring metrics.");
        }

        const data = await response.json();

        if (isActive) {
          setMetrics(data);
          setMonitorError("");
        }
      } catch (err) {
        if (isActive) {
          setMonitorError(
            "Cannot connect to the inference monitoring API."
          );
        }
      }
    };

    fetchMetrics();

    const interval = setInterval(fetchMetrics, 1000);

    return () => {
      isActive = false;
      clearInterval(interval);
    };
  }, [activeView]);

  const handleFile = (file) => {
    setError("");
    setResult(null);

    if (!file) return;

    const validTypes = ["image/jpeg", "image/png"];

    if (!validTypes.includes(file.type)) {
      setError("Unsupported format. Use JPG or PNG.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image size exceeds the 10 MB limit.");
      return;
    }

    setSelectedFile(file);
  };

  const handleFileChange = (event) => {
    handleFile(event.target.files[0]);
    event.target.value = "";
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    handleFile(event.dataTransfer.files[0]);
  };

  // Send the uploaded image to FastAPI.
  const handlePrediction = async () => {
    if (!selectedFile) {
      setError("Select an image before starting analysis.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Classification failed.");
      }

      setResult(data.prediction);
    } catch (err) {
      setError(
        err.message || "Unable to connect to the classification server."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetImage = () => {
    setSelectedFile(null);
    setResult(null);
    setError("");

    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const confidence = result
    ? Math.min(100, Math.max(0, Number(result.confidence) || 0))
    : 0;

  const requestCards = [
    {
      label: "TOTAL REQUESTS",
      value: metrics.total_requests,
      description: "All submitted requests",
    },
    {
      label: "WAITING",
      value: metrics.waiting_requests,
      description: "Currently in queue",
      className: "waiting",
    },
    {
      label: "PROCESSING",
      value: metrics.processing_requests,
      description: "Currently executing",
      className: "processing",
    },
    {
      label: "COMPLETED",
      value: metrics.completed_requests,
      description: "Successfully classified",
      className: "completed",
    },
    {
      label: "FAILED",
      value: metrics.failed_requests,
      description: "Unsuccessful requests",
      className: "failed",
    },
  ];

  const performanceCards = [
    {
      label: "AVERAGE QUEUE WAIT",
      value: metrics.average_queue_wait_ms,
      unit: "ms",
      description: "Time spent waiting before inference.",
    },
    {
      label: "AVERAGE INFERENCE TIME",
      value: metrics.average_inference_time_ms,
      unit: "ms",
      description: "Time taken by the CNN prediction process.",
    },
    {
      label: "THROUGHPUT",
      value: metrics.throughput_requests_per_second,
      unit: "req/s",
      description: "Completed requests per second.",
    },
  ];

  const statusItems = [
    {
      label: "Waiting",
      value: metrics.waiting_requests,
      className: "waiting",
    },
    {
      label: "Processing",
      value: metrics.processing_requests,
      className: "processing",
    },
    {
      label: "Completed",
      value: metrics.completed_requests,
      className: "completed",
    },
    {
      label: "Failed",
      value: metrics.failed_requests,
      className: "failed",
    },
  ];

  const totalForBars = Math.max(
    1,
    metrics.waiting_requests +
      metrics.processing_requests +
      metrics.completed_requests +
      metrics.failed_requests
  );

  const maxLatency = Math.max(
    1,
    metrics.average_queue_wait_ms,
    metrics.average_inference_time_ms
  );

  return (
    <div className="experience">

      {/* ORIGINAL MOVING ANIMAL BACKGROUND */}

      <div className="ambient-background" aria-hidden="true">
        <div className="animal-scene scene-bird" />
        <div className="animal-scene scene-cat" />
        <div className="animal-scene scene-dog" />
        <div className="animal-scene scene-fish" />
        <div className="background-shade" />
      </div>

      {/* TOP NAVIGATION */}

      <header className="topbar">

        <a
          href="#home"
          className="identity"
          onClick={() => setActiveView("classification")}
        >
          <span className="identity-mark">
            <span></span>
            <span></span>
            <span></span>
          </span>

          <span className="identity-name">
            WILDLIFE<span> / </span>LAB
          </span>
        </a>

        <div className="top-center">
          <span>EXPERIMENT NO. 004</span>
          <span className="top-divider">/</span>
          <span>VISUAL RECOGNITION</span>
        </div>

        <nav className="view-navigation">
          <button
            className={activeView === "classification" ? "active" : ""}
            onClick={() => setActiveView("classification")}
          >
            CLASSIFICATION
          </button>

          <button
            className={activeView === "monitoring" ? "active" : ""}
            onClick={() => setActiveView("monitoring")}
          >
            MONITORING
          </button>
        </nav>

        <div className="system-indicator">
          <span className="system-dot"></span>
          LOCAL INFERENCE
        </div>

      </header>

      {/* CLASSIFICATION PAGE */}

      {activeView === "classification" && (

        <main id="home">

          <section className="visual-stage">

            {/* SPECIES INDEX */}

            <aside className="species-rail">

              <span className="rail-heading">INDEX</span>

              <span className="rail-line"></span>

              {species.map((animal) => (
                <div className="rail-item" key={animal.id}>
                  <span className="rail-number">{animal.id}</span>
                  <span className="rail-name">{animal.name}</span>
                </div>
              ))}

              <span className="rail-bottom">04 TYPES</span>

            </aside>

            {/* INTRODUCTION */}

            <section className="editorial-content">

              <div className="editorial-kicker">
                <span className="kicker-mark"></span>
                AN EXPERIMENT IN COMPUTER VISION
              </div>

              <div className="editorial-heading">

                <span className="heading-number">
                  01 / IDENTIFY
                </span>

                <h1>
                  See beyond
                  <br />
                  the <span>frame.</span>
                </h1>

              </div>

              <p className="editorial-description">
                A photograph is more than what meets the eye.
                Explore animal recognition through a
                convolutional neural network.
              </p>

              <div className="editorial-bottom">
                <span>FOUR SPECIES. ONE MODEL.</span>

                <a href="#scanner">
                  START EXPLORING <span>↗</span>
                </a>
              </div>

              <div className="editorial-coordinate">
                <span>FIG. 001</span>
                <span>ANIMAL RECOGNITION SYSTEM</span>
              </div>

            </section>

            {/* IMAGE SCANNER */}

            <section id="scanner" className="scanner-section">

              <div className="scanner-heading">

                <div>
                  <span className="scanner-overline">
                    OPTICAL RECOGNITION UNIT
                  </span>

                  <h2>
                    Image <span>input.</span>
                  </h2>
                </div>

                <div className="scanner-version">VR / 01.0</div>

              </div>

              <div
                className={`scan-frame ${
                  isDragging ? "drag-active" : ""
                }`}
                onDragOver={(event) => {
                  event.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
              >

                <span className="corner-marker top-left"></span>
                <span className="corner-marker top-right"></span>
                <span className="corner-marker bottom-left"></span>
                <span className="corner-marker bottom-right"></span>

                {preview ? (

                  <div className="scan-preview">

                    <img src={preview} alt="Uploaded animal" />

                    <div className="scan-grid"></div>

                    <div className="preview-tag">
                      IMAGE LOADED
                    </div>

                    {loading && (
                      <div className="active-scan-line"></div>
                    )}

                  </div>

                ) : (

                  <label className="scan-upload">

                    <div className="scan-reticle">
                      <span className="reticle-horizontal"></span>
                      <span className="reticle-vertical"></span>
                      <span className="reticle-center"></span>
                    </div>

                    <span className="upload-main-text">
                      Introduce an image.
                    </span>

                    <span className="upload-sub-text">
                      Drop photograph or <span>browse files</span>
                    </span>

                    <span className="upload-formats">
                      JPG / JPEG / PNG · 10 MB MAX
                    </span>

                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/jpeg,image/png"
                      onChange={handleFileChange}
                      hidden
                    />

                  </label>

                )}

              </div>

              {selectedFile && (

                <div className="selected-image">

                  <div className="selected-indicator"></div>

                  <div className="selected-information">
                    <span>{selectedFile.name}</span>
                    <small>
                      {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                    </small>
                  </div>

                  <button
                    type="button"
                    className="remove-image"
                    onClick={resetImage}
                  >
                    CLEAR ×
                  </button>

                </div>

              )}

              {error && (
                <div className="scanner-error">{error}</div>
              )}

              <button
                className="identify-button"
                onClick={handlePrediction}
                disabled={!selectedFile || loading}
                type="button"
              >
                <span>
                  {loading
                    ? "PROCESSING IMAGE"
                    : "INITIATE IDENTIFICATION"}
                </span>

                <span className="identify-arrow">
                  {loading ? "···" : "↗"}
                </span>
              </button>

              {result && (

                <div className="identification-result">

                  <div className="result-heading">
                    <span>IDENTIFICATION COMPLETE</span>
                    <span className="result-check">✓</span>
                  </div>

                  <div className="result-details">

                    <div>
                      <span className="result-label">
                        DETECTED SPECIES
                      </span>

                      <h3>{result.predicted_animal}</h3>
                    </div>

                    <div className="result-score">
                      <strong>{confidence.toFixed(2)}%</strong>
                      <small>CONFIDENCE</small>
                    </div>

                  </div>

                  <div className="confidence-track">
                    <div
                      className="confidence-progress"
                      style={{ width: `${confidence}%` }}
                    ></div>
                  </div>

                </div>

              )}

              <div className="scanner-metadata">

                <div>
                  <span>ARCHITECTURE</span>
                  <strong>CNN</strong>
                </div>

                <div>
                  <span>CLASS COUNT</span>
                  <strong>04</strong>
                </div>

                <div>
                  <span>INFERENCE</span>
                  <strong>LOCAL</strong>
                </div>

              </div>

            </section>

          </section>

          <BottomInformation />

        </main>

      )}

      {/* MONITORING DASHBOARD */}

      {activeView === "monitoring" && (

        <main className="monitoring-page">

          <div className="monitoring-heading">

            <div>
              <span className="monitoring-kicker">
                SYSTEM OBSERVABILITY / 02
              </span>

              <h1>
                Inference <span>monitor.</span>
              </h1>

              <p>
                Live request scheduling and CNN execution metrics.
              </p>
            </div>

            <div className="live-indicator">
              <span className="system-dot"></span>
              LIVE MONITORING · 1 SEC
            </div>

          </div>

          {monitorError && (
            <div className="monitor-error">{monitorError}</div>
          )}

          {/* REQUEST OVERVIEW */}

          <section className="dashboard-section">

            <div className="section-label">
              01 / REQUEST OVERVIEW
            </div>

            <div className="request-grid">

              {requestCards.map((card) => (
                <div
                  className={`overview-card ${card.className || ""}`}
                  key={card.label}
                >
                  <span className="card-label">{card.label}</span>
                  <strong className="card-value">{card.value ?? 0}</strong>
                  <small>{card.description}</small>
                </div>
              ))}

            </div>

          </section>

          {/* PERFORMANCE METRICS */}

          <section className="dashboard-section">

            <div className="section-label">
              02 / INFERENCE PERFORMANCE
            </div>

            <div className="performance-grid">

              {performanceCards.map((card) => (
                <div className="performance-card" key={card.label}>

                  <span className="card-label">{card.label}</span>

                  <strong>
                    {Number(card.value ?? 0).toFixed(2)}
                    <small> {card.unit}</small>
                  </strong>

                  <p>{card.description}</p>

                </div>
              ))}

            </div>

          </section>

          {/* ACTIVITY PANELS */}

          <section className="dashboard-section">

            <div className="section-label">
              03 / SYSTEM ACTIVITY
            </div>

            <div className="activity-grid">

              {/* REQUEST STATUS */}

              <div className="activity-panel">

                <div className="panel-heading">

                  <div>
                    <span className="panel-overline">
                      QUEUE ANALYSIS
                    </span>

                    <h2>Request status</h2>
                  </div>

                  <span className="panel-unit">LIVE COUNT</span>

                </div>

                <div className="status-list">

                  {statusItems.map((item) => {

                    const percentage =
                      (item.value / totalForBars) * 100;

                    return (
                      <div className="status-row" key={item.label}>

                        <div className="status-information">
                          <span>{item.label}</span>
                          <strong>{item.value}</strong>
                        </div>

                        <div className="status-track">
                          <div
                            className={`status-fill ${item.className}`}
                            style={{ width: `${percentage}%` }}
                          ></div>
                        </div>

                      </div>
                    );
                  })}

                </div>

                <p className="panel-note">
                  Waiting shows requests currently in the queue.
                  Completed and failed show cumulative results.
                </p>

              </div>

              {/* EXECUTION TIMING */}

              <div className="activity-panel">

                <div className="panel-heading">

                  <div>
                    <span className="panel-overline">
                      EXECUTION ANALYSIS
                    </span>

                    <h2>Processing time</h2>
                  </div>

                  <span className="panel-unit">MILLISECONDS</span>

                </div>

                <div className="latency-list">

                  <div className="latency-item">

                    <div className="latency-information">
                      <span>AVERAGE QUEUE WAIT</span>

                      <strong>
                        {Number(
                          metrics.average_queue_wait_ms
                        ).toFixed(2)} ms
                      </strong>
                    </div>

                    <div className="latency-track">
                      <div
                        className="latency-fill queue-latency"
                        style={{
                          width: `${
                            (metrics.average_queue_wait_ms /
                              maxLatency) * 100
                          }%`,
                        }}
                      ></div>
                    </div>

                  </div>

                  <div className="latency-item">

                    <div className="latency-information">
                      <span>AVERAGE CNN INFERENCE</span>

                      <strong>
                        {Number(
                          metrics.average_inference_time_ms
                        ).toFixed(2)} ms
                      </strong>
                    </div>

                    <div className="latency-track">
                      <div
                        className="latency-fill inference-latency"
                        style={{
                          width: `${
                            (metrics.average_inference_time_ms /
                              maxLatency) * 100
                          }%`,
                        }}
                      ></div>
                    </div>

                  </div>

                </div>

                <p className="panel-note">
                  Queue wait measures the time before a worker
                  starts processing. Inference time measures
                  the prediction execution duration.
                </p>

              </div>

            </div>

          </section>

          {/* SYSTEM INFORMATION */}

          <div className="dashboard-footer">

            <div>
              <span>MODEL ARCHITECTURE</span>
              <strong>Custom CNN</strong>
            </div>

            <div>
              <span>SCHEDULER</span>
              <strong>Single Worker / FIFO</strong>
            </div>

            <div>
              <span>API SERVER</span>
              <strong>FastAPI</strong>
            </div>

            <div>
              <span>METRICS REFRESH</span>
              <strong>Every 1 Second</strong>
            </div>

          </div>

        </main>

      )}

      {/* FOOTER */}

      <footer className="bottom-footer">
        <span>WILDLIFE SIGNAL LAB</span>
        <span>COMPUTER VISION / CNN</span>
        <span>© 2026</span>
      </footer>

    </div>
  );
}

function BottomInformation() {
  return (
    <section className="bottom-information">

      <div>
        <span>01</span>
        <p>IMAGE ACQUISITION</p>
      </div>

      <div className="information-connector"></div>

      <div>
        <span>02</span>
        <p>FEATURE EXTRACTION</p>
      </div>

      <div className="information-connector"></div>

      <div>
        <span>03</span>
        <p>SPECIES IDENTIFICATION</p>
      </div>

      <div className="bottom-note">
        AN EXPERIMENT IN INTELLIGENT VISION.
      </div>

    </section>
  );
}

export default App;
