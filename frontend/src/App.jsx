import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

const API_BASE_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/+$/, "");

const ACTIONS = {
  pasa: { label: 'PASA', color: '#22c55e' },
  separar: { label: 'SEPARAR', color: '#ef4444' },
  revisar: { label: 'REVISAR', color: '#f59e0b' },
};

function drawDetections(canvas, imageWidth, imageHeight, detections) {
  canvas.width = imageWidth;
  canvas.height = imageHeight;

  const context = canvas.getContext('2d');
  if (!context) return;

  context.clearRect(0, 0, imageWidth, imageHeight);
  const fontSize = Math.max(14, imageWidth * 0.02);
  const paddingX = Math.max(6, fontSize * 0.45);
  const paddingY = Math.max(4, fontSize * 0.28);
  const lineWidth = Math.max(2, imageWidth * 0.003);
  context.font = `700 ${fontSize}px system-ui, sans-serif`;
  context.textBaseline = 'middle';
  context.lineWidth = lineWidth;

  detections.forEach((detection) => {
    const [rawX1, rawY1, rawX2, rawY2] = detection.caja;
    const x1 = Math.max(0, Math.min(imageWidth, rawX1));
    const y1 = Math.max(0, Math.min(imageHeight, rawY1));
    const x2 = Math.max(0, Math.min(imageWidth, rawX2));
    const y2 = Math.max(0, Math.min(imageHeight, rawY2));
    if (x2 <= x1 || y2 <= y1) return;

    const action = ACTIONS[detection.accion];
    const confidence = `${(detection.confianza * 100).toFixed(1)}%`;
    const label = `${detection.clase} · ${confidence} · ${action.label}`;
    const labelWidth = context.measureText(label).width + paddingX * 2;
    const labelHeight = fontSize + paddingY * 2;
    const labelX = Math.max(0, Math.min(imageWidth - labelWidth, x1));
    const labelY = y1 >= labelHeight ? y1 - labelHeight : y1;

    context.strokeStyle = action.color;
    context.lineWidth = lineWidth;
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.fillStyle = action.color;
    context.fillRect(labelX, labelY, labelWidth, labelHeight);
    context.fillStyle = '#ffffff';
    context.fillText(label, labelX + paddingX, labelY + labelHeight / 2);
  });
}

function isValidDetections(payload) {
  return Array.isArray(payload) && payload.every((item) =>
    Array.isArray(item?.caja)
    && item.caja.length === 4
    && item.caja.every(Number.isFinite)
    && typeof item.clase === 'string'
    && Number.isFinite(item.confianza)
    && Object.prototype.hasOwnProperty.call(ACTIONS, item.accion),
  );
}

function ImageWithDetections({ src, detections, alt }) {
  const imageRef = useRef(null);
  const canvasRef = useRef(null);

  const draw = useCallback(() => {
    const image = imageRef.current;
    const canvas = canvasRef.current;
    if (!image?.naturalWidth || !image?.naturalHeight || !canvas) return;
    drawDetections(canvas, image.naturalWidth, image.naturalHeight, detections);
  }, [detections]);

  useEffect(() => {
    draw();
  }, [draw, src]);

  return (
    <div className="media-frame">
      <img
        ref={imageRef}
        className="media-image"
        src={src}
        alt={alt}
        onLoad={draw}
      />
      <canvas ref={canvasRef} className="detection-canvas" aria-hidden="true" />
    </div>
  );
}

function ModelBadge({ name, version, loaded, checking, reachable }) {
  const state = checking ? 'Conectando' : !reachable ? 'Sin conexión' : loaded ? 'Activo' : 'No cargado';
  const stateClass = checking ? 'checking' : !reachable || !loaded ? 'offline' : 'online';

  return (
    <div className={`model-badge ${stateClass}`} title={`${name} · ${version}`}>
      <span className="status-dot" />
      <span className="model-badge-copy">
        <strong>{name}</strong>
        <span>{version} · {state}</span>
      </span>
    </div>
  );
}

export default function App() {
  const [apiStatus, setApiStatus] = useState({
    checking: true,
    reachable: false,
    data: null,
  });
  const [activeTab, setActiveTab] = useState('image');
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [detections, setDetections] = useState([]);
  const [hasAnalysis, setHasAnalysis] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [latencyMs, setLatencyMs] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');
  const [cameraAspectRatio, setCameraAspectRatio] = useState('4 / 3');

  const fileInputRef = useRef(null);
  const videoRef = useRef(null);
  const videoCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const isStreamingRef = useRef(false);
  const inferenceAbortRef = useRef(null);

  useEffect(() => {
    let active = true;

    const checkHealth = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        if (active) setApiStatus({ checking: false, reachable: true, data });
      } catch {
        if (active) setApiStatus({ checking: false, reachable: false, data: null });
      }
    };

    checkHealth();
    const intervalId = window.setInterval(checkHealth, 10000);
    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, []);

  useEffect(() => {
    if (previewUrl) return () => URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  useEffect(() => {
    const video = videoRef.current;
    if (!cameraActive || activeTab !== 'camera' || !video || !streamRef.current) return undefined;

    let cancelled = false;
    isStreamingRef.current = true;
    video.srcObject = streamRef.current;
    const streamDetections = async () => {
      while (!cancelled && isStreamingRef.current) {
        if (!video.videoWidth || !video.videoHeight) {
          await new Promise((resolve) => window.setTimeout(resolve, 250));
          continue;
        }

        const frameWidth = Math.min(640, video.videoWidth);
        const frameHeight = Math.round(video.videoHeight * frameWidth / video.videoWidth);
        const frameCanvas = document.createElement('canvas');
        frameCanvas.width = frameWidth;
        frameCanvas.height = frameHeight;
        const context = frameCanvas.getContext('2d');
        if (!context) {
          isStreamingRef.current = false;
          setErrorMessage('No se pudo preparar el fotograma de la cámara.');
          break;
        }

        context.drawImage(video, 0, 0, frameWidth, frameHeight);
        let controller;
        const startedAt = performance.now();
        try {
          const blob = await new Promise((resolve, reject) => {
            frameCanvas.toBlob((result) => {
              if (result) resolve(result);
              else reject(new Error('No se pudo codificar el fotograma.'));
            }, 'image/jpeg', 0.8);
          });
          const formData = new FormData();
          formData.append('file', new File([blob], 'webcam.jpg', { type: 'image/jpeg' }));
          controller = new AbortController();
          inferenceAbortRef.current = controller;
          const response = await fetch(`${API_BASE_URL}/detect`, {
            method: 'POST',
            body: formData,
            signal: controller.signal,
          });
          const payload = await response.json().catch(() => null);
          if (!response.ok) {
            throw new Error(payload?.detail || `Error HTTP ${response.status}`);
          }
          if (!isValidDetections(payload)) {
            throw new Error('La respuesta de /detect no coincide con el formato esperado.');
          }
          if (cancelled || !isStreamingRef.current) break;

          const overlay = videoCanvasRef.current;
          if (overlay) drawDetections(overlay, frameWidth, frameHeight, payload);
          setDetections(payload);
          setHasAnalysis(true);
          setLatencyMs((performance.now() - startedAt).toFixed(1));
          setErrorMessage('');
        } catch (error) {
          if (cancelled || !isStreamingRef.current) break;
          setErrorMessage(`No se pudo analizar el video: ${error.message}`);
        } finally {
          if (inferenceAbortRef.current === controller) inferenceAbortRef.current = null;
        }

        await new Promise((resolve) => window.setTimeout(resolve, 250));
      }
    };

    video.play().then(() => {
      if (!cancelled) void streamDetections();
    }).catch((error) => {
      if (!cancelled) {
        isStreamingRef.current = false;
        setErrorMessage(`No se pudo iniciar la vista de cámara: ${error.message}`);
      }
    });

    return () => {
      cancelled = true;
      isStreamingRef.current = false;
      inferenceAbortRef.current?.abort();
      inferenceAbortRef.current = null;
      video.srcObject = null;
    };
  }, [activeTab, cameraActive]);

  useEffect(() => () => {
    isStreamingRef.current = false;
    inferenceAbortRef.current?.abort();
    streamRef.current?.getTracks().forEach((track) => track.stop());
  }, []);

  const detector = apiStatus.data?.detector;
  const classifier = apiStatus.data?.clasificador;
  const canDetect = apiStatus.reachable && detector?.loaded && classifier?.loaded;

  const counts = useMemo(() => ({
    total: detections.length,
    healthy: detections.filter((item) => item.accion === 'pasa').length,
    separate: detections.filter((item) => item.accion === 'separar').length,
    review: detections.filter((item) => item.accion === 'revisar').length,
  }), [detections]);

  const clearResults = () => {
    setDetections([]);
    setHasAnalysis(false);
    setLatencyMs(null);
    const canvas = videoCanvasRef.current;
    const context = canvas?.getContext('2d');
    if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height);
  };

  const selectFile = (file) => {
    if (!file || !file.type.startsWith('image/')) {
      setErrorMessage('Selecciona un archivo de imagen válido.');
      return;
    }

    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setErrorMessage('');
    clearResults();
  };

  const analyzeImage = async (file) => {
    if (!file) return;
    if (!canDetect) {
      setErrorMessage('El detector y el clasificador deben estar activos antes de analizar.');
      return;
    }

    setIsAnalyzing(true);
    setErrorMessage('');
    setDetections([]);
    setHasAnalysis(false);
    const startedAt = performance.now();

    try {
      const formData = new FormData();
      formData.append('file', file);
      const response = await fetch(`${API_BASE_URL}/detect`, {
        method: 'POST',
        body: formData,
      });

      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(payload?.detail || `Error HTTP ${response.status}`);
      }
      if (!Array.isArray(payload)) {
        throw new Error('La API devolvió una respuesta de detección no válida.');
      }

      if (!isValidDetections(payload)) {
        throw new Error('La respuesta de /detect no coincide con el formato esperado.');
      }

      setDetections(payload);
      setHasAnalysis(true);
      setLatencyMs((performance.now() - startedAt).toFixed(1));
    } catch (error) {
      setErrorMessage(`No se pudo analizar la imagen: ${error.message}`);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const stopCamera = () => {
    isStreamingRef.current = false;
    inferenceAbortRef.current?.abort();
    inferenceAbortRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setCameraActive(false);
  };

  const startCamera = async () => {
    setErrorMessage('');
    clearResults();

    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMessage('Este navegador no permite acceder a la cámara.');
      return;
    }

    try {
      streamRef.current = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      });
      setCameraActive(true);
    } catch (error) {
      setErrorMessage(`No se pudo acceder a la cámara: ${error.message}`);
    }
  };

  const handleTabChange = (tab) => {
    if (tab !== 'camera' && cameraActive) stopCamera();
    setActiveTab(tab);
    setErrorMessage('');
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragOver(false);
    selectFile(event.dataTransfer.files?.[0]);
  };

  const modelStatusProps = {
    checking: apiStatus.checking,
    reachable: apiStatus.reachable,
  };

  return (
    <main className="dashboard">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">HP</div>
          <div>
            <p className="eyebrow">CONTROL DE CALIDAD · VISIÓN ARTIFICIAL</p>
            <h1>HotPotato <span>Inspection</span></h1>
          </div>
        </div>
        <div className="model-status" aria-label="Estado de modelos">
          <ModelBadge
            {...modelStatusProps}
            name={detector?.model || 'HotPotato-YOLOv11n'}
            version={detector?.version || 'detector_papa.pt'}
            loaded={detector?.loaded}
          />
          <ModelBadge
            {...modelStatusProps}
            name={classifier?.model || 'HotPotato-ResNet18'}
            version={classifier?.version ? `v${classifier.version}` : 'ResNet18'}
            loaded={classifier?.loaded}
          />
        </div>
      </header>

      <section className="intro-row">
        <div>
          <p className="eyebrow">INSPECCIÓN MULTI-PAPA</p>
          <h2>Detección y clasificación en dos etapas</h2>
          <p className="intro-copy">YOLO11n localiza cada tubérculo; ResNet18 evalúa su estado fitosanitario.</p>
        </div>
        <div className={`api-indicator ${canDetect ? 'ready' : 'not-ready'}`}>
          <span className="status-dot" />
          {apiStatus.checking ? 'Conectando al servicio' : canDetect ? 'Sistema listo' : 'Servicio no disponible'}
        </div>
      </section>

      <nav className="mode-tabs" aria-label="Modo de inspección">
        <button
          type="button"
          className={activeTab === 'image' ? 'mode-tab active' : 'mode-tab'}
          onClick={() => handleTabChange('image')}
        >
          <span aria-hidden="true">▧</span> Subir imagen
        </button>
        <button
          type="button"
          className={activeTab === 'camera' ? 'mode-tab active' : 'mode-tab'}
          onClick={() => handleTabChange('camera')}
        >
          <span aria-hidden="true">◉</span> Cámara web
        </button>
      </nav>

      <div className="workspace-grid">
        <section className="panel input-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">FUENTE DE IMAGEN</p>
              <h3>{activeTab === 'image' ? 'Cargar composición' : 'Detección en vivo'}</h3>
            </div>
            {activeTab === 'image' && selectedFile && (
              <button
                type="button"
                className="text-button"
                onClick={() => {
                  setSelectedFile(null);
                  setPreviewUrl(null);
                  clearResults();
                  setErrorMessage('');
                }}
              >
                Limpiar
              </button>
            )}
          </div>

          {activeTab === 'image' ? (
            <>
              <input
                ref={fileInputRef}
                className="visually-hidden"
                type="file"
                accept="image/*"
                onChange={(event) => {
                  selectFile(event.target.files?.[0]);
                  event.target.value = '';
                }}
              />
              {previewUrl ? (
                <div
                  className={`image-well has-image ${isDragOver ? 'drag-over' : ''}`}
                  onDragOver={(event) => {
                    event.preventDefault();
                    setIsDragOver(true);
                  }}
                  onDragLeave={() => setIsDragOver(false)}
                  onDrop={handleDrop}
                >
                  <ImageWithDetections
                    src={previewUrl}
                    detections={detections}
                    alt="Imagen cargada con detecciones YOLO"
                  />
                </div>
              ) : (
                <button
                  type="button"
                  className={`image-well upload-well ${isDragOver ? 'drag-over' : ''}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(event) => {
                    event.preventDefault();
                    setIsDragOver(true);
                  }}
                  onDragLeave={() => setIsDragOver(false)}
                  onDrop={handleDrop}
                >
                  <span className="upload-icon" aria-hidden="true">↑</span>
                  <strong>Arrastra una imagen o haz clic para buscar</strong>
                  <span>JPG, PNG, WEBP · Puedes usar composiciones de data/detector/test/images/</span>
                </button>
              )}
              {selectedFile && (
                <div className="file-meta">
                  <span className="file-name">{selectedFile.name}</span>
                  <span>{(selectedFile.size / 1024).toFixed(1)} KB</span>
                </div>
              )}
              <button
                type="button"
                className="primary-button"
                disabled={!selectedFile || !canDetect || isAnalyzing}
                onClick={() => analyzeImage(selectedFile)}
              >
                {isAnalyzing ? <><span className="spinner" /> Analizando detecciones...</> : 'Analizar imagen'}
              </button>
            </>
          ) : (
            <>
              {!cameraActive ? (
                <div className="camera-idle">
                  <span className="camera-icon" aria-hidden="true">◉</span>
                  <strong>Cámara desactivada</strong>
                  <span>Inicia la cámara para inspeccionar las papas en tiempo real.</span>
                  <button type="button" className="primary-button" disabled={!canDetect} onClick={startCamera}>
                    Iniciar cámara
                  </button>
                </div>
              ) : (
                <>
                  <div className="video-frame" style={{ aspectRatio: cameraAspectRatio }}>
                    <video
                      ref={videoRef}
                      autoPlay
                      muted
                      playsInline
                      onLoadedMetadata={(event) => {
                        const { videoWidth, videoHeight } = event.currentTarget;
                        if (videoWidth && videoHeight) setCameraAspectRatio(`${videoWidth} / ${videoHeight}`);
                      }}
                    />
                    <canvas
                      ref={videoCanvasRef}
                      className="detection-canvas"
                      aria-hidden="true"
                    />
                    <span className="live-tag"><span className="status-dot" /> EN VIVO</span>
                  </div>
                  <div className="camera-actions">
                    <button type="button" className="secondary-button danger" onClick={stopCamera}>
                      Detener cámara
                    </button>
                  </div>
                </>
              )}
            </>
          )}

          {errorMessage && <p className="error-message" role="alert">{errorMessage}</p>}
        </section>

        <section className="panel results-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">RESULTADO DE INSPECCIÓN</p>
              <h3>Estado de la línea</h3>
            </div>
            {latencyMs && <span className="latency">{latencyMs} ms</span>}
          </div>

          <div className="summary-grid" aria-label="Resumen de detecciones">
            <SummaryCard label="Detectadas" value={counts.total} tone="total" />
            <SummaryCard label="Sanas · pasa" value={counts.healthy} tone="healthy" />
            <SummaryCard label="Separar" value={counts.separate} tone="separate" />
            <SummaryCard label="Revisar" value={counts.review} tone="review" />
          </div>

          {!hasAnalysis ? (
            <div className="empty-results">
              <span aria-hidden="true">⌖</span>
              <strong>Esperando análisis</strong>
              <p>Carga una imagen o activa la cámara para ver cajas y clasificación.</p>
            </div>
          ) : detections.length === 0 ? (
            <div className="empty-results no-detections">
              <span aria-hidden="true">✓</span>
              <strong>No se detectaron papas</strong>
              <p>Prueba con otra imagen o revisa que los tubérculos sean visibles.</p>
            </div>
          ) : (
            <div className="detection-list">
              <div className="list-heading">
                <span>CLASE</span><span>CONFIANZA</span><span>ACCIÓN</span>
              </div>
              {detections.map((detection, index) => (
                <div className="detection-row" key={`${detection.caja.join('-')}-${index}`}>
                  <span className="detection-class">
                    <i style={{ backgroundColor: ACTIONS[detection.accion].color }} />
                    {detection.clase}
                  </span>
                  <span className="confidence-value">{(detection.confianza * 100).toFixed(1)}%</span>
                  <span className={`action-chip ${detection.accion}`}>
                    {ACTIONS[detection.accion].label}
                  </span>
                </div>
              ))}
            </div>
          )}
          <p className="threshold-note">Revisión manual automática por debajo de 75% de confianza.</p>
        </section>
      </div>
      <footer className="footer-note">HOT POTATO · YOLO11n + ResNet18 · INSPECCIÓN VISUAL</footer>
    </main>
  );
}

function SummaryCard({ label, value, tone }) {
  return (
    <div className={`summary-card ${tone}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}
