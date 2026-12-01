import { useCallback, useEffect, useState } from 'react'
import './App.css'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'

function App() {
  const [activeTab, setActiveTab] = useState('dashboard')
  const [selectedCamera, setSelectedCamera] = useState(0)
  const [monitor, setMonitor] = useState(null)
  const [loading, setLoading] = useState(false)
  const [message, setMessage] = useState('')
  const [apiError, setApiError] = useState('')

  const refreshStatus = useCallback(async () => {
    try {
      const response = await fetch(`${API}/api/monitor/status`)
      if (!response.ok) throw new Error('Could not fetch monitor status')
      const data = await response.json()
      setMonitor(data)
      setApiError('')
    } catch {
      setApiError('Backend connection unavailable. Please check that FastAPI server is running.')
    }
  }, [])

  useEffect(() => {
    let active = true
    const checkStatus = async () => {
      try {
        const response = await fetch(`${API}/api/monitor/status`)
        if (!response.ok) throw new Error('Could not fetch monitor status')
        const data = await response.json()
        if (active) {
          setMonitor(data)
          setApiError('')
        }
      } catch {
        if (active) {
          setApiError('Backend connection unavailable. Please check that FastAPI server is running.')
        }
      }
    }
    void checkStatus()
    const timer = setInterval(() => {
      void checkStatus()
    }, 1500)
    return () => {
      active = false
      clearInterval(timer)
    }
  }, [])

  const startMonitoring = async (camIdx = selectedCamera) => {
    setLoading(true)
    setMessage('')
    try {
      const response = await fetch(`${API}/api/monitor/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera_index: Number(camIdx) }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not start monitoring')
      setMessage(data.message || 'Monitoring started successfully.')
      await refreshStatus()
    } catch (error) {
      setMessage(error.message)
    } finally {
      setLoading(false)
    }
  }

  const stopMonitoring = async () => {
    setLoading(true)
    setMessage('')
    try {
      const response = await fetch(`${API}/api/monitor/stop`, {
        method: 'POST',
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not stop monitoring')
      setMessage(data.message || 'Monitoring stopped.')
      await refreshStatus()
    } catch (error) {
      setMessage(error.message)
    } finally {
      setLoading(false)
    }
  }

  const calibrateHeadPose = async () => {
    setMessage('')
    try {
      const response = await fetch(`${API}/api/monitor/calibrate`, {
        method: 'POST',
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not calibrate head pose')
      setMessage(data.message || 'Head pose calibration reset. Please look straight ahead.')
      await refreshStatus()
    } catch (error) {
      setMessage(error.message)
    }
  }

  const stats = monitor?.stats || {}
  const evaluation = monitor?.evaluation || {}
  const metrics = evaluation.metrics || {}
  const states = evaluation.states || {}
  const counters = evaluation.counters || {}
  const alerts = evaluation.alerts || {}
  const headPose = evaluation.head_pose || {}
  const calibration = monitor?.calibration || {}
  const phone = monitor?.phone || evaluation.phone || {}
  const phoneModel = monitor?.phone_model || {}
  const distraction = monitor?.distraction || evaluation.distraction || {}
  const distractionModel = monitor?.distraction_model || {}
  const config = monitor?.config || {}
  const running = Boolean(monitor?.monitor_running)
  const previewReady = running && Number(stats.frames_processed) > 0

  const firstValue = (...values) =>
    values.find((value) => value !== undefined && value !== null)

  const formatValue = (value, digits = 3) =>
    typeof value === 'number' ? value.toFixed(digits) : value ?? '—'

  const faceDetected = firstValue(
    evaluation.face_detected,
    evaluation.faceDetected
  )

  const ear = firstValue(
    metrics.ear_avg,
    evaluation.ear_avg,
    evaluation.average_ear,
    evaluation.avg_ear,
    evaluation.ear
  )

  const leftEar = firstValue(metrics.ear_left, evaluation.ear_left)
  const rightEar = firstValue(metrics.ear_right, evaluation.ear_right)

  const mar = firstValue(
    metrics.mar,
    evaluation.mar,
    evaluation.mar_value,
    evaluation.mouth_aspect_ratio
  )

  const status = firstValue(
    states.primary_status,
    evaluation.primary_status,
    evaluation.status,
    running ? 'Monitoring active' : 'Monitoring stopped'
  )

  const drowsy = Boolean(firstValue(
    alerts.drowsiness_warning,
    evaluation.drowsiness_alert,
    evaluation.drowsy_alert,
    evaluation.drowsiness_detected,
    false
  ))

  const yawning = Boolean(firstValue(
    alerts.yawn_alert,
    evaluation.yawn_alert,
    evaluation.yawning_alert,
    evaluation.yawning_detected,
    false
  ))

  const headDirection = firstValue(
    states.head_direction,
    headPose.direction,
    evaluation.head_direction,
    running ? (faceDetected ? 'FORWARD' : 'NO_FACE') : '—'
  )

  const roadAttention = firstValue(
    states.road_attention,
    evaluation.road_attention,
    running ? (faceDetected ? 'ATTENTIVE' : 'NO_FACE') : '—'
  )

  const lookAwayDuration = firstValue(
    counters.look_away_duration,
    evaluation.look_away_duration,
    0.0
  )

  const lookAwayWarning = Boolean(firstValue(
    alerts.look_away_warning,
    evaluation.look_away_warning,
    false
  ))

  const phoneDetected = Boolean(firstValue(
    phone.phone_detected,
    evaluation.phone_detected,
    false
  ))

  const phoneAlert = Boolean(firstValue(
    alerts.phone_alert,
    phone.phone_alert,
    evaluation.phone_alert,
    false
  ))

  const phoneStatus = firstValue(
    phone.phone_detection_status,
    states.phone_status,
    evaluation.phone_detection_status,
    'NO_PHONE'
  )

  const phoneConfidence = firstValue(
    phone.phone_confidence,
    evaluation.phone_confidence,
    0.0
  )

  const yaw = firstValue(metrics.yaw, headPose.yaw, evaluation.yaw)
  const pitch = firstValue(metrics.pitch, headPose.pitch, evaluation.pitch)
  const roll = firstValue(metrics.roll, headPose.roll, evaluation.roll)
  const lookAwayLimit = config.look_away_threshold_seconds ?? 2.0

  const attentionWarningActive = lookAwayWarning
  const anyAlert = drowsy || yawning || attentionWarningActive || phoneAlert
  const distractionAlert = distraction.available && distraction.status === 'DISTRACTION_DETECTED'

  // Build active alerts list for dynamic notification banners
  const activeAlerts = []
  if (drowsy) {
    activeAlerts.push({
      key: 'drowsy',
      title: 'DROWSINESS WARNING: PROLONGED EYE CLOSURE',
      message: `Eyes closed for ${counters.eye_closed_frames ?? 0} frames (threshold: ${config.eye_consecutive_frames ?? 15}). Please pull over safely!`,
    })
  }
  if (yawning) {
    activeAlerts.push({
      key: 'yawn',
      title: 'YAWNING ALERT: SUSTAINED MOUTH OPENING',
      message: `Mouth open for ${counters.mouth_open_frames ?? 0} frames (MAR: ${formatValue(mar, 2)}). Driver fatigue warning.`,
    })
  }
  if (attentionWarningActive) {
    activeAlerts.push({
      key: 'lookaway',
      title: 'LOOK-AWAY WARNING: ATTENTION OFF ROAD',
      message: `Driver looking away (${headDirection}) for ${formatValue(lookAwayDuration, 1)}s (limit: ${lookAwayLimit}s). Keep eyes on the road!`,
    })
  }
  if (phoneAlert) {
    activeAlerts.push({
      key: 'phone',
      title: 'PHONE DETECTED',
      message: `YOLOv8 detected a phone (${(phoneConfidence * 100).toFixed(1)}% confidence). Detection alone does not establish driver use.`,
    })
  }
  if (distractionAlert) {
    activeAlerts.push({
      key: 'distraction',
      title: 'DRIVER DISTRACTION DETECTED',
      message: `${distraction.predicted_class} (${Number(distraction.confidence_percent ?? distraction.confidence * 100).toFixed(1)}% confidence). Focus on driving!`,
    })
  }

  const renderCameraView = () => {
    if (previewReady) {
      return (
        <div className="camera-stream-frame">
          <img
            className="camera-stream"
            src={`${API}/api/monitor/stream`}
            alt="Live camera preview with facial landmarks and head pose overlays"
          />
        </div>
      )
    }
    if (running) {
      return (
        <div className="camera-placeholder">
          <div className="camera-icon">◉</div>
          <h3>Preparing camera preview</h3>
          <p>Monitoring is active. The preview will appear as soon as the first frame is processed.</p>
          <span className="preview-note">WAITING FOR FIRST FRAME</span>
        </div>
      )
    }
    return (
      <div className="camera-placeholder">
        <div className="camera-icon">◉</div>
        <h3>Camera preview unavailable</h3>
        <p>Start monitoring to begin live camera processing.</p>
        <span className="preview-note">CAMERA MONITORING STOPPED</span>
      </div>
    )
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">DF</div>
          <div>
            <strong>DriveSafe</strong>
            <span>Driver Safety System</span>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>
        <div
          className={`nav-item ${activeTab === 'dashboard' ? 'active' : ''}`}
          onClick={() => setActiveTab('dashboard')}
          role="button"
          tabIndex={0}
        >
          <span>▦</span> Dashboard
        </div>
        <div
          className={`nav-item ${activeTab === 'monitor' ? 'active' : ''}`}
          onClick={() => setActiveTab('monitor')}
          role="button"
          tabIndex={0}
        >
          <span>◉</span> Driver Monitor
        </div>
        <div
          className={`nav-item ${activeTab === 'status' ? 'active' : ''}`}
          onClick={() => setActiveTab('status')}
          role="button"
          tabIndex={0}
        >
          <span>▤</span> System Status
        </div>

        <div className="sidebar-bottom">
          <div className="sidebar-status">
            <span className={`status-dot ${running ? 'green' : ''}`} />
            <div>
              <strong>{running ? 'System active' : 'System idle'}</strong>
              <span>Local monitoring service</span>
            </div>
          </div>
          <small>Driver Fatigue &amp; Distraction Monitor</small>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <div className="eyebrow">
              {activeTab === 'dashboard' && 'SAFETY MONITORING / OVERVIEW'}
              {activeTab === 'monitor' && 'REAL-TIME VISION / DRIVER MONITOR'}
              {activeTab === 'status' && 'DIAGNOSTICS / SYSTEM HEALTH'}
            </div>
            <h1>
              {activeTab === 'dashboard' && 'Driver Dashboard'}
              {activeTab === 'monitor' && 'Live Driver Monitor'}
              {activeTab === 'status' && 'System & Hardware Status'}
            </h1>
          </div>
          <div className="topbar-right">
            <span className={`connection-pill ${apiError ? 'offline' : 'online'}`}>
              <span className="status-dot" />
              {apiError ? 'Backend offline' : 'API connection'}
            </span>
            <div className="avatar">DF</div>
          </div>
        </header>

        {apiError && <div className="notice error">{apiError}</div>}
        {message && <div className="notice">{message}</div>}

        {/* Dynamic Alert Banners for Active Safety Warnings */}
        {activeAlerts.map((alert) => (
          <div key={alert.key} className="banner-alert phone-alert-banner">
            <span className="banner-icon">⚠️</span>
            <div className="banner-copy">
              <strong>{alert.title}</strong>
              <span>{alert.message}</span>
            </div>
          </div>
        ))}

        {/* ===================== TAB 1: DASHBOARD ===================== */}
        {activeTab === 'dashboard' && (
          <>
            <section className="welcome-row">
              <div>
                <h2>Monitoring Overview</h2>
                <p>Real-time driver fatigue, road attention, phone use, and learned distraction classification.</p>
              </div>
              <div className={`monitor-badge ${running ? 'active' : ''}`}>
                <span className="status-dot" />
                {running ? 'MONITORING ACTIVE' : 'MONITORING STOPPED'}
              </div>
            </section>

            <section className="metrics-grid">
              <article className="metric-card">
                <div className="metric-top"><span>Face Detection</span><span className="metric-symbol">◎</span></div>
                <div className="metric-value small-value">
                  {faceDetected === true ? 'Detected' : faceDetected === false ? 'Not detected' : '—'}
                </div>
                <div className="metric-foot">{faceDetected === true ? 'Face visible to camera' : 'Waiting for face data'}</div>
              </article>

              <article className="metric-card">
                <div className="metric-top"><span>Eye Aspect Ratio</span><span className="metric-symbol">◉</span></div>
                <div className="metric-value">{formatValue(ear)}</div>
                <div className="metric-foot">Avg EAR · Eye closure indicator</div>
              </article>

              <article className="metric-card">
                <div className="metric-top"><span>Mouth Aspect Ratio</span><span className="metric-symbol">↔</span></div>
                <div className="metric-value">{formatValue(mar)}</div>
                <div className="metric-foot">MAR · Mouth opening indicator</div>
              </article>

              <article className="metric-card">
                <div className="metric-top"><span>Processing Speed</span><span className="metric-symbol">ϟ</span></div>
                <div className="metric-value">{formatValue(stats.fps, 1)}<small> FPS</small></div>
                <div className="metric-foot">{stats.frames_processed ?? 0} frames processed</div>
              </article>
            </section>

            <section className="content-grid">
              <article className="panel camera-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Live Camera Stream</h3>
                    <p>Facial mesh landmarks, head pose, and distraction overlay</p>
                  </div>
                  <span className={`live-tag ${running ? '' : 'muted'}`}>
                    <span className="status-dot" />
                    {running ? 'LIVE' : 'IDLE'}
                  </span>
                </div>

                {renderCameraView()}

                <div className="camera-footer">
                  <div><span className="mini-label">CAMERA</span><strong>Device {config.camera_index ?? selectedCamera}</strong></div>
                  <div><span className="mini-label">FRAMES</span><strong>{stats.frames_processed ?? 0}</strong></div>
                  <div><span className="mini-label">RESOLUTION</span><strong>{previewReady ? 'Active Stream' : 'Standby'}</strong></div>
                </div>
              </article>

              <article className="panel alerts-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Driver Safety Status</h3>
                    <p>Real-time fatigue, attention &amp; phone assessment</p>
                  </div>
                  <span className="shield-icon">✓</span>
                </div>

                <div className={`overall-status ${anyAlert ? 'warning' : ''}`}>
                  <div className="overall-icon">{anyAlert ? '!' : '✓'}</div>
                  <div>
                    <strong>{String(status)}</strong>
                    <span>{anyAlert ? 'Attention required' : 'Current evaluation status'}</span>
                  </div>
                </div>

                <div className="alert-row">
                  <div className="alert-icon eye">◉</div>
                  <div className="alert-copy"><strong>Drowsiness Alert</strong><span>Prolonged eye closure (EAR)</span></div>
                  <span className={`alert-state ${drowsy ? 'warning' : ''}`}>{drowsy ? 'ALERT' : 'CLEAR'}</span>
                </div>

                <div className="alert-row">
                  <div className="alert-icon mouth">↔</div>
                  <div className="alert-copy"><strong>Yawning Alert</strong><span>Prolonged mouth opening (MAR)</span></div>
                  <span className={`alert-state ${yawning ? 'warning' : ''}`}>{yawning ? 'ALERT' : 'CLEAR'}</span>
                </div>

                <div className="alert-row">
                  <div className="alert-icon attention">🧭</div>
                  <div className="alert-copy"><strong>Road Attention</strong><span>Forward gaze &amp; distraction tracking</span></div>
                  <span className={`alert-state ${attentionWarningActive ? 'warning' : roadAttention === 'LOOKING_AWAY' ? 'caution' : ''}`}>
                    {!running ? '—' : attentionWarningActive ? 'ALERT' : roadAttention === 'LOOKING_AWAY' ? 'LOOKING AWAY' : faceDetected ? 'ATTENTIVE' : 'NO FACE'}
                  </span>
                </div>

                <div className="alert-row">
                  <div className="alert-icon phone">📱</div>
                  <div className="alert-copy"><strong>Mobile Phone</strong><span>{phoneModel.available ? `YOLOv8 ready · ${(phoneConfidence * 100).toFixed(1)}% confidence` : phoneModel.error || (phoneModel.status === 'LOADING' ? 'Loading YOLOv8 weights' : 'YOLOv8 unavailable')}</span></div>
                  <span className={`alert-state ${phoneAlert ? 'warning' : phoneDetected ? 'caution' : ''}`}>
                    {!phoneModel.enabled ? 'DISABLED' : phoneAlert ? 'PHONE DETECTED' : phoneModel.status === 'MODEL_UNAVAILABLE' || phoneModel.status === 'ERROR' ? 'UNAVAILABLE' : phoneModel.status === 'LOADING' ? 'LOADING' : !running ? 'STANDBY' : 'CLEAR'}
                  </span>
                </div>

                <div className="alert-row">
                  <div className="alert-icon attention">ML</div>
                  <div className="alert-copy"><strong>Distraction Classifier</strong><span>{distraction.predicted_class ? `${distraction.predicted_class} · ${Number(distraction.confidence_percent ?? distraction.confidence * 100).toFixed(1)}%` : (distraction.error || 'MobileNetV2 ready')}</span></div>
                  <span className={`alert-state ${distractionAlert ? 'warning' : !distractionModel.available ? 'caution' : ''}`}>
                    {!distractionModel.available ? 'MODEL OFFLINE' : !running ? 'STANDBY' : distractionAlert ? 'DISTRACTED' : distraction.status === 'LOW_CONFIDENCE' ? 'UNCERTAIN' : 'ACTIVE'}
                  </span>
                </div>

                <div className="alert-row">
                  <div className="alert-icon face">◎</div>
                  <div className="alert-copy"><strong>Face Visibility</strong><span>Driver face in camera view</span></div>
                  <span className={`alert-state ${faceDetected === false ? 'warning' : ''}`}>
                    {faceDetected === true ? 'CLEAR' : faceDetected === false ? 'CHECK' : '—'}
                  </span>
                </div>

                <div className="control-area">
                  <button className="start-button" onClick={() => startMonitoring(selectedCamera)} disabled={loading || running}>
                    {loading ? 'Please wait…' : '▶  Start Monitoring'}
                  </button>
                  <button className="stop-button" onClick={stopMonitoring} disabled={loading || !running}>
                    ■  Stop Monitoring
                  </button>
                  <button className="calibrate-button" onClick={calibrateHeadPose} disabled={loading || !running}>
                    🎯 Calibrate Neutral Pose
                  </button>
                </div>
              </article>
            </section>

            {/* Dedicated Head Pose, Road Attention & Phone Monitoring Section */}
            <section className="telemetry-section">
              <article className="panel telemetry-panel">
                <div className="panel-heading">
                  <div>
                    <h3>Head Pose, Road Attention &amp; Phone Telemetry</h3>
                    <p>3D facial orientation, forward gaze tracking, and real-time mobile distraction</p>
                  </div>
                  <div className="telemetry-header-right">
                    {running && (
                      <span className={`calibration-tag ${calibration.is_calibrated ? 'calibrated' : ''}`}>
                        {calibration.is_calibrated ? '🎯 Neutral Calibrated' : '⏳ Calibrating Baseline'}
                      </span>
                    )}
                    <span className={`live-tag ${!running ? 'muted' : attentionWarningActive ? 'warning-tag' : roadAttention === 'LOOKING_AWAY' ? 'caution-tag' : ''}`}>
                      <span className="status-dot" />
                      {!running ? 'STANDBY' : attentionWarningActive ? 'LOOK-AWAY WARNING' : roadAttention === 'LOOKING_AWAY' ? 'LOOKING AWAY' : 'ATTENTIVE'}
                    </span>
                  </div>
                </div>

                <div className="telemetry-grid">
                  <div className="telemetry-card">
                    <span className="telemetry-label">HEAD DIRECTION</span>
                    <strong className={`telemetry-val ${headDirection !== 'FORWARD' && headDirection !== '—' && headDirection !== 'NO_FACE' ? 'highlight' : ''}`}>
                      {running ? headDirection : '—'}
                    </strong>
                    <small className="telemetry-sub">Threshold: ±15.0°</small>
                  </div>

                  <div className="telemetry-card">
                    <span className="telemetry-label">YAW (LEFT / RIGHT)</span>
                    <strong className="telemetry-val">
                      {running && faceDetected && typeof yaw === 'number' ? `${yaw > 0 ? '+' : ''}${yaw.toFixed(1)}°` : '—'}
                    </strong>
                    <small className="telemetry-sub">Horizontal rotation</small>
                  </div>

                  <div className="telemetry-card">
                    <span className="telemetry-label">PITCH &amp; ROLL</span>
                    <strong className="telemetry-val small">
                      {running && faceDetected && typeof pitch === 'number' && typeof roll === 'number'
                        ? `P: ${pitch > 0 ? '+' : ''}${pitch.toFixed(1)}° · R: ${roll > 0 ? '+' : ''}${roll.toFixed(1)}°`
                        : '—'}
                    </strong>
                    <small className="telemetry-sub">Vertical &amp; tilt angles</small>
                  </div>

                  <div className="telemetry-card">
                    <span className="telemetry-label">LOOK-AWAY DURATION</span>
                    <strong className={`telemetry-val ${attentionWarningActive ? 'warn-val' : ''}`}>
                      {running ? `${formatValue(lookAwayDuration, 1)}s` : '—'}
                      {running && <small className="unit"> / {lookAwayLimit}s</small>}
                    </strong>
                    <small className="telemetry-sub">Continuous look-away timer</small>
                  </div>

                  <div className="telemetry-card">
                    <span className="telemetry-label">ATTENTION STATUS</span>
                    <strong className={`telemetry-val ${attentionWarningActive ? 'warn-val' : roadAttention === 'LOOKING_AWAY' ? 'caution-val' : ''}`}>
                      {running ? roadAttention : '—'}
                    </strong>
                    <small className="telemetry-sub">
                      {attentionWarningActive ? 'Warning: look-away exceeded' : roadAttention === 'LOOKING_AWAY' ? 'Looking off-road' : 'Safe forward focus'}
                    </small>
                  </div>

                  <div className="telemetry-card">
                    <span className="telemetry-label">MOBILE PHONE</span>
                    <strong className={`telemetry-val ${phoneAlert ? 'warn-val' : phoneDetected ? 'caution-val' : ''}`}>
                      {!running ? '—' : phoneAlert ? 'IN USE' : phoneDetected ? 'VISIBLE' : phoneStatus === 'MODEL_UNAVAILABLE' ? 'UNAVAILABLE' : 'NONE'}
                    </strong>
                    <small className="telemetry-sub">
                      {running && phoneDetected
                        ? `Conf: ${(phoneConfidence * 100).toFixed(0)}% · ${phoneStatus}`
                        : phoneStatus === 'MODEL_UNAVAILABLE'
                        ? 'Weights missing'
                        : 'YOLOv8n object detection'}
                    </small>
                  </div>
                </div>
              </article>
            </section>

            <section className="telemetry-section">
              <article className="panel telemetry-panel">
                <div className="panel-heading">
                  <div>
                    <h3>State Farm Distraction Classification</h3>
                    <p>Whole camera frame · MobileNetV2 · inference sampled every five frames</p>
                  </div>
                  <span className={`live-tag ${distractionModel.available ? '' : 'muted'}`}>
                    <span className="status-dot" />{distractionModel.available ? 'MODEL READY' : 'MODEL UNAVAILABLE'}
                  </span>
                </div>
                <div className="distraction-summary">
                  <div><span className="telemetry-label">PREDICTED CATEGORY</span><strong className={`telemetry-val ${distractionAlert ? 'warn-val' : ''}`}>{distraction.available ? distraction.predicted_class : 'Waiting for prediction'}</strong></div>
                  <div><span className="telemetry-label">CONFIDENCE</span><strong className="telemetry-val">{distraction.available ? `${Number(distraction.confidence_percent ?? distraction.confidence * 100).toFixed(1)}%` : '—'}</strong></div>
                  <div><span className="telemetry-label">STATUS</span><strong className={`telemetry-val ${distractionAlert ? 'warn-val' : ''}`}>{distraction.available ? distraction.status.replaceAll('_', ' ') : 'STANDBY'}</strong></div>
                </div>
                {!distractionModel.available && <small className="telemetry-sub">Model path: <code>{distractionModel.model_path || 'models/driver_distraction_mobilenetv2.keras'}</code>. {distractionModel.error || ''}</small>}
              </article>
            </section>
          </>
        )}

        {/* ===================== TAB 2: DRIVER MONITOR ===================== */}
        {activeTab === 'monitor' && (
          <section style={{ marginTop: '20px' }}>
            <div className="welcome-row">
              <div>
                <h2>Driver Vision Monitor</h2>
                <p>Live camera stream with full facial landmark mesh, head pose vector, and driver telemetry.</p>
              </div>
              <div className="camera-select-row">
                <label htmlFor="cam-select" className="mini-label" style={{ margin: 0 }}>CAMERA DEVICE:</label>
                <select
                  id="cam-select"
                  className="camera-select"
                  value={selectedCamera}
                  onChange={(e) => setSelectedCamera(Number(e.target.value))}
                  disabled={running}
                >
                  <option value={0}>Camera 0 (Default)</option>
                  <option value={1}>Camera 1 (External / USB)</option>
                  <option value={2}>Camera 2</option>
                </select>
                <button
                  className="start-button"
                  style={{ minHeight: '34px', padding: '6px 14px' }}
                  onClick={() => startMonitoring(selectedCamera)}
                  disabled={loading || running}
                >
                  ▶ Start
                </button>
                <button
                  className="stop-button"
                  style={{ minHeight: '34px', padding: '6px 14px' }}
                  onClick={stopMonitoring}
                  disabled={loading || !running}
                >
                  ■ Stop
                </button>
                <button
                  className="calibrate-button"
                  style={{ minHeight: '34px', padding: '6px 14px', gridColumn: 'auto' }}
                  onClick={calibrateHeadPose}
                  disabled={loading || !running}
                >
                  🎯 Calibrate
                </button>
              </div>
            </div>

            <article className="panel camera-panel" style={{ marginTop: '14px' }}>
              <div className="panel-heading">
                <div>
                  <h3>Interactive Vision Stream</h3>
                  <p>Real-time OpenCV &amp; MediaPipe video pipeline</p>
                </div>
                <span className={`live-tag ${running ? '' : 'muted'}`}>
                  <span className="status-dot" />
                  {running ? `STREAMING (Device ${config.camera_index ?? selectedCamera})` : 'IDLE'}
                </span>
              </div>

              {renderCameraView()}

              <div className="camera-footer">
                <div><span className="mini-label">STATUS</span><strong>{status}</strong></div>
                <div><span className="mini-label">FPS</span><strong>{formatValue(stats.fps, 1)}</strong></div>
                <div><span className="mini-label">FRAMES</span><strong>{stats.frames_processed ?? 0}</strong></div>
                <div><span className="mini-label">NEUTRAL POSE</span><strong>{calibration.is_calibrated ? 'Calibrated' : 'Pending'}</strong></div>
              </div>
            </article>

            {/* Detailed Driver Monitoring Gauges */}
            <div className="status-grid" style={{ marginTop: '20px' }}>
              <div className="status-card">
                <h4><span>Eye Aspect Ratio (EAR)</span> <span className={`alert-state ${drowsy ? 'warning' : ''}`}>{drowsy ? 'DROWSY' : 'NORMAL'}</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Average EAR</td><td>{formatValue(ear)}</td></tr>
                    <tr><td>Left Eye EAR</td><td>{formatValue(leftEar)}</td></tr>
                    <tr><td>Right Eye EAR</td><td>{formatValue(rightEar)}</td></tr>
                    <tr><td>Threshold</td><td>{config.ear_threshold ?? 0.22}</td></tr>
                    <tr><td>Closed Frames</td><td>{counters.eye_closed_frames ?? 0} / {config.eye_consecutive_frames ?? 15}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>Mouth Aspect Ratio (MAR)</span> <span className={`alert-state ${yawning ? 'warning' : ''}`}>{yawning ? 'YAWNING' : 'NORMAL'}</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Live MAR</td><td>{formatValue(mar)}</td></tr>
                    <tr><td>Threshold</td><td>{config.mar_threshold ?? 0.55}</td></tr>
                    <tr><td>Open Frames</td><td>{counters.mouth_open_frames ?? 0} / {config.mouth_consecutive_frames ?? 20}</td></tr>
                    <tr><td>Mouth State</td><td>{states.mouth_state ?? '—'}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>Head Pose &amp; Orientation</span> <span className={`alert-state ${attentionWarningActive ? 'warning' : ''}`}>{headDirection}</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Direction</td><td>{headDirection}</td></tr>
                    <tr><td>Yaw (L/R)</td><td>{typeof yaw === 'number' ? `${yaw.toFixed(1)}°` : '—'}</td></tr>
                    <tr><td>Pitch (U/D)</td><td>{typeof pitch === 'number' ? `${pitch.toFixed(1)}°` : '—'}</td></tr>
                    <tr><td>Roll (Tilt)</td><td>{typeof roll === 'number' ? `${roll.toFixed(1)}°` : '—'}</td></tr>
                    <tr><td>Baseline Calibrated</td><td>{calibration.is_calibrated ? 'Yes' : 'No'}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>Road Attention</span> <span className={`alert-state ${attentionWarningActive ? 'warning' : roadAttention === 'LOOKING_AWAY' ? 'caution' : ''}`}>{roadAttention}</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Attention State</td><td>{roadAttention}</td></tr>
                    <tr><td>Look-Away Duration</td><td>{formatValue(lookAwayDuration, 1)}s</td></tr>
                    <tr><td>Allowed Limit</td><td>{lookAwayLimit}s</td></tr>
                    <tr><td>Look-Away Frames</td><td>{counters.look_away_frames ?? 0}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>Mobile Phone Distraction</span> <span className={`alert-state ${phoneAlert ? 'warning' : phoneDetected ? 'caution' : ''}`}>{phoneStatus}</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Model</td><td>{phoneModel.available ? 'Ready' : phoneModel.status || 'Unavailable'}</td></tr>
                    <tr><td>Phone Status</td><td>{phoneStatus}</td></tr>
                    <tr><td>Confidence</td><td>{(phoneConfidence * 100).toFixed(1)}%</td></tr>
                    <tr><td>Box Coordinates</td><td>{phone.boxes?.length ? phone.boxes.map((box) => `[${box.x1}, ${box.y1}, ${box.x2}, ${box.y2}]`).join('; ') : 'None'}</td></tr>
                    <tr><td>Proximity Hint</td><td>{phone.proximity_hint || 'None (not a use classification)'}</td></tr>
                    <tr><td>Last Detection</td><td>{phone.last_detection_timestamp ? new Date(phone.last_detection_timestamp * 1000).toLocaleTimeString() : 'None recorded'}</td></tr>
                    <tr><td>Detector Error</td><td>{phone.error || phoneModel.error || 'None'}</td></tr>
                    <tr><td>Alert Triggered</td><td>{phoneAlert ? 'YES' : 'NO'}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>State Farm Classifier</span> <span className={`alert-state ${distractionAlert ? 'warning' : ''}`}>{distraction.predicted_class || 'WAITING'}</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Predicted Class</td><td>{distraction.predicted_class || '—'}</td></tr>
                    <tr><td>Class ID</td><td>{distraction.class_id || '—'}</td></tr>
                    <tr><td>Confidence</td><td>{distraction.confidence_percent ? `${distraction.confidence_percent}%` : '—'}</td></tr>
                    <tr><td>Status</td><td>{distraction.status || 'STANDBY'}</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        )}

        {/* ===================== TAB 3: SYSTEM STATUS ===================== */}
        {activeTab === 'status' && (
          <section style={{ marginTop: '20px' }}>
            <div className="welcome-row">
              <div>
                <h2>System Diagnostics &amp; Telemetry</h2>
                <p>Complete backend service health, hardware connectivity, and computer vision model inventory.</p>
              </div>
              <button
                className="calibrate-button"
                style={{ width: 'auto', gridColumn: 'auto', padding: '8px 18px' }}
                onClick={refreshStatus}
              >
                ⟳ Refresh Diagnostics
              </button>
            </div>

            <div className="status-grid">
              <div className="status-card">
                <h4><span>FastAPI Backend Service</span> <span className={`status-dot ${apiError ? '' : 'green'}`} /></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Service Status</td><td>{apiError ? 'Offline / Unreachable' : 'Online & Healthy'}</td></tr>
                    <tr><td>API Endpoint</td><td><span className="code-pill">{API}</span></td></tr>
                    <tr><td>Monitoring Worker</td><td>{running ? 'Running (Active)' : monitor?.monitor_starting ? 'Initializing' : 'Idle'}</td></tr>
                    <tr><td>Worker Uptime</td><td>{stats.started_at ? `${Math.round(Date.now() / 1000 - stats.started_at)}s` : '—'}</td></tr>
                    <tr><td>Worker Error</td><td>{stats.error || 'None'}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>Video Capture &amp; Hardware</span> <span className={`status-dot ${running ? 'green' : ''}`} /></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Active Camera Index</td><td>Device {config.camera_index ?? selectedCamera}</td></tr>
                    <tr><td>Processing Rate</td><td>{formatValue(stats.fps, 1)} FPS</td></tr>
                    <tr><td>Processed Frames</td><td>{stats.frames_processed ?? 0}</td></tr>
                    <tr><td>Stream Endpoint</td><td><span className="code-pill">/api/monitor/stream</span></td></tr>
                    <tr><td>MJPEG Streaming</td><td>{previewReady ? 'Active' : 'Standby'}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>Vision Model Inventory</span> <span>3 Models</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>Face Mesh Model</td><td><span className="code-pill">face_landmarker.task</span> (Ready)</td></tr>
                    <tr><td>Facial Landmarks</td><td>468 3D Coordinates Tracked</td></tr>
                    <tr><td>Distraction Classifier</td><td><span className="code-pill">MobileNetV2 (10 classes)</span></td></tr>
                    <tr><td>Distraction Model Status</td><td>{distractionModel.available ? 'Ready (Keras)' : 'Unavailable'}</td></tr>
                    <tr><td>Phone Detection Model</td><td><span className="code-pill">yolov8n.pt</span></td></tr>
                    <tr><td>Phone Model Status</td><td>{phoneModel.status || (phoneStatus === 'MODEL_UNAVAILABLE' ? 'Unavailable (weights pending)' : 'Not loaded')}</td></tr>
                    <tr><td>Phone Detection Enabled</td><td>{phoneModel.enabled ? 'Yes' : 'No'}</td></tr>
                    <tr><td>Phone Confidence Threshold</td><td>{phoneModel.confidence_threshold ?? config.phone_confidence_threshold ?? 0.4}</td></tr>
                    <tr><td>Phone Inference Interval</td><td>{phoneModel.inference_interval_frames ?? config.phone_detection_cadence ?? 3} frames</td></tr>
                    <tr><td>Phone Inference Device</td><td>{phoneModel.device || config.phone_device || 'cpu'}</td></tr>
                    <tr><td>Phone Model Error</td><td>{phoneModel.error || 'None'}</td></tr>
                  </tbody>
                </table>
              </div>

              <div className="status-card">
                <h4><span>Thresholds &amp; Configuration</span> <span>Active Values</span></h4>
                <table className="status-table">
                  <tbody>
                    <tr><td>EAR Eye Closure Threshold</td><td>{config.ear_threshold ?? 0.22}</td></tr>
                    <tr><td>Eye Closure Frames Limit</td><td>{config.eye_consecutive_frames ?? 15} frames</td></tr>
                    <tr><td>MAR Yawning Threshold</td><td>{config.mar_threshold ?? 0.55}</td></tr>
                    <tr><td>Yawning Frames Limit</td><td>{config.mouth_consecutive_frames ?? 20} frames</td></tr>
                    <tr><td>Look-Away Warning Limit</td><td>{config.look_away_threshold_seconds ?? 2.0} seconds</td></tr>
                    <tr><td>Head Pose Neutral Calibrated</td><td>{calibration.is_calibrated ? 'Yes' : 'Pending'}</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        )}

        <footer className="footer">
          <span>DriveSafe · Driver Fatigue &amp; Distraction Safety Monitor</span>
          <span>Backend: FastAPI · Vision: MediaPipe + YOLOv8 · Models: MobileNetV2 · Frontend: React</span>
        </footer>
      </main>
    </div>
  )
}

export default App
