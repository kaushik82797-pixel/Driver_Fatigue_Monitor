import { useCallback, useEffect, useState } from 'react'
import './App.css'

const API = 'http://127.0.0.1:8000'

function App() {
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
    }, 2000)
    return () => {
      active = false
      clearInterval(timer)
    }
  }, [])

  const startMonitoring = async () => {
    setLoading(true)
    setMessage('')
    try {
      const response = await fetch(`${API}/api/monitor/start`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera_index: 0 }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Could not start monitoring')
      setMessage(data.message || 'Monitoring started.')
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
  const lookAwayLimit = monitor?.config?.look_away_threshold_seconds ?? 2.0

  const attentionWarningActive = lookAwayWarning
  const anyAlert = drowsy || yawning || attentionWarningActive || phoneAlert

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
        <div className="nav-item active"><span>▦</span> Dashboard</div>
        <div className="nav-item"><span>◉</span> Driver Monitor</div>
        <div className="nav-item"><span>▤</span> System Status</div>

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
            <div className="eyebrow">SAFETY MONITORING / OVERVIEW</div>
            <h1>Driver Dashboard</h1>
          </div>
          <div className="topbar-right">
            <span className={`connection-pill ${apiError ? 'offline' : 'online'}`}>
              <span className="status-dot" />
              {apiError ? 'Backend offline' : 'API connection'}
            </span>
            <div className="avatar">YS</div>
          </div>
        </header>

        {apiError && <div className="notice error">{apiError}</div>}
        {message && <div className="notice">{message}</div>}

        {/* Severe Mobile Phone Distraction Banner */}
        {phoneAlert && (
          <div className="banner-alert phone-alert-banner">
            <span className="banner-icon">⚠️</span>
            <div className="banner-copy">
              <strong>PHONE USAGE DETECTED</strong>
              <span>Distracted driving risk: Mobile phone held near ear/face. Please keep your hands on the wheel and eyes on the road.</span>
            </div>
          </div>
        )}

        <section className="welcome-row">
          <div>
            <h2>Monitoring Overview</h2>
            <p>Real-time driver fatigue, eye blink, road attention, and mobile phone distraction tracking.</p>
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
            <div className="metric-foot">EAR · Eye closure indicator</div>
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
                <h3>Live Driver Monitor</h3>
                <p>Camera stream with facial mesh, head pose, and phone detection overlay</p>
              </div>
              <span className={`live-tag ${running ? '' : 'muted'}`}>
                <span className="status-dot" />
                {running ? 'LIVE' : 'IDLE'}
              </span>
            </div>

            {previewReady ? (
              <div className="camera-stream-frame">
                <img
                  className="camera-stream"
                  src="http://127.0.0.1:8000/api/monitor/stream"
                  alt="Live camera preview with face landmarks and head pose"
                />
              </div>
            ) : running ? (
              <div className="camera-placeholder">
                <div className="camera-icon">◉</div>
                <h3>Preparing camera preview</h3>
                <p>Monitoring is active. The preview will appear as soon as the first frame is processed.</p>
                <span className="preview-note">WAITING FOR FIRST FRAME</span>
              </div>
            ) : (
              <div className="camera-placeholder">
                <div className="camera-icon">◉</div>
                <h3>Camera preview unavailable</h3>
                <p>Start monitoring to begin camera processing.</p>
                <span className="preview-note">CAMERA MONITORING STOPPED</span>
              </div>
            )}

            <div className="camera-footer">
              <div><span className="mini-label">CAMERA</span><strong>Device {monitor?.config?.camera_index ?? 0}</strong></div>
              <div><span className="mini-label">FRAMES</span><strong>{stats.frames_processed ?? 0}</strong></div>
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
              <div className="alert-copy"><strong>Drowsiness Alert</strong><span>Prolonged eye closure</span></div>
              <span className={`alert-state ${drowsy ? 'warning' : ''}`}>{drowsy ? 'ALERT' : 'CLEAR'}</span>
            </div>

            <div className="alert-row">
              <div className="alert-icon mouth">↔</div>
              <div className="alert-copy"><strong>Yawning Alert</strong><span>Prolonged mouth opening</span></div>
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
              <div className="alert-copy"><strong>Mobile Phone</strong><span>YOLOv8 cell phone detection</span></div>
              <span className={`alert-state ${phoneAlert ? 'warning' : phoneDetected ? 'caution' : ''}`}>
                {!running ? '—' : phoneAlert ? 'PHONE USAGE' : phoneDetected ? 'PHONE VISIBLE' : 'CLEAR'}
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
              <button className="start-button" onClick={startMonitoring} disabled={loading || running}>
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
                  {!running ? '—' : phoneAlert ? 'IN USE' : phoneDetected ? 'VISIBLE' : 'NONE'}
                </strong>
                <small className="telemetry-sub">
                  {running && phoneDetected
                    ? `Conf: ${(phoneConfidence * 100).toFixed(0)}% · ${phoneStatus}`
                    : 'YOLOv8n object detection'}
                </small>
              </div>
            </div>
          </article>
        </section>

        <footer className="footer">
          <span>DriveSafe · Driver Fatigue &amp; Distraction Safety Monitor</span>
          <span>Backend: FastAPI · Vision: MediaPipe + YOLOv8 · Frontend: React</span>
        </footer>
      </main>
    </div>
  )
}

export default App
