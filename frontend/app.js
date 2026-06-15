/**
 * VAANI — Frontend Application Logic
 * =========================================
 * Handles:
 *   1. Ethics consent page → main app transition
 *   2. Microphone recording (MediaRecorder + AudioContext waveform)
 *   3. Recording management (play, delete, duration)
 *   4. Text input with character counting
 *   5. API calls for voice cloning
 *   6. Audio playback and download
 *   7. Server health monitoring
 */

// ===== Constants =====
const MAX_RECORDINGS = 5;
const MIN_DURATION_SEC = 2;
const MAX_DURATION_SEC = 30;

// ===== State =====
const state = {
    ethicsAccepted: false,
    recordings: [],       // { id, blob, duration }
    isRecording: false,
    isGenerating: false,
    currentAudioUrl: null,
    currentAudioBlob: null,
    // Recording internals
    mediaRecorder: null,
    audioStream: null,
    audioContext: null,
    analyser: null,
    recordingStartTime: null,
    timerInterval: null,
    animationFrameId: null,
    playingId: null,       // id of currently playing recording
    playingAudio: null,    // HTMLAudioElement for playback
};

let nextRecordingId = 1;

// ===== DOM Elements =====
const DOM = {
    // Ethics page
    ethicsPage: document.getElementById('ethics-page'),
    appPage: document.getElementById('app-page'),
    agreeCheckbox: document.getElementById('agree-checkbox'),
    agreeBtn: document.getElementById('agree-btn'),

    // Recorder
    micBtn: document.getElementById('mic-btn'),
    micIcon: null,  // set after DOM ready
    stopIcon: null,
    recorderStatus: document.getElementById('recorder-status'),
    recordingIndicator: document.getElementById('recording-indicator'),
    recorderLabel: document.getElementById('recorder-label'),
    timer: document.getElementById('timer'),
    waveformCanvas: document.getElementById('waveform-canvas'),
    recorderHint: document.getElementById('recorder-hint'),
    recordingCount: document.getElementById('recording-count'),
    recordingsList: document.getElementById('recordings-list'),

    // Text input
    textInput: document.getElementById('text-input'),
    charCount: document.getElementById('char-count'),

    // Generate
    generateBtn: document.getElementById('generate-btn'),

    // Output states
    loadingState: document.getElementById('loading-state'),
    emptyState: document.getElementById('empty-state'),
    resultState: document.getElementById('result-state'),
    errorState: document.getElementById('error-state'),
    errorText: document.getElementById('error-text'),

    // Audio
    audioPlayer: document.getElementById('audio-player'),
    downloadBtn: document.getElementById('download-btn'),
    regenerateBtn: document.getElementById('regenerate-btn'),
    retryBtn: document.getElementById('retry-btn'),

    // Status
    serverStatus: document.getElementById('server-status'),
};

// Grab svg icons inside mic button
DOM.micIcon = DOM.micBtn.querySelector('.mic-icon');
DOM.stopIcon = DOM.micBtn.querySelector('.stop-icon');

// ===== Ethics Consent =====
DOM.agreeCheckbox.addEventListener('change', () => {
    DOM.agreeBtn.disabled = !DOM.agreeCheckbox.checked;
});

DOM.agreeBtn.addEventListener('click', () => {
    if (DOM.agreeCheckbox.checked) {
        state.ethicsAccepted = true;
        DOM.ethicsPage.classList.remove('active');
        DOM.appPage.classList.add('active');
        checkServerHealth();
    }
});

// ===== Browser Compatibility Check =====
function checkBrowserSupport() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        DOM.recorderLabel.textContent = 'Browser not supported';
        DOM.micBtn.disabled = true;
        DOM.micBtn.title = 'Your browser does not support microphone recording';
        return false;
    }
    if (typeof MediaRecorder === 'undefined') {
        DOM.recorderLabel.textContent = 'MediaRecorder not available';
        DOM.micBtn.disabled = true;
        return false;
    }
    return true;
}

// ===== Microphone Recording =====
DOM.micBtn.addEventListener('click', () => {
    if (state.isRecording) {
        stopRecording();
    } else {
        startRecording();
    }
});

async function startRecording() {
    // Check browser support
    if (!checkBrowserSupport()) return;

    // Check max recordings
    if (state.recordings.length >= MAX_RECORDINGS) {
        alert(`Maximum ${MAX_RECORDINGS} recordings allowed. Delete one to record again.`);
        return;
    }

    try {
        // Request mic access
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        state.audioStream = stream;

        // Set up AudioContext + AnalyserNode for waveform
        state.audioContext = new (window.AudioContext || window.webkitAudioContext)();
        const source = state.audioContext.createMediaStreamSource(stream);
        state.analyser = state.audioContext.createAnalyser();
        state.analyser.fftSize = 256;
        source.connect(state.analyser);

        // Set up MediaRecorder
        const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
            ? 'audio/webm;codecs=opus'
            : 'audio/webm';
        state.mediaRecorder = new MediaRecorder(stream, { mimeType });

        const chunks = [];
        state.mediaRecorder.ondataavailable = (e) => {
            if (e.data.size > 0) chunks.push(e.data);
        };

        state.mediaRecorder.onstop = () => {
            const blob = new Blob(chunks, { type: mimeType });
            const duration = (Date.now() - state.recordingStartTime) / 1000;

            // Enforce minimum duration
            if (duration < MIN_DURATION_SEC) {
                alert(`Recording too short (${duration.toFixed(1)}s). Minimum is ${MIN_DURATION_SEC} seconds.`);
            } else {
                // Add to recordings
                state.recordings.push({
                    id: nextRecordingId++,
                    blob: blob,
                    duration: Math.min(duration, MAX_DURATION_SEC),
                });
                renderRecordings();
                updateGenerateButton();
            }

            cleanupRecordingState();
        };

        // Start recording
        state.mediaRecorder.start(100); // collect data every 100ms
        state.isRecording = true;
        state.recordingStartTime = Date.now();

        // Update UI
        DOM.micBtn.classList.add('recording');
        DOM.micIcon.style.display = 'none';
        DOM.stopIcon.style.display = 'block';
        DOM.recordingIndicator.classList.add('active');
        DOM.recorderLabel.textContent = 'Recording...';
        DOM.micBtn.title = 'Stop Recording';

        // Start timer
        updateTimer();
        state.timerInterval = setInterval(updateTimer, 100);

        // Start waveform
        drawWaveform();

        // Auto-stop at max duration
        setTimeout(() => {
            if (state.isRecording) {
                stopRecording();
            }
        }, MAX_DURATION_SEC * 1000);

    } catch (err) {
        console.error('Microphone access error:', err);
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
            alert('Microphone access denied. Please allow microphone permission in your browser settings and try again.');
        } else if (err.name === 'NotFoundError') {
            alert('No microphone found. Please connect a microphone and try again.');
        } else {
            alert('Could not access microphone: ' + err.message);
        }
    }
}

function stopRecording() {
    if (!state.isRecording || !state.mediaRecorder) return;
    state.mediaRecorder.stop();
    state.isRecording = false;
}

function cleanupRecordingState() {
    // Stop timer
    clearInterval(state.timerInterval);
    state.timerInterval = null;

    // Stop waveform animation
    if (state.animationFrameId) {
        cancelAnimationFrame(state.animationFrameId);
        state.animationFrameId = null;
    }

    // Clear waveform canvas
    const canvas = DOM.waveformCanvas;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Stop audio stream tracks
    if (state.audioStream) {
        state.audioStream.getTracks().forEach(t => t.stop());
        state.audioStream = null;
    }

    // Close audio context
    if (state.audioContext) {
        state.audioContext.close().catch(() => {});
        state.audioContext = null;
    }

    state.mediaRecorder = null;
    state.analyser = null;

    // Reset UI
    DOM.micBtn.classList.remove('recording');
    DOM.micIcon.style.display = 'block';
    DOM.stopIcon.style.display = 'none';
    DOM.recordingIndicator.classList.remove('active');
    DOM.recorderLabel.textContent = 'Click to record';
    DOM.micBtn.title = 'Start Recording';
    DOM.timer.textContent = '0:00';

    // Update count
    DOM.recordingCount.textContent = state.recordings.length;

    // Disable mic button if max reached
    DOM.micBtn.disabled = state.recordings.length >= MAX_RECORDINGS;
}

function updateTimer() {
    if (!state.recordingStartTime) return;
    const elapsed = (Date.now() - state.recordingStartTime) / 1000;
    const mins = Math.floor(elapsed / 60);
    const secs = Math.floor(elapsed % 60);
    DOM.timer.textContent = `${mins}:${secs.toString().padStart(2, '0')}`;
}

// ===== Waveform Visualization =====
function drawWaveform() {
    if (!state.analyser) return;

    const canvas = DOM.waveformCanvas;
    const ctx = canvas.getContext('2d');
    const bufferLength = state.analyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    // Ensure canvas dimensions match its CSS size
    canvas.width = canvas.offsetWidth * (window.devicePixelRatio || 1);
    canvas.height = canvas.offsetHeight * (window.devicePixelRatio || 1);
    ctx.scale(window.devicePixelRatio || 1, window.devicePixelRatio || 1);
    const drawWidth = canvas.offsetWidth;
    const drawHeight = canvas.offsetHeight;

    function draw() {
        if (!state.analyser) return;
        state.animationFrameId = requestAnimationFrame(draw);

        state.analyser.getByteTimeDomainData(dataArray);

        ctx.clearRect(0, 0, drawWidth, drawHeight);

        // Background glow
        const gradient = ctx.createLinearGradient(0, 0, drawWidth, 0);
        gradient.addColorStop(0, 'rgba(99, 102, 241, 0.05)');
        gradient.addColorStop(0.5, 'rgba(139, 92, 246, 0.08)');
        gradient.addColorStop(1, 'rgba(99, 102, 241, 0.05)');
        ctx.fillStyle = gradient;
        ctx.fillRect(0, 0, drawWidth, drawHeight);

        // Draw waveform
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#6366f1';
        ctx.shadowColor = '#6366f1';
        ctx.shadowBlur = 6;
        ctx.beginPath();

        const sliceWidth = drawWidth / bufferLength;
        let x = 0;

        for (let i = 0; i < bufferLength; i++) {
            const v = dataArray[i] / 128.0;
            const y = (v * drawHeight) / 2;
            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
            x += sliceWidth;
        }

        ctx.lineTo(drawWidth, drawHeight / 2);
        ctx.stroke();
        ctx.shadowBlur = 0;
    }

    draw();
}

// ===== Recordings List =====
function renderRecordings() {
    DOM.recordingsList.innerHTML = '';
    DOM.recordingCount.textContent = state.recordings.length;
    DOM.micBtn.disabled = state.recordings.length >= MAX_RECORDINGS;

    for (const rec of state.recordings) {
        const mins = Math.floor(rec.duration / 60);
        const secs = Math.floor(rec.duration % 60);
        const durationStr = `${mins}:${secs.toString().padStart(2, '0')}`;
        const isPlaying = state.playingId === rec.id;

        const item = document.createElement('div');
        item.className = 'recording-item';
        item.setAttribute('data-id', rec.id);
        item.innerHTML = `
            <div class="recording-info">
                <div class="recording-icon">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
                        <path d="M19 10v2a7 7 0 0 1-14 0v-2"/>
                    </svg>
                </div>
                <div>
                    <div class="recording-name">Recording ${rec.id}</div>
                    <div class="recording-duration">${durationStr}</div>
                </div>
            </div>
            <div class="recording-actions">
                <button class="recording-play" data-id="${rec.id}" title="${isPlaying ? 'Stop' : 'Play'}">
                    ${isPlaying
                        ? `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`
                        : `<svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor"><polygon points="5 3 19 12 5 21 5 3"/></svg>`
                    }
                </button>
                <button class="recording-delete" data-id="${rec.id}" title="Delete">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <line x1="18" y1="6" x2="6" y2="18"/>
                        <line x1="6" y1="6" x2="18" y2="18"/>
                    </svg>
                </button>
            </div>
        `;
        DOM.recordingsList.appendChild(item);
    }

    // Attach event handlers
    document.querySelectorAll('.recording-play').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const id = parseInt(e.currentTarget.dataset.id);
            togglePlayRecording(id);
        });
    });

    document.querySelectorAll('.recording-delete').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const id = parseInt(e.currentTarget.dataset.id);
            deleteRecording(id);
        });
    });
}

function togglePlayRecording(id) {
    // If currently playing this recording, stop it
    if (state.playingId === id && state.playingAudio) {
        state.playingAudio.pause();
        state.playingAudio = null;
        state.playingId = null;
        renderRecordings();
        return;
    }

    // Stop any other playback
    if (state.playingAudio) {
        state.playingAudio.pause();
        state.playingAudio = null;
    }

    const rec = state.recordings.find(r => r.id === id);
    if (!rec) return;

    const url = URL.createObjectURL(rec.blob);
    const audio = new Audio(url);
    state.playingAudio = audio;
    state.playingId = id;
    renderRecordings();

    audio.play();
    audio.onended = () => {
        URL.revokeObjectURL(url);
        state.playingAudio = null;
        state.playingId = null;
        renderRecordings();
    };
}

function deleteRecording(id) {
    // Stop playback if playing this clip
    if (state.playingId === id && state.playingAudio) {
        state.playingAudio.pause();
        state.playingAudio = null;
        state.playingId = null;
    }

    state.recordings = state.recordings.filter(r => r.id !== id);
    renderRecordings();
    updateGenerateButton();
}

// ===== Text Input =====
DOM.textInput.addEventListener('input', () => {
    DOM.charCount.textContent = DOM.textInput.value.length;
    updateGenerateButton();
});

function updateGenerateButton() {
    const hasRecordings = state.recordings.length > 0;
    const hasText = DOM.textInput.value.trim().length > 0;
    DOM.generateBtn.disabled = !hasRecordings || !hasText || state.isGenerating;
}

// ===== Generate =====
DOM.generateBtn.addEventListener('click', generateSpeech);
DOM.regenerateBtn.addEventListener('click', generateSpeech);
DOM.retryBtn.addEventListener('click', generateSpeech);

async function generateSpeech() {
    if (state.recordings.length === 0 || !DOM.textInput.value.trim()) return;

    state.isGenerating = true;
    updateGenerateButton();
    showState('loading');

    try {
        // Build FormData
        const formData = new FormData();
        formData.append('text', DOM.textInput.value.trim());

        for (let i = 0; i < state.recordings.length; i++) {
            const rec = state.recordings[i];
            formData.append('voice_samples', rec.blob, `recording_${i}.webm`);
        }

        // Send request
        const response = await fetch('/api/clone', {
            method: 'POST',
            body: formData,
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.detail || `Server error: ${response.status}`);
        }

        // Get audio blob
        const audioBlob = await response.blob();

        // Clean up previous audio
        if (state.currentAudioUrl) {
            URL.revokeObjectURL(state.currentAudioUrl);
        }

        // Create new audio URL
        state.currentAudioBlob = audioBlob;
        state.currentAudioUrl = URL.createObjectURL(audioBlob);

        // Play audio
        DOM.audioPlayer.src = state.currentAudioUrl;
        showState('result');

    } catch (error) {
        console.error('Generation failed:', error);
        DOM.errorText.textContent = error.message || 'An unexpected error occurred';
        showState('error');
    } finally {
        state.isGenerating = false;
        updateGenerateButton();
    }
}

// ===== Download =====
DOM.downloadBtn.addEventListener('click', () => {
    if (!state.currentAudioBlob) return;

    const link = document.createElement('a');
    link.href = state.currentAudioUrl;
    link.download = `vaani_clone_${Date.now()}.wav`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
});

// ===== UI State Management =====
function showState(stateName) {
    DOM.loadingState.style.display = 'none';
    DOM.emptyState.style.display = 'none';
    DOM.resultState.style.display = 'none';
    DOM.errorState.style.display = 'none';

    switch (stateName) {
        case 'loading':
            DOM.loadingState.style.display = 'flex';
            break;
        case 'empty':
            DOM.emptyState.style.display = 'flex';
            break;
        case 'result':
            DOM.resultState.style.display = 'flex';
            break;
        case 'error':
            DOM.errorState.style.display = 'flex';
            break;
    }
}

// ===== Server Health Check =====
async function checkServerHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();

        const statusEl = DOM.serverStatus;
        const dot = statusEl.querySelector('.status-dot');
        const text = statusEl.querySelector('span:last-child');

        if (data.models_loaded) {
            dot.className = 'status-dot online';
            text.textContent = 'Models Ready';
        } else {
            dot.className = 'status-dot';
            text.textContent = 'Models Loading...';
            setTimeout(checkServerHealth, 5000);
        }
    } catch (error) {
        const dot = DOM.serverStatus.querySelector('.status-dot');
        const text = DOM.serverStatus.querySelector('span:last-child');
        dot.className = 'status-dot offline';
        text.textContent = 'Server Offline';
        setTimeout(checkServerHealth, 10000);
    }
}

// Initial health check (delayed until app page is shown)
if (state.ethicsAccepted) {
    checkServerHealth();
}
