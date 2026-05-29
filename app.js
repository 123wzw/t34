const KEYPOINT_NAMES = {
    0: '鼻子',
    1: '左眼',
    2: '右眼',
    3: '左耳',
    4: '右耳',
    5: '左肩',
    6: '右肩',
    7: '左肘',
    8: '右肘',
    9: '左腕',
    10: '右腕',
    11: '左髋',
    12: '右髋',
    13: '左膝',
    14: '右膝',
    15: '左踝',
    16: '右踝'
};

const SKELETON_CONNECTIONS = [
    [5, 6],
    [5, 7],
    [7, 9],
    [6, 8],
    [8, 10],
    [5, 11],
    [6, 12],
    [11, 12],
    [11, 13],
    [13, 15],
    [12, 14],
    [14, 16],
    [0, 1],
    [0, 2],
    [1, 3],
    [2, 4],
    [0, 5],
    [0, 6]
];

const CONFIG = {
    MAX_INFERENCE_WIDTH: 640,
    MAX_INFERENCE_HEIGHT: 640,
    INFERENCE_TIMEOUT: 5000,
    MIN_CONFIDENCE: 0.3,
    MAX_IMAGE_SIZE: 4096,
    MAX_POSES: 6,
    TOUCH_DISTANCE_THRESHOLD: 80,
    MIN_POSE_SCORE: 0.3
};

let detector = null;
let videoStream = null;
let isCameraRunning = false;
let animationId = null;
let isProcessing = false;
let currentImageSource = null;
let scaleFactor = { x: 1, y: 1 };
let personColors = new Map();
let personColorIndex = 0;

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const hiddenCanvas = document.getElementById('hiddenCanvas');
const hiddenCtx = hiddenCanvas.getContext('2d');
const video = document.getElementById('video');

const statusText = document.getElementById('statusText');
const loader = document.getElementById('loader');
const infoPanel = document.getElementById('infoPanel');
const keypointsList = document.getElementById('keypointsList');

async function loadModel() {
    try {
        statusText.textContent = '正在加载 MoveNet 多人检测模型...';
        
        await tf.ready();
        
        const modelConfig = {
            modelType: poseDetection.movenet.modelType.MULTIPOSE_LIGHTNING,
            enableTracking: true,
            trackerType: poseDetection.TrackerType.BoundingBox
        };
        
        detector = await poseDetection.createDetector(
            poseDetection.SupportedModels.MoveNet,
            modelConfig
        );
        
        statusText.textContent = '多人检测模型加载完成！';
        loader.classList.add('hidden');
        enableControls();
        
    } catch (error) {
        console.error('模型加载失败:', error);
        statusText.textContent = '模型加载失败，请刷新页面重试';
        loader.classList.add('hidden');
    }
}

const PERSON_COLOR_PALETTE = [
    { main: '#FF6B6B', glow: 'rgba(255, 107, 107, 0.6)' },
    { main: '#4ECDC4', glow: 'rgba(78, 205, 196, 0.6)' },
    { main: '#45B7D1', glow: 'rgba(69, 183, 209, 0.6)' },
    { main: '#96CEB4', glow: 'rgba(150, 206, 180, 0.6)' },
    { main: '#FFEAA7', glow: 'rgba(255, 234, 167, 0.6)' },
    { main: '#DDA0DD', glow: 'rgba(221, 160, 221, 0.6)' },
    { main: '#98D8C8', glow: 'rgba(152, 216, 200, 0.6)' },
    { main: '#F7DC6F', glow: 'rgba(247, 220, 111, 0.6)' },
    { main: '#BB8FCE', glow: 'rgba(187, 143, 206, 0.6)' },
    { main: '#85C1E9', glow: 'rgba(133, 193, 233, 0.6)' }
];

function getPersonColor(personId) {
    if (!personColors.has(personId)) {
        const colorIndex = personColorIndex % PERSON_COLOR_PALETTE.length;
        personColors.set(personId, PERSON_COLOR_PALETTE[colorIndex]);
        personColorIndex++;
    }
    return personColors.get(personId);
}

function resetPersonColors() {
    personColors.clear();
    personColorIndex = 0;
}

function calculateDistance(point1, point2) {
    const dx = point1.x - point2.x;
    const dy = point1.y - point2.y;
    return Math.sqrt(dx * dx + dy * dy);
}

function getHandKeypoints(pose) {
    const wrists = [9, 10];
    const elbows = [7, 8];
    const hands = [];
    
    wrists.forEach(idx => {
        const kp = pose.keypoints[idx];
        if (kp && kp.score >= CONFIG.MIN_CONFIDENCE) {
            hands.push({ ...kp, name: KEYPOINT_NAMES[idx], type: 'wrist' });
        }
    });
    
    elbows.forEach(idx => {
        const kp = pose.keypoints[idx];
        if (kp && kp.score >= CONFIG.MIN_CONFIDENCE) {
            hands.push({ ...kp, name: KEYPOINT_NAMES[idx], type: 'elbow' });
        }
    });
    
    return hands;
}

function calculatePersonDistances(poses) {
    const interactions = [];
    
    for (let i = 0; i < poses.length; i++) {
        for (let j = i + 1; j < poses.length; j++) {
            const pose1 = poses[i];
            const pose2 = poses[j];
            
            const hands1 = getHandKeypoints(pose1);
            const hands2 = getHandKeypoints(pose2);
            
            let minDistance = Infinity;
            let closestPair = null;
            
            hands1.forEach(h1 => {
                hands2.forEach(h2 => {
                    const dist = calculateDistance(h1, h2);
                    if (dist < minDistance) {
                        minDistance = dist;
                        closestPair = { hand1: h1, hand2: h2 };
                    }
                });
            });
            
            if (closestPair) {
                const isTouching = minDistance <= CONFIG.TOUCH_DISTANCE_THRESHOLD;
                interactions.push({
                    person1: i,
                    person2: j,
                    distance: minDistance,
                    closestPair,
                    isTouching
                });
            }
        }
    }
    
    return interactions;
}

function drawInteractionLine(interaction) {
    const p1 = interaction.closestPair.hand1;
    const p2 = interaction.closestPair.hand2;
    const isTouching = interaction.isTouching;
    const distance = interaction.distance;
    
    ctx.save();
    
    if (isTouching) {
        const gradient = ctx.createLinearGradient(p1.x, p1.y, p2.x, p2.y);
        gradient.addColorStop(0, '#FFD700');
        gradient.addColorStop(0.5, '#FF6B6B');
        gradient.addColorStop(1, '#FFD700');
        
        ctx.shadowColor = '#FFD700';
        ctx.shadowBlur = 20;
        ctx.strokeStyle = gradient;
        ctx.lineWidth = 6;
        ctx.setLineDash([]);
        
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
        
        ctx.shadowBlur = 0;
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
        
        const midX = (p1.x + p2.x) / 2;
        const midY = (p1.y + p2.y) / 2;
        ctx.font = 'bold 16px Arial';
        ctx.fillStyle = '#FFD700';
        ctx.textAlign = 'center';
        ctx.fillText('⚡ 碰触!', midX, midY - 15);
        
    } else if (distance < CONFIG.TOUCH_DISTANCE_THRESHOLD * 3) {
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
        ctx.lineWidth = 2;
        ctx.setLineDash([10, 10]);
        
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.stroke();
    }
    
    ctx.restore();
}

function updateInteractionPanel(interactions, poses) {
    let panel = document.getElementById('interactionPanel');
    if (!panel) {
        panel = document.createElement('div');
        panel.id = 'interactionPanel';
        panel.className = 'interaction-panel';
        panel.hidden = true;
        panel.innerHTML = `
            <h3>🎯 多人交互检测</h3>
            <div class="interaction-content" id="interactionContent"></div>
        `;
        document.querySelector('.container').appendChild(panel);
    }
    
    const content = document.getElementById('interactionContent');
    
    if (interactions.length === 0) {
        panel.hidden = true;
        return;
    }
    
    panel.hidden = false;
    content.innerHTML = '';
    
    interactions.forEach((interaction) => {
        const item = document.createElement('div');
        item.className = 'interaction-item';
        
        const color1 = getPersonColor(interaction.person1);
        const color2 = getPersonColor(interaction.person2);
        
        const touchStatus = interaction.isTouching 
            ? '<span class="touch-status touching">⚡ 正在碰触!</span>'
            : `<span class="touch-status">距离: ${Math.round(interaction.distance)}px</span>`;
        
        item.innerHTML = `
            <div class="person-indicators">
                <span class="person-dot" style="background: ${color1.main}"></span>
                <span>人物 ${interaction.person1 + 1}</span>
                <span class="arrow">↔</span>
                <span class="person-dot" style="background: ${color2.main}"></span>
                <span>人物 ${interaction.person2 + 1}</span>
            </div>
            ${touchStatus}
        `;
        
        content.appendChild(item);
    });
}

function enableControls(enabled = true) {
    document.getElementById('imageBtn').disabled = !enabled || isProcessing;
    document.getElementById('cameraBtn').disabled = !enabled || isProcessing;
}

function setProcessing(processing, message = '') {
    isProcessing = processing;
    const imageBtn = document.getElementById('imageBtn');
    const cameraBtn = document.getElementById('cameraBtn');
    
    if (processing) {
        loader.classList.remove('hidden');
        statusText.textContent = message || '正在处理...';
        imageBtn.disabled = true;
        cameraBtn.disabled = true;
    } else {
        loader.classList.add('hidden');
        if (!message) {
            statusText.textContent = '模型加载完成！';
        }
        enableControls(true);
    }
}

function calculateScale(originalWidth, originalHeight) {
    let scaleX = 1;
    let scaleY = 1;
    
    if (originalWidth > CONFIG.MAX_INFERENCE_WIDTH || originalHeight > CONFIG.MAX_INFERENCE_HEIGHT) {
        scaleX = CONFIG.MAX_INFERENCE_WIDTH / originalWidth;
        scaleY = CONFIG.MAX_INFERENCE_HEIGHT / originalHeight;
        const scale = Math.min(scaleX, scaleY);
        scaleX = scale;
        scaleY = scale;
    }
    
    return { scaleX, scaleY };
}

function preprocessImageForInference(source) {
    const originalWidth = source.videoWidth || source.width;
    const originalHeight = source.videoHeight || source.height;
    
    const { scaleX, scaleY } = calculateScale(originalWidth, originalHeight);
    const inferWidth = Math.round(originalWidth * scaleX);
    const inferHeight = Math.round(originalHeight * scaleY);
    
    scaleFactor = {
        x: originalWidth / inferWidth,
        y: originalHeight / inferHeight
    };
    
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = inferWidth;
    tempCanvas.height = inferHeight;
    const tempCtx = tempCanvas.getContext('2d');
    
    tempCtx.drawImage(source, 0, 0, inferWidth, inferHeight);
    
    return {
        canvas: tempCanvas,
        inferWidth,
        inferHeight,
        originalWidth,
        originalHeight
    };
}

function scaleKeypoints(keypoints) {
    return keypoints.map(kp => ({
        ...kp,
        x: kp.x * scaleFactor.x,
        y: kp.y * scaleFactor.y
    }));
}

async function detectWithTimeout(source, timeout = CONFIG.INFERENCE_TIMEOUT) {
    const inferencePromise = detector.estimatePoses(source);
    
    const timeoutPromise = new Promise((_, reject) => {
        setTimeout(() => {
            reject(new Error('推理超时，图片可能过大'));
        }, timeout);
    });
    
    return Promise.race([inferencePromise, timeoutPromise]);
}

function validateImageSize(width, height) {
    if (width > CONFIG.MAX_IMAGE_SIZE || height > CONFIG.MAX_IMAGE_SIZE) {
        return {
            valid: false,
            message: `图片尺寸过大 (${width}x${height})，最大支持 ${CONFIG.MAX_IMAGE_SIZE}x${CONFIG.MAX_IMAGE_SIZE}`
        };
    }
    return { valid: true };
}

document.getElementById('imageBtn').addEventListener('click', () => {
    if (!isProcessing) {
        document.getElementById('imageInput').click();
    }
});

document.getElementById('imageInput').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    
    if (isProcessing) return;
    
    stopCamera();
    resetPersonColors();
    
    const img = new Image();
    
    img.onload = async () => {
        try {
            URL.revokeObjectURL(img.src);
            
            const validation = validateImageSize(img.width, img.height);
            if (!validation.valid) {
                alert(validation.message);
                return;
            }
            
            setProcessing(true, `正在处理图片 (${img.width}x${img.height})...`);
            
            resizeCanvas(img.width, img.height);
            ctx.drawImage(img, 0, 0);
            currentImageSource = img;
            
            await new Promise(resolve => setTimeout(resolve, 50));
            
            await detectAndDraw(img, false);
            
        } catch (error) {
            console.error('图片处理失败:', error);
            statusText.textContent = '处理失败: ' + error.message;
            updateInteractionPanel([]);
        } finally {
            setProcessing(false);
            e.target.value = '';
        }
    };
    
    img.onerror = () => {
        alert('图片加载失败，请检查文件格式');
        URL.revokeObjectURL(img.src);
        e.target.value = '';
        updateInteractionPanel([]);
    };
    
    img.src = URL.createObjectURL(file);
});

document.getElementById('cameraBtn').addEventListener('click', startCamera);
document.getElementById('stopCameraBtn').addEventListener('click', stopCamera);

async function startCamera() {
    try {
        resetPersonColors();
        currentImageSource = null;
        
        videoStream = await navigator.mediaDevices.getUserMedia({
            video: { 
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: 'user'
            }
        });
        
        video.srcObject = videoStream;
        video.hidden = false;
        
        video.onloadedmetadata = () => {
            resizeCanvas(video.videoWidth, video.videoHeight);
            isCameraRunning = true;
            document.getElementById('cameraBtn').disabled = true;
            document.getElementById('stopCameraBtn').disabled = false;
            detectFrame();
        };
        
    } catch (error) {
        console.error('摄像头启动失败:', error);
        statusText.textContent = '无法访问摄像头，请检查权限设置';
    }
}

function stopCamera() {
    if (videoStream) {
        videoStream.getTracks().forEach(track => track.stop());
        videoStream = null;
    }
    
    if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }
    
    isCameraRunning = false;
    video.hidden = true;
    document.getElementById('cameraBtn').disabled = false;
    document.getElementById('stopCameraBtn').disabled = true;
    
    resetPersonColors();
    updateInteractionPanel([]);
}

function resizeCanvas(width, height) {
    canvas.width = width;
    canvas.height = height;
    hiddenCanvas.width = width;
    hiddenCanvas.height = height;
}

async function detectFrame() {
    if (!isCameraRunning || !detector || isProcessing) return;
    
    hiddenCtx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
    
    const showOriginal = document.getElementById('showOriginal').checked;
    if (showOriginal) {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    } else {
        ctx.fillStyle = '#1a1a2e';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
    }
    
    await detectAndDraw(hiddenCanvas, true);
    
    animationId = requestAnimationFrame(detectFrame);
}

async function detectAndDraw(source, isVideo = false) {
    if (!detector) return;
    
    const startTime = performance.now();
    
    try {
        const preprocessInfo = preprocessImageForInference(source);
        
        const preprocessTime = performance.now() - startTime;
        
        const inferStartTime = performance.now();
        let poses = await detectWithTimeout(preprocessInfo.canvas, CONFIG.INFERENCE_TIMEOUT);
        
        poses = poses.filter(pose => 
            pose.score >= CONFIG.MIN_POSE_SCORE && 
            pose.keypoints.some(kp => kp.score >= CONFIG.MIN_CONFIDENCE)
        );
        
        const inferenceTime = (performance.now() - startTime).toFixed(1);
        const pureInferenceTime = (performance.now() - inferStartTime).toFixed(1);
        
        if (poses.length > 0) {
            poses.forEach(pose => {
                pose.keypoints = scaleKeypoints(pose.keypoints);
            });
            
            if (!isVideo) {
                const showOriginal = document.getElementById('showOriginal').checked;
                if (!showOriginal && currentImageSource) {
                    ctx.fillStyle = '#1a1a2e';
                    ctx.fillRect(0, 0, canvas.width, canvas.height);
                }
            }
            
            drawResults(poses);
            
            const interactions = calculatePersonDistances(poses);
            
            interactions.forEach(interaction => {
                drawInteractionLine(interaction);
            });
            
            updateInfoPanel(poses, inferenceTime, interactions);
            updateInteractionPanel(interactions, poses);
            
            if (poses.length === 1) {
                updateKeypointsList(poses[0]);
            } else {
                keypointsList.hidden = true;
            }
            
            if (!isVideo) {
                console.log(`[性能] 原图: ${preprocessInfo.originalWidth}x${preprocessInfo.originalHeight}, ` +
                    `推理图: ${preprocessInfo.inferWidth}x${preprocessInfo.inferHeight}, ` +
                    `检测人数: ${poses.length}, ` +
                    `预处理: ${preprocessTime.toFixed(1)}ms, ` +
                    `推理: ${pureInferenceTime}ms, ` +
                    `总计: ${inferenceTime}ms`);
            }
        } else {
            updateInfoPanel([], inferenceTime, []);
            keypointsList.hidden = true;
            updateInteractionPanel([]);
        }
        
    } catch (error) {
        console.error('检测失败:', error);
        statusText.textContent = '检测失败: ' + error.message;
        updateInteractionPanel([]);
        if (!isVideo) {
            alert('检测失败: ' + error.message + '\n\n建议: 请尝试使用较小尺寸的图片，或确保图片中有人物。');
        }
    }
}

function drawResults(poses) {
    const showKeypoints = document.getElementById('showKeypoints').checked;
    const showSkeleton = document.getElementById('showSkeleton').checked;
    
    poses.forEach((pose, index) => {
        const personId = pose.id || index;
        const color = getPersonColor(personId);
        
        drawPersonLabel(pose, index, color);
        
        if (showSkeleton) {
            drawSkeleton(pose.keypoints, color);
        }
        
        if (showKeypoints) {
            drawKeypoints(pose.keypoints, color);
        }
    });
}

function drawPersonLabel(pose, index, color) {
    const minConfidence = CONFIG.MIN_CONFIDENCE;
    const nose = pose.keypoints[0];
    
    if (nose && nose.score >= minConfidence) {
        ctx.save();
        ctx.font = 'bold 14px Arial';
        ctx.fillStyle = color.main;
        ctx.textAlign = 'center';
        ctx.shadowColor = 'rgba(0, 0, 0, 0.8)';
        ctx.shadowBlur = 4;
        ctx.fillText(`人物 ${index + 1}`, nose.x, nose.y - 25);
        ctx.restore();
    }
}

function drawKeypoints(keypoints, color) {
    const minConfidence = CONFIG.MIN_CONFIDENCE;
    
    keypoints.forEach((keypoint, index) => {
        if (keypoint.score >= minConfidence) {
            const { x, y } = keypoint;
            
            ctx.save();
            ctx.shadowColor = color.main;
            ctx.shadowBlur = 8;
            
            ctx.beginPath();
            ctx.arc(x, y, 6, 0, 2 * Math.PI);
            ctx.fillStyle = color.main;
            ctx.fill();
            
            ctx.shadowBlur = 0;
            ctx.beginPath();
            ctx.arc(x, y, 8, 0, 2 * Math.PI);
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.8)';
            ctx.lineWidth = 2;
            ctx.stroke();
            
            ctx.restore();
        }
    });
}

function drawSkeleton(keypoints, color) {
    const minConfidence = CONFIG.MIN_CONFIDENCE;
    
    SKELETON_CONNECTIONS.forEach(([i, j]) => {
        const kp1 = keypoints[i];
        const kp2 = keypoints[j];
        
        if (kp1.score >= minConfidence && kp2.score >= minConfidence) {
            ctx.save();
            ctx.shadowColor = color.glow;
            ctx.shadowBlur = 10;
            
            ctx.beginPath();
            ctx.moveTo(kp1.x, kp1.y);
            ctx.lineTo(kp2.x, kp2.y);
            ctx.strokeStyle = color.main;
            ctx.lineWidth = 4;
            ctx.lineCap = 'round';
            ctx.stroke();
            
            ctx.shadowBlur = 0;
            ctx.beginPath();
            ctx.moveTo(kp1.x, kp1.y);
            ctx.lineTo(kp2.x, kp2.y);
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.3)';
            ctx.lineWidth = 6;
            ctx.stroke();
            
            ctx.restore();
        }
    });
}

function getKeypointColor(index) {
    const colors = [
        '#FF6B6B',
        '#4ECDC4',
        '#4ECDC4',
        '#45B7D1',
        '#45B7D1',
        '#96CEB4',
        '#96CEB4',
        '#FFEAA7',
        '#FFEAA7',
        '#DDA0DD',
        '#DDA0DD',
        '#98D8C8',
        '#98D8C8',
        '#F7DC6F',
        '#F7DC6F',
        '#BB8FCE',
        '#BB8FCE'
    ];
    return colors[index] || '#FFFFFF';
}

function getBoneColor(i, j) {
    const upperBody = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    if (upperBody.includes(i) || upperBody.includes(j)) {
        return 'rgba(0, 212, 255, 0.9)';
    }
    return 'rgba(123, 44, 191, 0.9)';
}

function updateInfoPanel(poses, inferenceTime, interactions) {
    infoPanel.hidden = false;
    
    const poseArray = Array.isArray(poses) ? poses : (poses ? [poses] : []);
    
    document.getElementById('personCount').textContent = poseArray.length;
    
    if (poseArray.length > 0) {
        const avgConfidence = poseArray.reduce((total, pose) => {
            return total + pose.keypoints.reduce((sum, kp) => sum + kp.score, 0) / pose.keypoints.length;
        }, 0) / poseArray.length;
        document.getElementById('confidence').textContent = (avgConfidence * 100).toFixed(1) + '%';
    } else {
        document.getElementById('confidence').textContent = '-';
    }
    
    document.getElementById('inferenceTime').textContent = inferenceTime + ' ms';
}

function updateKeypointsList(pose) {
    keypointsList.hidden = false;
    const grid = document.getElementById('keypointsGrid');
    grid.innerHTML = '';
    
    pose.keypoints.forEach((keypoint, index) => {
        const item = document.createElement('div');
        item.className = 'keypoint-item';
        
        const confidence = (keypoint.score * 100).toFixed(0);
        const color = keypoint.score >= 0.5 ? '#00d4ff' : '#e63946';
        
        item.innerHTML = `
            <div class="name">${KEYPOINT_NAMES[index] || index}</div>
            <div class="coord" style="color: ${color}">
                X: ${Math.round(keypoint.x)}<br>
                Y: ${Math.round(keypoint.y)}<br>
                置信度: ${confidence}%
            </div>
        `;
        
        grid.appendChild(item);
    });
}

document.getElementById('showOriginal').addEventListener('change', async () => {
    if (!isCameraRunning && canvas.width > 0 && currentImageSource && !isProcessing) {
        const showOriginal = document.getElementById('showOriginal').checked;
        
        if (showOriginal) {
            ctx.drawImage(currentImageSource, 0, 0, canvas.width, canvas.height);
            await detectAndDraw(currentImageSource, false);
        } else {
            ctx.fillStyle = '#1a1a2e';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
            await detectAndDraw(currentImageSource, false);
        }
    }
});

window.addEventListener('load', loadModel);
window.addEventListener('beforeunload', stopCamera);
