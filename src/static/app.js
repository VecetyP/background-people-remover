let currentSession = null;
let selectedIds = new Set();
let canvasScaleX = 1;
let canvasScaleY = 1;

// DOM Elements
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const uploadSection = document.getElementById('uploadSection');
const editorSection = document.getElementById('editorSection');
const resultSection = document.getElementById('resultSection');

const sourceImage = document.getElementById('sourceImage');
const bboxCanvas = document.getElementById('bboxCanvas');
const ctx = bboxCanvas.getContext('2d');
const peopleList = document.getElementById('peopleList');

const autoBgBtn = document.getElementById('autoBgBtn');
const resetBtn = document.getElementById('resetBtn');
const inpaintBtn = document.getElementById('inpaintBtn');
const editAgainBtn = document.getElementById('editAgainBtn');

const dilationRange = document.getElementById('dilationRange');
const dilationVal = document.getElementById('dilationVal');

const originalPreview = document.getElementById('originalPreview');
const resultPreview = document.getElementById('resultPreview');
const downloadBtn = document.getElementById('downloadBtn');

// Drag & Drop Event Listeners
['dragenter', 'dragover'].forEach(eventName => {
  dropZone.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
});

['dragleave', 'drop'].forEach(eventName => {
  dropZone.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
  });
});

dropZone.addEventListener('drop', (e) => {
  const files = e.dataTransfer.files;
  if (files.length > 0) handleFileUpload(files[0]);
});

fileInput.addEventListener('change', (e) => {
  if (e.target.files.length > 0) handleFileUpload(e.target.files[0]);
});

dilationRange.addEventListener('input', (e) => {
  dilationVal.textContent = e.target.value;
});

// Upload Function
async function handleFileUpload(file) {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/upload', {
      method: 'POST',
      body: formData
    });

    if (!res.ok) throw new Error('Failed to upload image');

    currentSession = await res.json();
    selectedIds.clear();

    // Show Editor UI
    uploadSection.classList.add('hidden');
    resultSection.classList.add('hidden');
    editorSection.classList.remove('hidden');

    sourceImage.src = currentSession.image_url;
    sourceImage.onload = () => {
      initCanvas();
      renderPeopleList();
      drawBoundingBoxes();
    };

  } catch (err) {
    alert('Error uploading file: ' + err.message);
  }
}

// Canvas Initialization
function initCanvas() {
  const displayW = sourceImage.clientWidth;
  const displayH = sourceImage.clientHeight;

  bboxCanvas.width = displayW;
  bboxCanvas.height = displayH;

  canvasScaleX = displayW / currentSession.width;
  canvasScaleY = displayH / currentSession.height;
}

window.addEventListener('resize', () => {
  if (currentSession && !editorSection.classList.contains('hidden')) {
    initCanvas();
    drawBoundingBoxes();
  }
});

// Canvas Drawing
function drawBoundingBoxes() {
  ctx.clearRect(0, 0, bboxCanvas.width, bboxCanvas.height);

  if (!currentSession || !currentSession.people) return;

  currentSession.people.forEach(person => {
    const [x1, y1, x2, y2] = person.box;
    const isSelected = selectedIds.has(person.id);

    const sx1 = x1 * canvasScaleX;
    const sy1 = y1 * canvasScaleY;
    const sw = (x2 - x1) * canvasScaleX;
    const sh = (y2 - y1) * canvasScaleY;

    // Box colors
    const strokeColor = isSelected ? '#ef4444' : '#10b981';
    const fillColor = isSelected ? 'rgba(239, 68, 68, 0.25)' : 'rgba(16, 185, 129, 0.15)';

    // Draw box
    ctx.lineWidth = isSelected ? 3 : 2;
    ctx.strokeStyle = strokeColor;
    ctx.fillStyle = fillColor;

    ctx.fillRect(sx1, sy1, sw, sh);
    ctx.strokeRect(sx1, sy1, sw, sh);

    // Draw Badge
    const label = `ID [${person.id}] ${isSelected ? '• REMOVE' : ''}`;
    ctx.font = 'bold 12px Inter, sans-serif';
    const textWidth = ctx.measureText(label).width;

    ctx.fillStyle = strokeColor;
    ctx.fillRect(sx1, Math.max(0, sy1 - 22), textWidth + 12, 22);

    ctx.fillStyle = '#ffffff';
    ctx.fillText(label, sx1 + 6, Math.max(14, sy1 - 6));
  });
}

// Canvas Click Event for Bounding Box Selection
bboxCanvas.addEventListener('click', (e) => {
  const rect = bboxCanvas.getBoundingClientRect();
  const clickX = e.clientX - rect.left;
  const clickY = e.clientY - rect.top;

  // Check which boxes contain click point (pick smallest/innermost box if overlapping)
  let clickedPerson = null;

  for (let person of currentSession.people) {
    const [x1, y1, x2, y2] = person.box;
    const sx1 = x1 * canvasScaleX;
    const sy1 = y1 * canvasScaleY;
    const sx2 = x2 * canvasScaleX;
    const sy2 = y2 * canvasScaleY;

    if (clickX >= sx1 && clickX <= sx2 && clickY >= sy1 && clickY <= sy2) {
      clickedPerson = person;
    }
  }

  if (clickedPerson) {
    togglePersonSelection(clickedPerson.id);
  }
});

function togglePersonSelection(personId) {
  if (selectedIds.has(personId)) {
    selectedIds.delete(personId);
  } else {
    selectedIds.add(personId);
  }
  drawBoundingBoxes();
  renderPeopleList();
}

// Render Sidebar Controls
function renderPeopleList() {
  peopleList.innerHTML = '';

  if (!currentSession.people || currentSession.people.length === 0) {
    peopleList.innerHTML = '<p style="color: var(--text-muted); font-size: 0.85rem;">No people detected in photo.</p>';
    return;
  }

  currentSession.people.forEach(person => {
    const isSelected = selectedIds.has(person.id);

    const item = document.createElement('div');
    item.className = `person-item ${isSelected ? 'selected' : ''}`;
    
    item.innerHTML = `
      <div class="person-info">
        <span class="person-badge" style="color: ${isSelected ? '#ef4444' : '#10b981'}">ID [${person.id}]</span>
        <span>Confidence ${Math.round(person.conf * 100)}%</span>
        ${person.is_bg ? '<span class="bg-tag">Background</span>' : ''}
      </div>
      <input type="checkbox" ${isSelected ? 'checked' : ''}>
    `;

    item.addEventListener('click', () => togglePersonSelection(person.id));
    peopleList.appendChild(item);
  });
}

// Auto-select background button
autoBgBtn.addEventListener('click', () => {
  selectedIds.clear();
  currentSession.people.forEach(p => {
    if (p.is_bg) selectedIds.add(p.id);
  });
  drawBoundingBoxes();
  renderPeopleList();
});

// Reset Button
resetBtn.addEventListener('click', () => {
  uploadSection.classList.remove('hidden');
  editorSection.classList.add('hidden');
  resultSection.classList.add('hidden');
  fileInput.value = '';
});

// Inpaint Request
inpaintBtn.addEventListener('click', async () => {
  if (selectedIds.size === 0) {
    alert('Please select at least one person to remove.');
    return;
  }

  const spinner = inpaintBtn.querySelector('.spinner');
  const btnText = inpaintBtn.querySelector('.btn-text');

  spinner.classList.remove('hidden');
  btnText.textContent = 'Inpainting...';
  inpaintBtn.disabled = true;

  try {
    const res = await fetch('/api/inpaint', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: currentSession.session_id,
        remove_ids: Array.from(selectedIds),
        dilation: parseInt(dilationRange.value)
      })
    });

    if (!res.ok) throw new Error('Inpainting request failed');

    const data = await res.json();

    // Show Result View
    originalPreview.src = currentSession.image_url;
    resultPreview.src = data.output_url;
    downloadBtn.href = data.output_url;

    editorSection.classList.add('hidden');
    resultSection.classList.remove('hidden');

  } catch (err) {
    alert('Inpainting failed: ' + err.message);
  } finally {
    spinner.classList.add('hidden');
    btnText.textContent = 'Remove Selected People';
    inpaintBtn.disabled = false;
  }
});

editAgainBtn.addEventListener('click', () => {
  resultSection.classList.add('hidden');
  editorSection.classList.remove('hidden');
});
