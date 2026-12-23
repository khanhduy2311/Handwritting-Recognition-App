let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, canvas.width, canvas.height);

let activePointer = null;
const snapshots = [];
const undoButton = document.getElementById('undo');

function remember() {
  if (snapshots.length === 20) snapshots.shift();
  snapshots.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
  undoButton.disabled = false;
}

function undo() {
  if (!snapshots.length) return;
  activePointer = null;
  ctx.putImageData(snapshots.pop(), 0, 0);
  undoButton.disabled = !snapshots.length;
  resetResult();
}

undoButton.addEventListener('click', undo);
document.addEventListener('keydown', event => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z' && !event.shiftKey) {
    event.preventDefault();
    undo();
  }
});

function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [
    (event.clientX - rect.left - canvas.clientLeft) * canvas.width / canvas.clientWidth,
    (event.clientY - rect.top - canvas.clientTop) * canvas.height / canvas.clientHeight
  ];
}

canvas.addEventListener('pointerdown', event => {
  if (activePointer !== null || event.button !== 0) return;
  resetResult();
  remember();
  activePointer = event.pointerId;
  canvas.setPointerCapture(activePointer);
  const [x, y] = point(event);
  ctx.fillStyle = 'black';
  ctx.beginPath();
  ctx.arc(x, y, 10, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(x, y);
});

canvas.addEventListener('pointermove', event => {
  if (event.pointerId !== activePointer) return;
  ctx.lineWidth = 20;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineTo(...point(event));
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(...point(event));
});

for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  canvas.addEventListener(type, event => {
    if (event.pointerId === activePointer) activePointer = null;
  });
}

function clearCanvas() {
  activePointer = null;
  remember();
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  resetResult();
}

const result = document.getElementById('result');
let revision = 0;

function resetResult() {
  revision++;
  result.textContent = 'Prediction: ...';
}

async function predict() {
  const current = ++revision;
  result.textContent = 'Predicting…';
  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({image: canvas.toDataURL('image/png')})
    });
    const data = await response.json();
    if (current !== revision) return;
    if (!response.ok) {
      result.textContent = data.error || 'Please try again.';
      return;
    }
    const scores = data.matches.map(({digit, score}) =>
      digit + ' (' + (100 * score).toFixed(1) + '%)'
    );
    result.textContent = 'Prediction: ' + data.prediction;
    const details = document.createElement('small');
    details.textContent = 'Top scores: ' + scores.join(' · ');
    result.append(details);
  } catch {
    if (current === revision) result.textContent = 'Unable to reach the recognizer. Try again.';
  }
}

document.getElementById('download').addEventListener('click', () => {
  const link = document.createElement('a');
  link.download = 'digit.png';
  link.href = canvas.toDataURL('image/png');
  link.click();
});
