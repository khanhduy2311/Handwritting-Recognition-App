let canvas = document.getElementById('canvas');
let ctx = canvas.getContext('2d');
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, canvas.width, canvas.height);

let activePointer = null;

function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [
    (event.clientX - rect.left - canvas.clientLeft) * canvas.width / canvas.clientWidth,
    (event.clientY - rect.top - canvas.clientTop) * canvas.height / canvas.clientHeight
  ];
}

canvas.addEventListener('pointerdown', event => {
  if (activePointer !== null || event.button !== 0) return;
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
  ctx.fillStyle = 'white';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  document.getElementById('result').innerText = 'Prediction: ...';
}

function predict() {
  let dataURL = canvas.toDataURL('image/png');
  fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: dataURL })
  })
  .then(res => res.json())
  .then(data => {
    document.getElementById('result').innerText = 'Prediction: ' + data.prediction;
  });
}
