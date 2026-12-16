import { fta } from './fta.js';

// Orthographic projection of the same FTA used in the playground.
// Increasing tile indices move along the long edge. Height is the output.
export function renderScene(canvas, input, light) {
  const w = 720, h = 470, k = 12;
  const ratio = Math.max(1, Math.min(3, (canvas.clientWidth / w) * window.devicePixelRatio));
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const p = (a, b, z = 0) => [48 + 42 * a + 116 * b, 273 + 10.8 * a - 76 * b - z];
  const ink = light ? '#343539' : '#c5c7cc';
  const accent = light ? '#b43500' : '#ff8851';
  const values = fta(input, -1, 1, k);
  const cursor = (input + 1) * k / 2;
  const path = (pts, fill, stroke, width = 1) => {
    ctx.beginPath();
    pts.forEach(([x, y], i) => i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y));
    if (fill) { ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.lineWidth = width; ctx.strokeStyle = stroke; ctx.stroke(); }
  };
  const line = (a, b, color, width) => path([a, b], null, color, width);
  const label = (s, [x,y], color, size) => {
    ctx.textAlign = 'center';
    ctx.fillStyle = color;
    ctx.font = '500 ' + size + 'px JetBrains,monospace';
    ctx.fillText(s, x, y);
  };
  function ramp(a, b, stops) {
    const grad = ctx.createLinearGradient(...a, ...b);
    stops.forEach((color, i) => grad.addColorStop(i / (stops.length - 1), color));
    return grad;
  }
  // A projected grid shares the tiles' coordinates and fades at the edges.
  for (let i = -16; i < 26; i++) line(p(i,-4), p(i,5), light ? '#15181c28' : '#a9bcc02c');
  for (let j = -14; j < 19; j++) line(p(-14,j/3), p(27,j/3), light ? '#15181c28' : '#a9bcc02c');
  ctx.save();
  ctx.globalCompositeOperation = 'destination-in';
  ctx.translate(360,283);
  ctx.scale(1,.54);
  const mask = ctx.createRadialGradient(0,0,90,0,0,368);
  mask.addColorStop(0,'black');
  mask.addColorStop(1,'transparent');
  ctx.fillStyle = mask;
  ctx.fillRect(-400,-600,800,1100);
  ctx.restore();
  const [gx, gy] = p(cursor,.5,78);
  const glow = ctx.createRadialGradient(gx,gy,10,gx,gy,210);
  glow.addColorStop(0,light?'#ff61203d':'#ff570052');
  glow.addColorStop(1,'#ff4a0000');
  ctx.fillStyle = glow;
  ctx.fillRect(0,0,w,h);

  // Draw back-to-front. The short graphite plinth is the zero baseline.
  function prism(i, base, height, active) {
    const a = i + .065, b = i + .935;
    const top = base + height;
    const A = p(a,0,top), B = p(b,0,top), C = p(b,1,top), D = p(a,1,top);
    const E = p(a,0,base), F = p(b,0,base), G = p(b,1,base);
    const rim = active ? '#ffab6d' : light ? '#9b9ca1' : '#73767c';
    const peak = values[i] === 1;
    let front, side, lid;
    if (active) {
      front = ramp(A, E, peak ? ['#ffb071','#ff6929','#ff4b08','#ff5b12'] : ['#ff833f','#ff530f','#e93603','#c62a02']);
      side = ramp(C,F,peak ? ['#ff963f','#fe5914','#ed3500'] : ['#ff6823','#ed3a05','#b92502']);
      lid = ramp(D,B,peak ? ['#fff0be','#ffab65','#ff8742'] : ['#ffca80','#ff8b43','#ff6a18']);
    } else {
      front = light ? '#afb2b6' : '#242528';
      side = light ? '#c0c2c6' : '#1a1b1e';
      lid = ramp(D,B,light ? ['#fefefe','#dadcdf'] : ['#48494e','#35373b','#28292d']);
    }
    path([E,F,B,A],front,rim);
    path([B,F,G,C],side,rim);
    path([A,B,C,D],lid,active ? '#ffdaab' : rim,1.2);
    if (!active) return;
    for (let z = 7; z < height; z += 7) {
      line(p(a,0,base+z),p(b,0,base+z),'#ffddad45',.8);
      line(p(b,0,base+z),p(b,1,base+z),'#ffc89933',.8);
    }
    line(A,E,'#ffd2a1',1.35);
    line(A,B,'#fff0bd',1.55);
    line(B,C,'#ffe3b4',1.35);
  }
  for (let i = 0; i < k; i++) {
    prism(i,0,16,false);
    if (values[i] > 0) prism(i,16,values[i]*166,true);
  }
  for(let i=0; i<=k; i++){
    line(p(i,-.07),p(i,-.12),ink,1);
    if(i%3===0) label(['−1','−0.5','0','0.5','1'][i/3],p(i,-.23,-13),ink,16);
  }
  const [x,y] = p(cursor,.5,182);
  ctx.setLineDash([3,4]);
  line([x,y],[x,Math.max(32,y-43)],accent,1.4);
  ctx.setLineDash([]);
  ctx.fillStyle = '#231811';
  ctx.beginPath(); ctx.arc(x,y,4,0,2*Math.PI); ctx.fill();
  ctx.strokeStyle = '#ffe7bf'; ctx.lineWidth = 2; ctx.stroke();
  label('z = ' + input.toFixed(2).replace('-', '−'), [x,Math.max(23,y-54)], accent,18);
  canvas.setAttribute('aria-label', 'Input ' + input.toFixed(2) + ' activates ' + values.filter(v=>v!==0).length + ' of 12 tiles with bound 1.');
}

export function sceneInput(canvas, clientX) {
  const rect = canvas.getBoundingClientRect();
  const tile = ((clientX - rect.left) / rect.width * 720 - 106) / 42;
  return Math.min(1, Math.max(-1, tile / 6 - 1));
}
