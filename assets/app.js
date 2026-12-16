import { fta, tilesUsed, normals } from './fta.js';
import { renderScene, sceneInput } from './scene.js';
import { results, refreshChart } from './results.js';

const $ = id => document.getElementById(id);
const root = document.documentElement;
const light = () => root.dataset.theme === 'light';
const pretty = v => String(v).replace('-', '−');
const fmt = x => pretty(Number(x.toFixed(4)));
function range(id, value) {
  const el = $(id);
  el.style.setProperty('--pct', (el.value - el.min) / (el.max - el.min) * 100 + '%');
  el.setAttribute('aria-valuetext', value);
  $(id + 'Val').textContent = value;
}

function drawScene() {
  const z = +$('demo').value;
  range('demo', pretty(z.toFixed(2)));
  renderScene($('heroPlot'), z, light());
}
const plot = $('heroPlot');
function move(event) {
  $('demo').value = sceneInput(plot, event.clientX);
  drawScene();
}
plot.addEventListener('pointerdown', e => { plot.setPointerCapture(e.pointerId); move(e); });
plot.addEventListener('pointermove', e => { if (plot.hasPointerCapture(e.pointerId)) move(e); });
$('demo').addEventListener('input', drawScene);

function syncTheme() {
  $('theme').setAttribute('aria-label', light() ? 'Switch to dark mode' : 'Switch to light mode');
  document.querySelector('meta[name=theme-color]').content = light() ? '#fafafa' : '#0c0d0e';
  drawScene();
  refreshChart();
}
$('theme').onclick = () => {
  root.dataset.theme = light() ? 'dark' : 'light';
  try { localStorage.setItem('fta-theme', root.dataset.theme); } catch {}
  syncTheme();
};
function menu(open) {
  $('links').classList.toggle('open', open);
  $('menu').setAttribute('aria-expanded', open);
}
$('menu').onclick = () => menu(!$('links').classList.contains('open'));
document.addEventListener('click', e => { if (!$('menu').contains(e.target)) menu(false); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && $('links').classList.contains('open')) { menu(false); $('menu').focus(); }
});
document.addEventListener('focusin', e => { if (!e.target.closest('nav')) menu(false); });
const sections = [...$('links').querySelectorAll('a')];
const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    const id = ['archive', 'pilot', 'expanded'].includes(entry.target.id) ? 'results' : entry.target.id;
    const link = sections.find(a => a.hash === '#' + id);
    if (entry.isIntersecting) {
      sections.forEach(a => a.removeAttribute('aria-current'));
      link?.setAttribute('aria-current', 'location');
    } else link?.removeAttribute('aria-current');
  }
}, {rootMargin: '-15% 0% -65%'});
document.querySelectorAll('section').forEach(s => observer.observe(s));

function drawOverlap() {
  const pair = (label, a, b) => {
    const count = [...a].filter((v,i) => v === '1' && b[i] === '1').length;
    const row = (name, pattern) => '<div class="squares" aria-hidden="true">' + name +
      [...pattern].map(bit => '<span class="' + (bit === '1' ? 'active' : '') + '"></span>').join('') + '</div>';
    return '<div class="row"><h3>' + label + '</h3><span class="mono">' + count +
      ' shared features</span></div>' + row('A',a) + row('B',b);
  };
  $('overlap').innerHTML = pair('Dense layer','1110111101111011','1011110111101111') +
    pair('Sparse layer','0001110000000000','0000000000111000');
}

// Input position and signed tile values use a fixed horizontal scale so even
// very narrow bounds remain legible. Off-scale inputs are pinned to the edge.
const bounds = [.01, .1, .5, 1, 2, 5, 20, 100];
function drawFTA() {
  const input = +$('z').value, u = bounds[+$('u').value], k = +$('k').value;
  const ratio = +$('e').value, transformed = $('tanh1').checked;
  const z = transformed ? Math.tanh(input) : input;
  const delta = 2 * u / k, eta = ratio * delta;
  const values = fta(z, -u, u, k, eta);
  const count = values.filter(v => v !== 0).length, outside = Math.abs(z) > u;
  range('z', pretty(input.toFixed(2)));
  range('u', u);
  range('k', k);
  range('e', ratio.toFixed(2));
  $('actives').textContent = count + ' / ' + k + ' active';
  const svg = $('ftaViz'), w = Math.max(260, Math.round(svg.clientWidth)), h = 245;
  const pad = 18, dx = (w - 2*pad)/k, gap = Math.min(4,dx/5);
  const x = Math.max(pad,Math.min(w-pad,pad + (z+u)/(2*u)*(w-2*pad)));
  const min = Math.min(...values, 0), base = 218 + min*98/(1-min);
  const marker = (transformed ? 'tanh(z) = ' : 'z = ') + fmt(z);
  const text = (x,y,s,col='var(--muted)',anchor='middle') =>
    `<text x="${x}" y="${y}" fill="${col}" text-anchor="${anchor}">${s}</text>`;
  const rect = (x,y,width,height,col) =>
    `<rect x="${x}" y="${y}" width="${width}" height="${height}" fill="${col}" rx="2"/>`;
  let shape = text(Math.max(73,Math.min(w-73,x)),18,marker,'var(--graph)');
  for (let i = 0; i < k; i++) {
    const left = pad + i*dx + gap/2, width = dx-gap, mid = left + width/2;
    const v = values[i], height = Math.abs(v)*98/(1-min);
    const color = v < 0 ? 'var(--negative)' : v > 0 ? 'var(--accent)' : 'var(--line)';
    shape += rect(left,41,width,26,color);
    shape += rect(left,Math.min(base,base-v*98/(1-min)),width,Math.max(height,2),color);
    if (v !== 0 && dx > 41) shape += text(mid, v > 0 ? base-height-7 : base+height+17,fmt(v).toString().length > 4 ? pretty(v.toFixed(2)) : fmt(v),'var(--ink)');
  }
  shape += rect(x-1.5,29,3,46,'var(--ink)');
  shape += text(pad,88,pretty(-u)) + text(w/2,88,'0') + text(w-pad,88,u);
  svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
  svg.innerHTML = shape;
  const entries = values.flatMap((v,i) => v === 0 ? [] : ['Tile ' + (i+1) + ' = ' + (fmt(v) === '0' || fmt(v) === '−0' ? v.toExponential(1) : fmt(v))]);
  svg.setAttribute('aria-label', marker + '. ' + (entries.join(', ') || 'All outputs are zero.'));
  let note = count ? entries.join(' · ') : 'All ' + k + ' outputs are zero.';
  if (outside) note += count ? '. The input is outside the bound but still reaches a fuzzy edge.' : ' This input is beyond every fuzzy edge.';
  else if (!eta) note += '. Hard tiles have no slope inside a tile.';
  else if (min < 0) note += '. Blue bars are negative because the distance exceeds 1 but stays within η.';
  else note += '. ' + (k-count) + ' of ' + k + ' tiles are silent.';
  $('ftaNote').textContent = note;
  $('formula').textContent = 'δ = ' + fmt(delta) + '   ·   η = ' + fmt(eta);
}
['z','u','k','e','tanh1'].forEach(id => $(id).oninput = drawFTA);
$('reset').onclick = () => {
  ['z','u','k','e'].forEach(id => $(id).value = $(id).defaultValue);
  $('tanh1').checked = false;
  drawFTA();
};

const sample = normals(64);
function drawBound() {
  const spread = 10 ** +$('s').value, u = +$('b').value, v = $('match').checked ? u : 1;
  range('s', fmt(spread));
  const zs = sample.map(x => x*spread), ts = zs.map(Math.tanh);
  const strip = (label, inputs, bound) => {
    const used = tilesUsed(inputs,-bound,bound,20);
    return `<div class="row tiles-label">${label} · u = ${bound}<span class="mono">${used.filter(Boolean).length} / 20 used</span></div>
      <div class="tiles" aria-hidden="true">${used.map(on => '<span class="' + (on ? 'active' : '') + '"></span>').join('')}</div>`;
  };
  $('strips').innerHTML = strip('Plain FTA',zs,u) + strip('tanh + FTA',ts,v) + strip('Scaled tanh + FTA', ts.map(x => u*x), u);
  const missed = (xs,bound) => xs.filter(x => fta(x,-bound,bound,20).every(y => y === 0)).length;
  const message = spread > 3 ? 'Large inputs push tanh towards −1 and 1, concentrating values at the edges.' :
    spread < .2 ? 'Small inputs stay near zero even after tanh.' : 'A tile counts as used if any of the 64 inputs produces a nonzero output there.';
  $('boundNote').textContent = `All-zero vectors out of 64 inputs · plain ${missed(zs,u)}, tanh ${missed(ts,v)}, scaled tanh 0. ${message}`;
}
['s','b','match'].forEach(id => $(id).oninput = drawBound);

const figures = [
  ['ftavrelu','ReLU baselines','LunarLander learning curves for three DQN architectures','FTA at u = 20 finished slightly ahead of standard DQN. A wider ReLU network, DQN-Large, performed best. Dotted lines indicate a target network.'],
  ['sweepfta','Bound sweep','LunarLander returns for three tile counts across bounds','On LunarLander the strongest results were near u = 1. Increasing the tile count helped at some wider bounds because it made each tile narrower.'],
  ['bestfta','Tuned FTA','LunarLander comparison of tuned FTA with the original baselines','With u = 1 and 64 tiles, FTA outperformed both ReLU baselines. The comparison also changes tile count relative to the untuned setting.'],
  ['normalizing','Normalisation','LunarLander curves for tanh, Batch Norm and Range Norm before FTA','On LunarLander, only tanh performed well at all three tested bounds (0.01, 1 and 100). Batch Norm improved the wide bound but struggled at the narrow one.'],
  ['cartpole','CartPole','CartPole learning curves with plain FTA and tanh','Plain FTA did best at u = 100 on CartPole. With tanh, the curves for all three bounds were closer together. The plotted training window extends to 300,000 steps.'],
  ['distribution','Across seeds','Distributions of returns over 50 runs per method','Across 50 LunarLander runs per method, DQN and untuned FTA developed two clusters of returns late in training. The tanh runs stayed closer to a single peak.']
];
function showFigure(i) {
  const [file,,alt,note] = figures[i];
  [...$('figChips').children].forEach((el,j) => el.setAttribute('aria-pressed', i === j));
  $('figLink').href = $('figImg').src = 'paper/figures/' + file + '.png';
  $('figImg').alt = alt;
  $('figNote').textContent = note;
}
figures.forEach(([,name],i) => {
  const button = document.createElement('button');
  button.innerHTML = '<span>0' + (i+1) + '</span>' + name;
  button.onclick = () => showFigure(i);
  $('figChips').append(button);
});
showFigure(3);
syncTheme();
drawOverlap();
drawBound();
drawFTA();
new ResizeObserver(drawFTA).observe($('ftaViz'));
new ResizeObserver(drawScene).observe(plot);
document.fonts.ready.then(drawScene);
results();

const measures = document.querySelectorAll('#studyPanel button');
measures.forEach(button => {
  button.onclick = () => {
    for (const option of measures) {
      option.setAttribute('aria-pressed', option === button);
      $(option.getAttribute('aria-controls')).hidden = option !== button;
    }
  };
});

// One row per held-out training seed, ordered by the columns in paired_seeds.csv.
const selectedRuns = JSON.parse($('seedData').textContent);
function drawSeed() {
  const number = Number($('seed').value);
  const scores = selectedRuns[number - 200];
  range('seed',number);
  $('seedHead').textContent = 'Seed ' + number;
  scores.forEach((score,i) => {
    $('seedBody').rows[i].cells[2].textContent = score.toFixed(1);
  });
  const effect = scores[4] - scores[2];
  $('seedNote').textContent = 'Seed ' + number + ' · scaled tanh minus plain FTA at u = 0.01 was ' +
    (effect > 0 ? '+' : '') + pretty(effect.toFixed(1)) + ' points.';
}
$('seed').oninput = drawSeed;
drawSeed();
