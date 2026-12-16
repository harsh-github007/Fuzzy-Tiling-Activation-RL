const el = id => document.getElementById(id);
let archive, pairs, chart, env = 'cartpole', view = '1';
const css = token => getComputedStyle(document.documentElement).getPropertyValue(token).trim();
const fmt = n => n.toFixed(1).replace('-', '−');
const modes = [['0.01','u = 0.01'], ['1','u = 1'], ['100','u = 100'], ['plain','Plain FTA'], ['tanh','tanh'], ['base','Baselines'], ['all','All']];
const name = label => label.replace('DQN-FTA-tanh', 'tanh + FTA').replace('DQN-FTA', 'FTA').replace(', k=20)', ')');
function keep({label}) {
  switch (view) {
    case 'all': return true;
    case 'plain': return label.startsWith('DQN-FTA (');
    case 'tanh': return label.includes('tanh');
    case 'base': return !label.includes('tanh') && (!label.startsWith('DQN-FTA') || label.includes('u=20,'));
    default: return label.includes('u=' + view + ',');
  }
}
function plot(agents, experiment) {
  if (!window.Chart) {
    el('resChart').parentElement.textContent = 'Chart unavailable. Final returns are listed below.';
    return;
  }
  const palette = [css('--graph'),css('--negative'), '#47b881', '#c984c9', '#bda13b', '#8d85e3', '#e66f91', '#58afa5', css('--ink')];
  const datasets = [];
  agents.forEach((agent,index) => {
    const color = palette[index];
    const xy = key => agent.steps.map((x,i) => ({x, y:agent[key][i]}));
    const dash = agent.label.startsWith('DQN-FTA (') ? [6,4] : [];
    datasets.push({label:name(agent.label), data:xy('mean'), borderColor:color, backgroundColor:color, borderWidth:2.4, borderDash:dash, pointRadius:0, pointHoverRadius:4});
    if (el('bands').checked) {
      const band = {borderWidth:0, pointRadius:0, pointHoverRadius:0, backgroundColor:color+'1e', order:1, band:true};
      datasets.push({...band, data:xy('lo'), fill:false}, {...band, data:xy('hi'), fill:'-1'});
    }
  });
  const ink = css('--muted'), grid = css('--line');
  const axis = title => ({display:true, text:title, color:ink});
  const opts = {
    responsive:true, maintainAspectRatio:false, animation:false, parsing:false,
    interaction:{mode:'index',intersect:false},
    scales:{
      x:{type:'linear', grid:{color:grid}, title:axis('Training steps'), ticks:{color:ink, callback:v => v ? v/1000+'k' : '0',maxTicksLimit:6}},
      y:{grid:{color:grid},title:axis(experiment.ylabel),ticks:{color:ink,maxTicksLimit:7}}
    },
    plugins:{
      legend:{position:'bottom',onClick:null, labels:{color:ink,boxWidth:15,boxHeight:3,padding:16,filter:item=>!datasets[item.datasetIndex].band}},
      tooltip:{filter:t=>!t.dataset.band,callbacks:{
        title:items=>items[0].raw.x.toLocaleString('en-US')+' steps',
        label:t=>t.dataset.label+'  '+fmt(t.raw.y)
      }}
    }
  };
  chart?.destroy();
  chart = new window.Chart(el('resChart'), {type:'line',data:{datasets},options:opts});
}
export function refreshChart() {
  if (!archive) return;
  const experiment = archive.experiments[env], agents = experiment.agents.filter(keep);
  const first = agents[0];
  el('sample').textContent = first.seeds + ' seeds · ' + first.total_steps.toLocaleString('en-US') + ' steps';
  for (const button of el('viewChips').children) {
    button.hidden = button.dataset.view === 'base' && env !== 'lunarlander';
    button.setAttribute('aria-pressed',button.dataset.view === view);
  }
  for (const button of el('expChips').children) button.setAttribute('aria-pressed',button.dataset.exp === env);
  el('tableBody').replaceChildren();
  for (const a of agents) {
    const row = el('tableBody').insertRow();
    const th = document.createElement('th');
    th.scope = 'row';
    th.textContent = name(a.label);
    row.append(th);
    row.insertCell().textContent = fmt(a.final_mean);
    row.insertCell().textContent = '±' + fmt(a.final_ci);
  }
  const pair = pairs.find(p=>p.environment === env && p.u === Number(view));
  el('resNote').textContent = pair ?
    'At u = ' + view + ', the paired difference (tanh minus plain) was ' +
    (pair.effect > 0 ? '+' : '') + fmt(pair.effect) + ' points. The 95% interval runs from ' +
    fmt(pair.effect - pair.half_width) + ' to ' + fmt(pair.effect + pair.half_width) + '.' :
    view === 'base' ? 'This view compares the two ReLU baselines with the original FTA setting of u = 20.' :
    'Choose a single bound to compare tanh and plain FTA at matching seed numbers.';
  plot(agents,experiment);
}

export async function results() {
  const read = async file => {
    const response = await fetch('results/' + file + '.json');
    if (!response.ok) throw new Error('Missing experiment data');
    return response.json();
  };
  try {
    [archive, pairs] = await Promise.all([read('summary'),read('paired')]);
  } catch {
    el('rerun').innerHTML = '<p>The interactive data could not load. <a class="inline" href="https://github.com/harsh-github007/Fuzzy-Tiling-Activation-RL/blob/main/results/results.md">View the saved results on GitHub</a></p>';
    return;
  }
  if (window.Chart) window.Chart.defaults.font.family = css('--sans');
  for (const [key,label] of modes) {
    const button = document.createElement('button');
    button.textContent = label;
    button.dataset.view = key;
    button.onclick = () => {
      view = key;
      el('bands').checked = !isNaN(+key);
      refreshChart();
    };
    el('viewChips').append(button);
  }
  for (const button of el('expChips').children) {
    button.onclick = () => {
      env = button.dataset.exp;
      if (env === 'cartpole' && view === 'base') view = '1';
      refreshChart();
    };
  }
  el('bands').oninput = refreshChart;
  refreshChart();
}
