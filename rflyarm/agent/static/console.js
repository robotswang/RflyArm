import { attachPrediction } from './prediction.mjs';
import { attachWorkspace, askInline } from './workspace.mjs';
const $ = selector => document.querySelector(selector);
const all = selector => document.querySelectorAll(selector);
const input = $('#assistantInput'), dialogueInput = $('#dialogueInput');
let dialogue = false;
const activeInput = () => dialogue ? dialogueInput : input;
const messagesForMode = () => (dialogue ? state?.dialogue : state?.messages) ?? [];
const busyForMode = () => dialogue ? (state?.dialogue_busy ? 'dialogue' : '') : state?.busy;
const frame = $('#frame');
const pane = $('#conversation');
if (location.hash.length > 1) {
  sessionStorage.setItem('rflySession', location.hash.slice(1));
  history.replaceState(null, '', '/');
}
const token = sessionStorage.getItem('rflySession');
let state, previousChat, previousLogs, previousMetrics;
let tab = 'status', live = false, posting = false, currentURL;
let errorTimer;
const prediction = attachPrediction(input, $('#prediction'), $('#accept'), () => state?.messages ?? []);
const labels = {off:'仿真已停止', starting:'正在加载 Isaac Sim…', stopping:'正在停止仿真…', ready:'等待相机画面…'};

function node(tag, text, cls) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
}
function alertUser(message, sticky=false) {
  clearTimeout(errorTimer);
  $('#feedback').textContent = message;
  $('#feedback').hidden = !message;
  if (!sticky) errorTimer = setTimeout(() => $('#feedback').hidden = true, 6000);
}
async function api(action, body) {
  const res = await fetch('/api/' + action, {
    headers: {Authorization:'Bearer ' + token, 'Content-Type':'application/json'},
    method: body ? 'POST' : 'GET',
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(({project_chat:220000,suggest_code:65000,artifact:30000})[action] ?? 5000),
  });
  if (res.status === 403) throw Error('请使用启动终端中带会话令牌的完整链接打开控制台。');
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw Error(err.error || '请求未成功，请刷新状态后重试。');
  }
  if (res.status === 204) return null;
  return action === 'frame' || action === 'artifact' ? res.blob() : res.json();
}
async function action(name, body={}) {
  if (posting && name !== 'stop') return false;
  posting = true;
  updateInput();
  try {
    await api(name, body);
    alertUser('');
    await refresh();
    return true;
  } catch (err) {
    alertUser(err.message);
    return false;
  } finally {
    posting = false;
    updateInput();
  }
}
function updateInput() {
  prediction.refresh();
  const locked = !state || posting || Boolean(busyForMode());
  $('#send').disabled = locked || !activeInput().value.trim();
  $('#reset').disabled = locked || !messagesForMode().length;
}
function updateFrame(visible) {
  frame.hidden = !visible;
  $('#loading').hidden = visible;
  $('.cameraLabel').classList.toggle('green',visible);
  $('#cameraState').textContent = visible ? '实时画面' : '暂无画面';
  if (!visible && currentURL) {
    frame.removeAttribute('src');
    URL.revokeObjectURL(currentURL);
    currentURL = null;
  }
}
async function preview() {
  try {
    if (state?.phase === 'ready' && !document.hidden) {
      const blob = await api('frame');
      if (blob && state?.phase === 'ready') {
        const next = URL.createObjectURL(blob);
        frame.src = next;
        if (currentURL) URL.revokeObjectURL(currentURL);
        currentURL = next;
      }
      updateFrame(Boolean(blob && state?.phase === 'ready'));
    } else if (state?.phase !== 'ready') {
      updateFrame(false);
    }
  } catch {
    updateFrame(false);
  } finally {
    setTimeout(preview, state?.phase === 'ready' && !document.hidden ? 100 : 400);
  }
}
const fmt = v => (Math.abs(v) < 0.0005 ? 0 : v).toFixed(3);
const percent = x => Math.round((x + 1) * 50);
function clock(seconds) {
  const cs = Math.round(seconds * 100);
  const two = n => String(Math.floor(n)).padStart(2,'0');
  return two(cs/6000) + ':' + two(cs%6000/100) + '.' + two(cs%100);
}
function status(s) {
  const f = s.feedback;
  const connected = f.ready;
  const off = s.phase === 'off';
  $('#ros span').textContent = connected ? 'ROS 2 已连接' :
    ({off:'未连接',starting:'仿真启动中',ready:'等待反馈',stopping:'正在停止'})[s.phase];
  $('#ros').classList.toggle('green',connected);
  $('#power').disabled = s.phase === 'stopping';
  $('#power').classList.toggle('start',off);
  $('#power span').textContent = off ? '启动仿真' : '停止仿真';
  $('#power use').setAttribute('href',off ? '#play' : '#stop');
  $('#loading span').textContent = labels[s.phase];
  $('#clockValue').textContent = connected ? clock(f.sim_time_s) : '--:--.--';
  $('#alt').textContent = connected ? fmt(f.position[2]) : '—';
  $('#speedValue').textContent = connected ? fmt(Math.hypot(...f.velocity)) : '—';
  $('#aperture').textContent = connected ? percent(f.gripper) : '—';
  $('#flight').textContent = !connected ? '—' : f.locked ? '已锁定' : f.active ?
    ({position:'位置控制',velocity:'速度控制',braking:'制动中'})[f.mode] || '飞行中' : '待机';
  all('#xyz b').forEach((el,i) => el.textContent = connected ? fmt(f.position[i]) : '—');
}
function metricGrid(result) {
  const grid = node('div',null,'metrics');
  for (const [name,value] of [
    ['仿真用时',result.duration_s.toFixed(2)+' s'], ['最高高度',fmt(result.max_altitude_m)+' m'],
    ['最大线速度',fmt(result.max_speed_mps)+' m/s'], ['最终夹爪开度',percent(result.final_gripper)+'%'],
    ['最终高度',fmt(result.final_position[2])+' m'], ['完成步骤',result.steps+' 步']
  ]) {
    const cell = node('div',name);
    cell.append(node('b',value));
    grid.append(cell);
  }
  return grid;
}
function stepText(step) {
  switch(step.action) {
    case 'takeoff': return '起飞至 1 m';
    case 'move_to': return '飞往 ('+[step.x, step.y, step.z].join(', ')+') m';
    case 'wait': return '地面等待 '+step.seconds+' s';
    case 'hold': return '空中悬停 '+step.seconds+' s';
    case 'gripper': return '夹爪开度 '+Number(((step.value+1)*50).toFixed(4))+'%';
  }
}
function planBlock(steps, pending, executing) {
  const box = node('div', null, 'plan');
  box.append(node('strong',pending ? '待确认的实验计划' : executing ? '执行中的实验计划' : '实验计划'));
  if (pending?.experiment) box.append(node('div','实验目录 · '+pending.experiment));
  steps.forEach((step, i) => {
    const line = node('div',null,'step');
    line.append(node('b',i+1), node('span',stepText(step)));
    box.append(line);
  });
  if (pending) {
    const buttons = node('div',null,'actions');
    for (const [label,name,cls] of [['确认执行','confirm','primary'],['取消','discard','secondary']]) {
      const button = node('button',label,cls);
      button.disabled = Boolean(state?.busy);
      button.onclick = async () => {
        if (name === 'confirm' && workspace.dirty(pending.experiment)) {
          return alertUser('此实验还有未保存的修改，请打开实验目录重新预览。');
        }
        button.disabled = true;
        if (await action(name,{id:pending.id})) {
          if (name === 'confirm') selectTab('logs');
        } else button.disabled = false;
      };
      buttons.append(button);
    }
    if (!pending.experiment) {
      const save = node('button','存为实验');
      save.id = 'importPlan';
      save.onclick = () => workspace.open({steps});
      buttons.append(save);
    }
    box.append(buttons);
  }
  return box;
}
function conversation() {
  const messages = messagesForMode();
  const busy = busyForMode(), pending = dialogue ? null : state?.pending;
  const key = JSON.stringify([dialogue, messages, busy, pending]);
  if (key === previousChat) return;
  $('#welcome').hidden = messages.length > 0;
  const fragment = document.createDocumentFragment();
  for (const [i,m] of messages.entries()) {
    const el = node('div',m.content,m.role);
    const last = i === messages.length-1;
    if (!dialogue && m.role === 'result') {
      el.replaceChildren(node('strong','✓ '+m.content), metricGrid(m.metrics));
    }
    fragment.append(el);
    if (!dialogue && m.steps?.length) fragment.append(planBlock(m.steps, last && pending, last && busy === 'executing'));
  }
  if (busy) {
    const notices = {planning:'DeepSeek Flash 正在分析…',dialogue:'DeepSeek Flash 正在回复…',
      executing:'实验执行中，进度见运行日志…',project:'ROS 2 项目运行中，进度见运行日志…'};
    fragment.append(node('div',notices[busy],'notice'));
  }
  $('#messages').replaceChildren(fragment);
  pane.scrollTop = pane.scrollHeight;
  $('.model').title = '本次会话累计 '+(state?.tokens ?? 0)+' tokens';
  previousChat = key;
}
function selectMode(plain) {
  if (plain === dialogue) return;
  dialogue = plain;
  $('#chatMode').setAttribute('aria-pressed', !plain);
  $('#dialogueMode').setAttribute('aria-pressed', plain);
  input.disabled = $('#assistantDraft').hidden = $('#assistantIntro').hidden = plain;
  dialogueInput.disabled = dialogueInput.hidden = $('#dialogueIntro').hidden = !plain;
  $('#actionHint').hidden = $('#tabHint').hidden = plain;
  $('#dialogueHint').hidden = !plain;
  if (live) alertUser('');
  conversation();
  updateInput();
}
$('#chatMode').onclick = () => selectMode(false);
$('#dialogueMode').onclick = () => selectMode(true);
function logs(items) {
  const output = $('#logs');
  const follow = output.scrollHeight-output.scrollTop-output.clientHeight < 28;
  output.replaceChildren();
  for (const item of items) {
    const entry = node('div',null,item.level);
    entry.append(node('time',item.time),node('span',item.text));
    output.append(entry);
  }
  if (follow) output.scrollTop = output.scrollHeight;
  $('#latest').replaceChildren(output.lastElementChild.cloneNode(true));
}
let ticket = 0;
async function refresh() {
  const request = ++ticket;
  try {
    const s = await api('state');
    if (request !== ticket) return;
    state = s;
    if (!live) alertUser('');
    live = true;
    status(s);
    workspace.update(s);
    const events = JSON.stringify(s.logs);
    const metrics = JSON.stringify(s.result);
    conversation();
    if (events !== previousLogs) logs(s.logs);
    if (metrics !== previousMetrics) {
      $('#result').replaceChildren(s.result ? metricGrid(s.result) : node('p','完成一次实验后，在这里查看测量结果。'));
    }
    input.placeholder = s.pending ? '发送新要求会撤销当前计划…' : '输入实验要求，或询问仿真状态…';
    previousLogs = events;
    previousMetrics = metrics;
    updateInput();
  } catch (err) {
    if (request !== ticket) return;
    state = undefined;
    live = false;
    status({feedback:{},phase:'off'});
    workspace.update(null);
    $('#power').disabled = true;
    $('#loading span').textContent = '本地服务未连接';
    alertUser(err.message.includes('令牌') ? err.message : '本地服务连接中断，正在重连…',true);
    updateInput();
  }
}
async function poll() {
  await refresh();
  setTimeout(poll, document.hidden ? 3000 : live ? 350 : 1600);
}
function selectTab(name) {
  tab = name;
  for (const b of all('[data-tab]')) {
    const selected = b.dataset.tab === name;
    b.setAttribute('aria-pressed', selected);
    $('#'+b.dataset.tab).hidden = !selected;
  }
  if (name === 'logs') $('#logs').scrollTop = $('#logs').scrollHeight;
}
for (const b of all('[data-tab]')) b.onclick = () => selectTab(b.dataset.tab);
for (const b of all('[data-text]')) b.onclick = () => {
  input.value = b.dataset.text;
  input.focus();
  updateInput();
};
$('#power').onclick = async () => {
  if (!state) return;
  const start = state.phase === 'off';
  if (await action(start ? 'start' : 'stop')) selectTab('status');
};
$('#reset').onclick = async () => {
  const plain = dialogue;
  const ok = await askInline($('#chatConfirm'),
    plain ? '清空纯对话记录？' : '清空实验助手记录？',
    plain ? '实验助手的对话和计划会保留。' : '将清空对话、待确认计划和最近的实验结果。仿真状态会保留。',
    '确认清空');
  if (ok && plain === dialogue && !$('#reset').disabled) action(plain ? 'clear_dialogue' : 'clear');
};
$('#expandView').onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $('#viewport').requestFullscreen();
  } catch {
    alertUser('当前浏览器不支持全屏预览');
  }
};
$('#export').onclick = () => {
  if (!state) return;
  const value = {status:state.feedback, logs:state.logs, result:state.result}[tab];
  if (!value) return alertUser('暂时没有可导出的实验结果');
  download(value,'rflyarm-'+tab+'-'+Date.now()+'.json');
};
function download(value, filename) {
  const url = URL.createObjectURL(value instanceof Blob ? value : new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
  const a = node('a');
  a.download = filename;
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}
input.oninput = dialogueInput.oninput = updateInput;
input.onkeydown = dialogueInput.onkeydown = event => {
  if (dialogue ? event.isComposing || event.keyCode === 229 : prediction.handleKey(event)) return;
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    if (!$('#send').disabled) $('#composer').requestSubmit();
  }
};
$('#composer').onsubmit = async event => {
  event.preventDefault();
  const field = activeInput(), text = field.value;
  // Explicit directory commands stay local, including errors such as a duplicate name.
  const create = !dialogue && /^\/?新建(实验|项目)(?:目录)?(?:\s+|[：:]\s*)(\S+)$/u.exec(text.trim());
  if (create) {
    const created = await workspace.open({name:create[2],template:create[1] === '项目' ? 'ros2' : 'action'});
    if (created && field.value === text) field.value = '';
  } else if (text.trim() && await action(dialogue ? 'dialogue' : 'chat',{text}) && field.value === text) {
    field.value = '';
  }
  updateInput();
};
const workspace = attachWorkspace({api,refresh,selectTab,node,metricGrid,download,alertUser,
  showPlan() {
    selectMode(false);
    pane.scrollTop = pane.scrollHeight;
  }
});
poll();
preview();
