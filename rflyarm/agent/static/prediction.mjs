// Keep drafts local. Predictions never call the planner or submit an action.
const prompts = [
  '起飞至 1.5 米并悬停 3 秒。',
  '悬停 3 秒。',
  '保持当前位置 3 秒。',
  '等待 1 秒后张开夹爪。',
  '飞到 1.5 米高度并悬停 3 秒。',
  '飞往坐标 (0, 0, 1.5) 米并悬停 3 秒。',
  '张开夹爪，保持 1 秒后闭合。',
  '打开夹爪，保持 1 秒后闭合。',
  '测试夹爪开合，先闭合再张开。',
  '夹爪闭合后等待 1 秒，再张开。',
  '分析当前仿真状态。',
  '分析上一次实验的高度误差和最大速度。',
  '查看当前飞行高度和速度。',
  '当前夹爪开度是多少？',
  '根据最近一次实验，最终高度与目标相差多少毫米？',
];

// Preserve typed spacing and numeric values, including non-default flight heights.
function candidates(prefix) {
  const altitude = prefix.match(/^(起飞到|起飞至|飞到)\s*(\d+(?:\.\d+)?)(?![\d.])/u);
  if (altitude && Number(altitude[2]) >= 0.8 && Number(altitude[2]) <= 2.5) {
    const start = altitude[1] + ' ' + altitude[2] + ' 米';
    const endings = ['，稳定悬停 3 秒。', '，悬停 3 秒。', '并悬停 3 秒。'];
    if (altitude[1] === '起飞至') endings.reverse();
    if (altitude[1] === '飞到') endings.unshift('高度并悬停 3 秒。');
    return endings.map(ending => start + ending);
  }
  const duration = prefix.match(/^(悬停|保持当前位置|等待)\s*(\d+(?:\.\d+)?)(?![\d.])/u);
  if (duration && Number(duration[2]) >= 0.1 && Number(duration[2]) <= 30) {
    return [duration[1] + ' ' + duration[2] + ' 秒。'];
  }
  return [];
}

function matchSuffix(prefix, candidate) {
  // Match a compact Chinese prefix such as “起飞到1.25米” without rewriting it.
  const compact = prefix.replace(/\s/g, '');
  let i = 0;
  for (const char of compact) {
    while (candidate[i] === ' ') i++;
    if (!candidate.startsWith(char, i)) return '';
    i += char.length;
  }
  const rest = candidate.slice(i);
  return /\s$/.test(prefix) ? rest.trimStart() : rest;
}

export function predict(value, messages, examples, maxLength) {
  const prefix = value.slice(value.lastIndexOf('\n') + 1).trimStart();
  if (!prefix || value.length >= maxLength) return '';
  const recent = messages.filter(m => m.role === 'user').reverse().map(m => m.content);
  for (const text of [...recent, ...candidates(prefix), ...examples, ...prompts]) {
    if (text.includes('\n') || text.length > prefix.length + 60) continue;
    const suffix = matchSuffix(prefix, text);
    if (suffix && suffix.length <= 60 && value.length + suffix.length <= maxLength) return suffix;
  }
  return '';
}

export function attachPrediction(input, ghost, button, messages) {
  const examples = Array.from(document.querySelectorAll('[data-text]'), el => el.dataset.text);
  let composing = false;
  let dismissed = null;
  let suffix = '';

  // Let a wrapping suggestion extend below the last visible line of a scrolled
  // textarea. Never intercept Tab for a suggestion the user cannot see.
  function align() {
    // Browsers can leave a few pixels below the last visible caret.
    const scrolledUp = input.scrollHeight - input.clientHeight - input.scrollTop > 6;
    ghost.hidden = button.hidden = !suffix || scrolledUp;
    const draft = input.parentElement;
    draft.style.paddingBottom = '';
    if (ghost.hidden) return;
    const extra = ghost.scrollHeight - input.scrollTop - input.clientHeight;
    if (extra > 6) draft.style.paddingBottom = Math.ceil(extra) + 'px';
    ghost.scrollTop = input.scrollTop;
  }

  function refresh() {
    const value = input.value;
    if (value !== dismissed) dismissed = null;
    const atEnd = input.selectionStart === value.length && input.selectionEnd === value.length;
    const eligible = document.activeElement === input && atEnd && !composing && dismissed !== value;
    const next = eligible ? predict(value, messages(), examples, input.maxLength) : '';
    if (next === suffix && (!next || ghost.firstElementChild.textContent === value)) return;
    suffix = next;
    ghost.firstElementChild.textContent = suffix ? value : '';
    ghost.lastElementChild.textContent = suffix;
    align();
  }

  function accept() {
    if (ghost.hidden) return;
    input.setRangeText(suffix, input.value.length, input.value.length, 'end');
    dismissed = input.value;
    input.dispatchEvent(new Event('input', {bubbles:true}));
    input.scrollTop = input.scrollHeight;
  }

  function handleKey(event) {
    if (composing || event.isComposing || event.keyCode === 229) return true;
    if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return false;
    if (!suffix || (event.key !== 'Tab' && event.key !== 'Escape')) return false;
    refresh();
    if (ghost.hidden) return false;
    event.preventDefault();
    if (event.key === 'Tab') accept();
    else {
      dismissed = input.value;
      refresh();
    }
    return true;
  }

  input.addEventListener('compositionstart', () => { composing = true; refresh(); });
  input.addEventListener('compositionend', () => { composing = false; refresh(); });
  for (const name of ['focus', 'blur', 'keyup', 'click', 'select', 'selectionchange']) {
    input.addEventListener(name, refresh);
  }
  input.addEventListener('scroll', align);
  new ResizeObserver(align).observe(input);
  // Preserve the caret and the preview when the on-screen shortcut is tapped.
  button.addEventListener('pointerdown', event => event.preventDefault());
  button.addEventListener('click', accept);
  return {refresh, handleKey};
}
