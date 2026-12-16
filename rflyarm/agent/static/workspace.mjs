// Project drafts belong to this tab. Runs always refer to a saved revision.
const $ = selector => document.querySelector(selector);
const all = selector => document.querySelectorAll(selector);

export function projectHistory(messages) {
  return messages.slice(-6).map(({role,content}) => ({
    role, content:Array.from(content).slice(0,8192).join(''),
  }));
}

export function reviewProjectFiles(original, proposed) {
  if (!proposed || typeof proposed !== 'object' || Array.isArray(proposed) ||
      Object.values(proposed).some(value => typeof value !== 'string')) {
    throw Error('无法读取建议的文件内容，项目没有改动。');
  }
  if (Object.keys(original).some(key => !Object.hasOwn(proposed,key))) {
    throw Error('建议中缺少已有文件，已阻止删除。请在项目文件页手动管理文件。');
  }
  return Object.keys(proposed).map(key => ({
    key, status:!Object.hasOwn(original,key) ? '新增' : original[key] === proposed[key] ? '未变' :
      proposed[key].trim() ? '修改' : '清空',
  })).sort((a,b) => Number(a.status === '未变') - Number(b.status === '未变') ||
    Number(b.key === 'main.py') - Number(a.key === 'main.py'));
}

// sessionStorage survives a refresh within this tab. Reading a draft never
// consumes it. Also recognize the previous, single-project storage format.
export function editorDrafts(storage) {
  const prefix = 'rflyEditorDraft';
  const key = name => prefix+':'+name;
  return {
    get(name) {
      try {
        const store = storage ?? sessionStorage;
        const draft = JSON.parse(store.getItem(key(name)) ?? store.getItem(prefix));
        if (draft?.name !== name || typeof draft.revision !== 'string') return;
        if (draft.files ? typeof draft.files['main.py'] === 'string' &&
            Object.values(draft.files).every(text => typeof text === 'string') :
            typeof draft.script === 'string') return draft;
      } catch { /* Browser storage may be unavailable. */ }
    },
    put(draft) {
      try {
        (storage ?? sessionStorage).setItem(key(draft.name),JSON.stringify(draft));
      } catch { /* Quota exceeded or storage disabled. */ }
    },
    remove(name) {
      try {
        const store = storage ?? sessionStorage;
        store.removeItem(key(name));
        if (JSON.parse(store.getItem(prefix))?.name === name) store.removeItem(prefix);
      } catch { /* Browser storage may be unavailable. */ }
    },
  };
}

export function restoreEditorDraft(project,draft) {
  if (project.name !== draft.name || (project.kind === 'ros2') !== Boolean(draft.files)) {
    throw Error('草稿与当前项目不匹配。');
  }
  // Keep any files introduced on the server since this draft was created.
  const files = draft.files ? {...project.files,...draft.files} : null;
  return {...draft,revision:project.revision,files};
}

// Keep approvals in the current conversation. Another action invalidates the
// pending choice, including when the user switches projects or edits a file.
export function askInline(box, title, detail, label) {
  if (!box.hidden) return Promise.resolve(null);
  const origin = document.activeElement;
  box.replaceChildren($('#decisionTemplate').content.cloneNode(true));
  box.querySelector('strong').textContent = title;
  box.querySelector('p').textContent = detail;
  const accept = box.querySelector('[data-accept]');
  const cancel = box.querySelector('[data-cancel]');
  accept.textContent = label;
  box.hidden = false;
  return new Promise(resolve => {
    const events = new AbortController();
    const options = {capture:true,signal:events.signal};
    function finish(answer) {
      events.abort();
      box.hidden = true;
      box.replaceChildren();
      if (answer === false) origin?.focus({preventScroll:true});
      resolve(answer);
    }
    for (const type of ['click','input','change','submit']) {
      document.addEventListener(type, event => {
        if (!box.contains(event.target)) finish(null);
      }, options);
    }
    document.addEventListener('keydown', event => {
      if (event.key !== 'Escape' || event.isComposing) return;
      event.preventDefault();
      event.stopPropagation();
      finish(false);
    }, options);
    window.addEventListener('pagehide', () => finish(null),options);
    accept.addEventListener('click', () => finish(true),options);
    cancel.addEventListener('click', () => finish(false),options);
    cancel.focus();
  });
}

export function attachWorkspace({api,refresh,selectTab,showPlan,node,metricGrid,download,alertUser}) {
  const lab = $('#lab'), script = $('#script'), directory = $('#experimentName');
  const template = $('#experimentTemplate'), list = $('#experimentList');
  const paths = $('#fileSelect'), newPath = $('#newFileName');
  const runSelect = $('#runSelect'), runResult = $('#runResult');
  const intro = $('#introText').textContent;
  const encoder = new TextEncoder();
  const threads = new Map();
  const chatInput = $('#projectInput');
  const drafts = editorDrafts();
  let conflict;
  let thread;
  let project, imported, record, files, path, review;
  let state, running, stopping = false;

  function hasDraft() {
    if (!files) return project && script.value !== project.script;
    const keys = Object.keys(files);
    return keys.length !== Object.keys(project.files).length ||
      keys.some(key => files[key] !== project.files[key]);
  }
  const box = $('#labConfirm');
  function ask(title,detail,label,inChat=false) {
    const target = inChat ? $('#projectComposer') : lab.hidden ? $('#feedback') : $('#labError');
    const panel = lab.hidden ? $('#chatConfirm') : box;
    target.before(panel);
    return askInline(panel,title,detail,label);
  }
  async function maySwitch() {
    if (!hasDraft()) return true;
    if (!await ask('放弃未保存的修改？','切换后将丢弃「'+project.name+'」的代码草稿。','放弃修改')) return false;
    drafts.remove(project.name);
    return true;
  }
  function closeLab() {
    lab.hidden = true;
    $('main').hidden = false;
    clearRun();
    $('#experiments').focus();
  }
  window.addEventListener('pagehide', () => {
    if (!project || conflict) return;
    if (!hasDraft()) return drafts.remove(project.name);
    const {name,revision} = project;
    drafts.put({name,revision,path,files,script:files ? null : script.value});
  });
  $('#downloadDraft').onclick = () => {
    if (conflict.files) download(conflict.files,project.name+'-draft.json');
    else download(new Blob([conflict.script],{type:'text/plain;charset=utf-8'}),project.name+'-draft.py');
  };
  $('#restoreDraft').onclick = async () => {
    const detail = '仅替换编辑器中的同名文件，保留服务器独有文件。请核对后再手动保存。';
    if (!await ask('载入本标签页的草稿？',detail,'恢复草稿')) return;
    const restored = restoreEditorDraft(project,conflict);
    drafts.put(restored);
    selectProject(project,restored);
  };
  $('#discardDraft').onclick = async () => {
    if (!await ask('放弃本地草稿？','将删除本标签页中的这份草稿，保留服务器版本。','放弃草稿')) return;
    drafts.remove(project.name);
    selectProject(project,null);
  };

  function error(message) {
    $('#labError').textContent = message;
    $('#labError').hidden = !message;
  }
  function updateDraft() {
    const dirty = Boolean(hasDraft());
    $('#experiments').classList.toggle('dirty',dirty);
    $('#saveStatus').classList.toggle('dirty',dirty);
    $('#saveStatus').textContent = conflict ? '服务器版本 · 只读' : dirty ? '未保存' : '已保存';
    $('#saveScript').disabled = !dirty;
    error('');
  }
  // Serialize short directory and archive requests, not telemetry or model calls.
  async function labTask(task) {
    const body = $('#labBody');
    if (body.inert) return;
    body.inert = true;
    error('');
    try {
      return await task();
    } catch (err) {
      error(err.message);
    } finally {
      body.inert = false;
    }
  }
  function showTab(id) {
    $('#projectChat').hidden = id !== 'projectChat';
    $('#projectChatTab').setAttribute('aria-pressed', id === 'projectChat');
    if (id === 'projectChat') renderThread();
    $('#editor').hidden = id !== 'editor';
    $('#runs').hidden = id !== 'runs';
    $('#codePanel').hidden = id !== 'codePanel';
    $('#editorTab').setAttribute('aria-pressed', id === 'editor');
    $('#runsTab').setAttribute('aria-pressed', id === 'runs');
    $('#assistantCode').setAttribute('aria-pressed', id === 'codePanel');
    $('#runsTab').textContent = '运行记录 ('+project.runs.length+')';
    error('');
  }
  function markProject() {
    for (const item of list.children) item.setAttribute('aria-current',item.textContent === project?.name);
  }
  function selectFile(key) {
    path = key;
    review = null;
    $('#newFile').hidden = true;
    $('#filePath').textContent = project.name+'/'+key;
    if (files) {
      paths.replaceChildren(...Object.keys(files).map(name => new Option(name,name)));
      paths.value = key;
      $('#removeFile').disabled = Boolean(conflict) || key === 'main.py';
      $('#addFile').disabled = Boolean(conflict) || paths.length >= 32;
    }
    script.value = files ? files[key] : project.script;
    script.scrollTop = 0;
    updateDraft();
  }
  function selectProject(doc, local=doc && drafts.get(doc.name)) {
    const incompatible = local && Boolean(local.files) !== (doc.kind === 'ros2');
    conflict = local && (incompatible || local.revision !== doc.revision) ? local : null;
    const draft = conflict ? null : local;
    const lastFile = draft?.path ?? (project?.name === doc?.name ? path : null);
    project = doc;
    files = doc?.kind === 'ros2' ? {...(draft?.files ?? doc.files)} : null;
    if (files && !threads.has(doc.name)) threads.set(doc.name,{messages:[],draft:''});
    thread = files ? threads.get(doc.name) : null;
    $('#projectChatTab').hidden = !files;
    $('#projectChatTab').classList.toggle('pending',Boolean(thread?.proposal));
    $('#labIntro').hidden = Boolean(doc);
    $('#workspace').hidden = !doc;
    $('#draftConflict').hidden = !conflict;
    if (conflict) {
      $('#restoreDraft').hidden = Boolean(incompatible);
      $('#draftWarning').textContent = incompatible ?
        '项目类型已改变。请下载或放弃原草稿，当前显示服务器版本。' :
        '服务器版本已更新。当前只读显示服务器内容，本地草稿仍保留。';
    }
    script.readOnly = Boolean(conflict);
    for (const button of all('#projectChatTab,#assistantCode,#previewScript,[data-step]')) {
      button.disabled = Boolean(conflict);
    }
    markProject();
    clearRun();
    if (!doc) {
      review = null;
      updateDraft();
      return;
    }
    template.disabled = false;
    $('#fileTools').hidden = $('#runProject').hidden = $('#assistantCode').hidden = !files;
    $('#actionHelp').hidden = $('.snippets').hidden = $('#previewScript').hidden = Boolean(files);
    $('#projectHint').hidden = !files;
    $('#editorTab').textContent = files ? '项目文件' : '编辑脚本';
    $('#saveScript').textContent = files ? '保存项目' : '保存脚本';
    script.classList.toggle('python',Boolean(files));
    newPath.value = '';
    const key = files && Object.hasOwn(files,lastFile) ? lastFile : 'main.py';
    selectFile(files ? key : 'experiment.py');
    const blank = files && Object.keys(files).length === 1 && !files['main.py'].trim();
    if (draft && !files) {
      script.value = draft.script;
      updateDraft();
    }
    showTab(!local && (blank || thread?.proposal || thread?.waiting) ? 'projectChat' : 'editor');
    if (draft && hasDraft()) $('#saveStatus').textContent = '草稿已恢复 · 未保存';
    updateRunner();
  }
  function projectButton(name) {
    const button = node('button',name);
    button.onclick = async () => {
      if (await maySwitch()) labTask(async () => selectProject(await api('open_experiment',{name})));
    };
    return button;
  }
  async function open({steps,name,template:kind='blank'}={}) {
    if ((steps || name) && !await maySwitch()) return;
    $('main').hidden = true;
    lab.hidden = false;
    const created = await labTask(async () => {
      const {experiments} = await api('experiments',{});
      list.replaceChildren(...experiments.map(projectButton));
      markProject();
      template.value = steps ? 'action' : kind;
      template.disabled = Boolean(steps);
      imported = steps?.map(({action,...args}) =>
        action+'('+Object.entries(args).map(([k,v]) => k+'='+v).join(', ')+')\n'
      ).join('');
      if (name) {
        directory.value = name;
        return createProject();
      }
      if (imported || !project) {
        selectProject(null);
        $('#introTitle').textContent = imported ? '将对话计划存为实验' : '新建或打开实验';
        $('#introText').textContent = imported ? '输入新目录名，创建实验并保存以下动作。' : intro;
        $('#importPreview').hidden = !imported;
        $('#importPreview').textContent = imported || '';
      } else if (!hasDraft()) {
        selectProject(await api('open_experiment',{name:project.name}));
      } else {
        showTab('editor');
      }
    });
    if (!name) directory.focus();
    return created;
  }
  async function save() {
    if (!hasDraft() || conflict) return;
    const {name,revision} = project;
    if (files) {
      const size = Object.values(files).reduce((n,s) => n + encoder.encode(s).length,0);
      if (size > 256*1024) throw Error('项目文件合计不能超过 256 KiB。');
      project = await api('save_project',{name,revision,files});
    } else {
      project = await api('save_experiment',{name,revision,script:script.value});
    }
    drafts.remove(name);
    updateDraft();
  }
  async function createProject() {
    const name = directory.value.trim();
    const source = !project && imported;
    const body = {name};
    if (!source && template.value !== 'action') body.template = template.value;
    const doc = await api('create_experiment',body);
    directory.value = '';
    list.prepend(projectButton(doc.name));
    selectProject(doc);
    if (source) {
      script.value = source;
      updateDraft();
      await save();
    }
    return true;
  }
  $('#experiments').onclick = () => open();
  $('#closeLab').onclick = closeLab;
  lab.addEventListener('keydown',event => {
    if (event.key === 'Escape' && !event.isComposing) closeLab();
  });
  $('#newExperiment').onsubmit = async event => {
    event.preventDefault();
    if (!directory.value.trim()) return error('请输入新实验目录名。');
    if (await maySwitch() && await labTask(createProject) && !$('#projectChat').hidden) chatInput.focus();
  };
  $('#editorTab').onclick = () => showTab('editor');
  $('#saveScript').onclick = () => labTask(save);
  script.oninput = () => {
    if (files) files[path] = script.value;
    review = null;
    updateDraft();
  };
  script.onkeydown = event => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
      event.preventDefault();
      labTask(save);
    }
  };

  // A proposed chat plan is always a restricted action script.
  for (const button of all('[data-step]')) button.onclick = () => {
    const before = script.value.slice(0,script.selectionStart);
    const line = (before && !before.endsWith('\n') ? '\n' : '') + button.dataset.step + '\n';
    script.setRangeText(line,script.selectionStart,script.selectionEnd,'end');
    script.focus();
    updateDraft();
  };
  $('#previewScript').onclick = () => labTask(async () => {
    await save();
    const {name,revision} = project;
    await api('preview_experiment',{name,revision});
    await refresh();
    showPlan();
    closeLab();
  });

  paths.onchange = () => selectFile(paths.value);
  $('#addFile').onclick = () => {
    $('#newFile').hidden = false;
    newPath.focus();
  };
  $('#cancelFile').onclick = () => {
    $('#newFile').hidden = true;
    error('');
  };
  $('#newFile').onsubmit = event => {
    event.preventDefault();
    const key = newPath.value.trim();
    if (Object.keys(files).some(k => k.normalize().toLowerCase() === key.normalize().toLowerCase())) {
      return error('该文件已存在，请在文件列表中打开。');
    }
    const match = /^(src|config)\/([\p{L}\p{N}_-]+(?:\.[\p{L}\p{N}_-]+)*)\.([a-zA-Z]+)$/u.exec(key);
    const extensions = ['py','yaml','yml','json','txt','xml','cfg','md','rviz'];
    if (key !== 'README.md' && (!match || !extensions.includes(match[3].toLowerCase()))) {
      return error('请使用 README.md，或在 src/、config/ 下添加 .py、.yaml、.yml、.json、.txt、.xml、.cfg、.md、.rviz 文件。');
    }
    if (match && (encoder.encode(key.split('/')[1]).length > 128 || /^(con|prn|aux|nul|(?:com|lpt)[0-9¹²³])$/i.test(match[2].split('.')[0]))) {
      return error('文件名最多 128 字节，请避开系统保留名。');
    }
    if (paths.length >= 32) return error('项目最多包含 32 个文件。');
    files[key] = '';
    newPath.value = '';
    selectFile(key);
    script.focus();
  };
  $('#removeFile').onclick = async () => {
    const key = path;
    if (key === 'main.py' || !await ask('移除「'+key+'」？','保存项目后生效。','确认移除')) return;
    delete files[key];
    selectFile('main.py');
  };

  // The server models the saved revision only. Never mix another project's
  // conversation or a concurrent manual edit into a proposed save.
  function canApply() {
    return Boolean(thread?.proposal) && thread.proposal.revision === project.revision && !hasDraft();
  }
  function previewFile(key,original=false) {
    const draft = thread.proposal;
    for (const item of all('#projectFiles button')) {
      item.setAttribute('aria-current',item.dataset.path === key);
    }
    $('#previewPath').textContent = key + (original ? ' · 原文' : '');
    const compare = $('#compareProject');
    compare.hidden = !Object.hasOwn(draft.base,key) || draft.base[key] === draft.files[key];
    compare.textContent = original ? '查看建议' : '查看原文';
    compare.onclick = () => previewFile(key,!original);
    const preview = $('#projectPreview');
    preview.textContent = (original ? draft.base : draft.files)[key];
    preview.scrollTop = 0;
  }
  function renderProposal() {
    const draft = thread.proposal;
    $('#projectChat').classList.toggle('reviewing',Boolean(draft));
    $('#projectReview').hidden = !draft;
    $('#projectChatTab').classList.toggle('pending',Boolean(draft));
    $('#projectFiles').replaceChildren();
    $('#projectPreview').textContent = '';
    $('#compareProject').onclick = null;
    if (!draft) return;
    const changes = draft.entries.filter(item => item.status !== '未变');
    $('#projectSummary').textContent = '将保存 '+changes.length+' 项更改 · 共 '+draft.entries.length+' 个文件';
    for (const {key,status} of draft.entries) {
      const button = node('button');
      button.dataset.path = key;
      button.title = key;
      const cls = status === '新增' ? 'ok' : status === '清空' ? 'error' : '';
      button.append(node('small',status,cls),node('span',key));
      button.onclick = () => previewFile(key);
      $('#projectFiles').append(button);
    }
    $('#projectFiles').scrollTop = 0;
    previewFile(changes[0].key);
    $('#applyProject').disabled = !canApply();
  }
  function updateProjectSend() {
    $('#projectSend').disabled = hasDraft() || Boolean(thread.waiting || thread.proposal) || !chatInput.value.trim();
  }
  function renderThread() {
    const {messages,waiting,proposal,draft} = thread;
    $('#chatProjectName').textContent = project.name;
    $('#projectFileCount').textContent = Object.keys(project.files).length+' 个文件';
    $('#projectWelcome').hidden = Boolean(messages.length || waiting);
    const transcript = $('#projectMessages');
    transcript.replaceChildren();
    for (const message of messages) {
      transcript.append(node('div',message.content,message.role));
      if (message.note) transcript.append(node('small',message.note,message.saved ? 'saved' : ''));
    }
    if (waiting) transcript.append(node('div',waiting,'user'));
    $('#projectLoading').hidden = !waiting;
    chatInput.value = draft;
    chatInput.disabled = Boolean(waiting || proposal);
    chatInput.placeholder = proposal ? '请先审核文件更改…' : '描述需求，或询问项目中的代码…';
    $('#projectKeyHint').textContent = proposal ? '应用或拒绝后可继续对话' : 'Enter 发送 · Shift + Enter 换行';
    const warning = hasDraft() ? '有未保存的修改，请先到「项目文件」核对并保存。' :
      proposal && !canApply() ? '项目版本已改变，请拒绝旧建议后重新提问。' : thread.error;
    $('#projectError').textContent = warning || '';
    $('#projectError').hidden = !warning;
    renderProposal();
    updateProjectSend();
    $('#projectTranscript').scrollTop = $('#projectTranscript').scrollHeight;
  }
  $('#projectChatTab').onclick = () => showTab('projectChat');
  chatInput.oninput = () => {
    thread.draft = chatInput.value;
    updateProjectSend();
  };
  chatInput.onkeydown = event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      if (!$('#projectSend').disabled) $('#projectComposer').requestSubmit();
    }
  };
  for (const button of all('[data-prompt]')) button.onclick = async () => {
    if (chatInput.value.trim() && !await ask('替换当前输入？','示例将覆盖尚未发送的需求。','替换草稿',true)) return;
    chatInput.value = button.dataset.prompt;
    chatInput.oninput();
    chatInput.focus();
  };
  $('#projectComposer').onsubmit = async event => {
    event.preventDefault();
    if ($('#projectSend').disabled || hasDraft()) return;
    const request = thread, instruction = chatInput.value.trim();
    const {name,revision,files:base} = project;
    const history = projectHistory(request.messages);
    request.waiting = instruction;
    request.draft = request.error = '';
    renderThread();
    try {
      const answer = await api('project_chat',{name,revision,instruction,history});
      if (typeof answer.reply !== 'string') throw Error('未收到有效的回复，请重试。');
      const entries = reviewProjectFiles(base,answer.files);
      request.messages.push({role:'user',content:instruction},{role:'assistant',content:answer.reply});
      if (entries.some(item => item.status !== '未变')) {
        request.proposal = {base,revision,entries,files:answer.files};
      }
    } catch (err) {
      request.draft = instruction;
      request.error = err.name === 'TimeoutError' ? '生成超时，需求已保留，请稍后重试。' : err.message;
    } finally {
      request.waiting = '';
      if (thread === request) {
        $('#projectChatTab').classList.toggle('pending',Boolean(request.proposal));
        if (!$('#projectChat').hidden) renderThread();
      }
    }
  };
  $('#rejectProject').onclick = () => {
    thread.messages.at(-1).note = '已拒绝建议，项目文件未改动。';
    thread.proposal = null;
    renderThread();
    chatInput.focus();
  };
  $('#applyProject').onclick = () => labTask(async () => {
    if (!canApply()) throw Error('请先检查当前项目的版本和未保存的修改。');
    const {files,revision} = thread.proposal;
    const saved = await api('save_project',{name:project.name,revision,files});
    drafts.remove(project.name);
    Object.assign(thread.messages.at(-1),{note:'已应用并保存到项目文件。',saved:true});
    thread.proposal = null;
    selectProject(saved);
    selectFile('main.py');
    showTab('editor');
  });

  // Associate each suggestion with the exact file and draft that was uploaded.
  const instruction = $('#instruction'), proposal = $('#suggestedCode');
  $('#assistantCode').onclick = () => {
    showTab('codePanel');
    if (!review) {
      review = {name:project.name,path,source:script.value};
      $('#codePath').textContent = project.name+'/'+path;
      $('#originalCode').textContent = review.source;
      proposal.textContent = '填写修改要求并生成建议，再与原文件对照审核。';
      $('#acceptCode').disabled = true;
      $('#suggestCode').disabled = instruction.disabled = false;
      instruction.value = '';
    }
    instruction.focus();
  };
  $('#codePanel').onsubmit = async event => {
    event.preventDefault();
    const task = review;
    if (!task || !instruction.value.trim() || instruction.disabled) return;
    error('');
    const {name,path,source} = task;
    $('#suggestCode').disabled = $('#acceptCode').disabled = instruction.disabled = true;
    proposal.textContent = '正在生成建议…';
    try {
      const response = await api('suggest_code',{name,path,source,instruction:instruction.value.trim()});
      if (task !== review) return;
      if (typeof response.source !== 'string') throw Error('模型未返回有效的文件内容。');
      task.suggestion = response.source;
      proposal.textContent = task.suggestion;
      proposal.scrollTop = 0;
      $('#acceptCode').disabled = task.suggestion === task.source;
    } catch (err) {
      if (task === review) proposal.textContent = '生成失败 · '+err.message;
    } finally {
      if (task === review) $('#suggestCode').disabled = instruction.disabled = false;
    }
  };
  $('#dismissCode').onclick = () => showTab('editor');
  $('#acceptCode').onclick = () => {
    if (!review || review.path !== path || review.source !== script.value ||
        review.name !== project.name || typeof review.suggestion !== 'string') {
      return error('当前文件已更改，请重新生成建议。');
    }
    script.value = review.suggestion;
    script.oninput();
    showTab('editor');
    script.focus();
  };

  function updateRunner() {
    if (!files) return;
    const ready = state?.phase === 'ready' && state.feedback.ready;
    $('#runProject').disabled = !ready || Boolean(state?.busy || conflict);
    $('#projectHint').textContent = conflict ? '请先处理本地草稿。' :
      !files['main.py'].trim() ? 'main.py 为空，请先填写入口代码。' :
      !ready ? '请先启动仿真并等待 ROS 2 就绪。' :
      running ? '正在运行「'+running+'」，实时输出见运行日志。' :
      state.busy ? '请等待当前任务结束。' : '入口 main.py · 最多 32 个文件，合计 256 KiB。运行前请检查全部源码。';
  }
  function update(s) {
    state = s;
    const last = running;
    if (s) running = s.running_project;
    $('#projectBanner').hidden = $('#stopLabProject').hidden = !running;
    if (running && running !== last) {
      $('#projectName').textContent = '运行中 · '+running;
      for (const button of all('.stopProject')) button.title = '停止项目「'+running+'」';
    }
    for (const button of all('.stopProject')) button.disabled = !s || stopping;
    updateRunner();
    if (last && last !== running && !lab.hidden && project?.name === last) {
      if (!$('#runs').hidden) labTask(loadRuns);
      else {
        // A run finishing must never replace an edited file or its base revision.
        const current = project;
        api('open_experiment',{name:last}).then(doc => {
          if (current !== project) return;
          current.runs = doc.runs;
          $('#runsTab').textContent = '运行记录 ('+doc.runs.length+')';
        }).catch(err => error(err.message));
      }
    }
  }
  $('#runProject').onclick = async () => {
    if (!files['main.py'].trim()) return error('main.py 为空，请先填写入口代码再运行。');
    const current = project;
    const dirty = hasDraft();
    showTab('projectChat');
    const detail = dirty ? '确认后先保存当前修改。' : '将执行已保存的版本。';
    const ok = await ask('运行「'+current.name+'/main.py」？',
      detail+'项目可访问网络、读取传感器并控制仿真，请先审核全部文件。',
      dirty ? '确认保存并运行' : '确认运行',true);
    if (ok === false) {
      showTab('editor');
      $('#runProject').focus();
    }
    if (!ok || lab.hidden || project !== current || dirty !== hasDraft()) return;
    await labTask(async () => {
      if ($('#runProject').disabled) throw Error('仿真状态已变化，请就绪后重新确认运行。');
      await save();
      if (lab.hidden || $('#runProject').disabled) return;
      const {name,revision} = project;
      await api('run_project',{name,revision});
      closeLab();
      selectTab('logs');
      await refresh();
    });
  };
  for (const button of all('.stopProject')) button.onclick = async () => {
    if (!running || stopping) return;
    stopping = true;
    update(state);
    try {
      await api('stop_project',{name:running});
      await refresh();
    } catch (err) {
      if (!lab.hidden) error(err.message);
      else alertUser(err.message);
    } finally {
      stopping = false;
      update(state);
    }
  };

  function clearRun() {
    for (const image of all('#runResult img')) URL.revokeObjectURL(image.src);
    runResult.replaceChildren();
    record = null;
    $('#downloadRun').disabled = true;
  }
  function artifact(file) {
    const row = node('div',null,'artifact');
    const data = {name:project.name,id:record.id,file};
    const saveFile = node('button','下载','download');
    saveFile.onclick = () => labTask(async () => {
      download(await api('artifact',data),file.split('/').pop());
    });
    row.append(node('span',file));
    if (/\.(png|jpe?g)$/i.test(file)) {
      const preview = node('button','预览','preview');
      let image;
      preview.onclick = () => labTask(async () => {
        if (image) {
          URL.revokeObjectURL(image.src);
          image.remove();
          image = null;
          preview.textContent = '预览';
          return;
        }
        const blob = await api('artifact',data);
        if (!row.isConnected || lab.hidden) return;
        image = node('img');
        image.alt = file;
        image.src = URL.createObjectURL(blob);
        row.after(image);
        preview.textContent = '收起';
      });
      row.append(preview);
    }
    row.append(saveFile);
    runResult.append(row);
  }
  async function showRun() {
    clearRun();
    if (!runSelect.value) {
      runResult.append(node('div','运行结束后，记录会保存在这里。','notice'));
      return;
    }
    record = await api('experiment_result',{name:project.name,id:runSelect.value});
    if (record.error) runResult.append(node('p',record.error,'error'));
    const events = node('details');
    events.append(node('summary','运行日志'));
    for (const entry of record.logs) {
      const line = node('p',null,entry.level);
      line.append(node('time',entry.time),node('span',entry.text));
      events.append(line);
    }
    if (record.kind === 'ros2') {
      for (const file of record.artifacts) artifact(file);
      if (record.result != null) runResult.append(node('pre',JSON.stringify(record.result,null,2)));
      runResult.append(events);
      for (const [key,value] of Object.entries(record.files)) {
        const source = node('details');
        source.append(node('summary',key),node('pre',value));
        runResult.append(source);
      }
    } else {
      if (record.result) runResult.append(metricGrid(record.result));
      const source = node('details');
      source.append(node('summary','运行时的脚本'),node('pre',record.script));
      runResult.append(source,events);
    }
    $('#downloadRun').disabled = false;
  }
  async function loadRuns() {
    project.runs = (await api('open_experiment',{name:project.name})).runs;
    showTab('runs');
    runSelect.replaceChildren();
    $('.runBar').hidden = !project.runs.length;
    const labels = {completed:'已完成',failed:'失败',cancelled:'已中止'};
    for (const {id,status} of project.runs) {
      const time = id.replace(/^(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)-.*$/, '$1-$2-$3  $4:$5:$6');
      runSelect.add(new Option(time+' · '+(labels[status] ?? status),id));
    }
    await showRun();
  }
  $('#runsTab').onclick = () => labTask(loadRuns);
  runSelect.onchange = () => labTask(showRun);
  $('#downloadRun').onclick = () => download(record,project.name+'-'+record.id+'.json');
  return {open,update,dirty:name => name && project?.name === name && hasDraft()};
}
