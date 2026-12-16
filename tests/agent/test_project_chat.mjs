import test from 'node:test';
import assert from 'node:assert/strict';
import { editorDrafts, projectHistory, restoreEditorDraft, reviewProjectFiles } from '../../rflyarm/agent/static/workspace.mjs';

test('project requests include only the last six completed messages without local annotations', () => {
  const messages = Array.from({length:8},(_,i) => ({
    role:i%2 ? 'assistant' : 'user', content:String(i), saved:true, note:'local only'
  }));
  const history = projectHistory(messages);
  assert.equal(history.length,6);
  assert.deepEqual(history[0],{role:'user',content:'2'});
  assert.deepEqual(history.at(-1),{role:'assistant',content:'7'});
  assert.equal(messages.length,8);
  const [long] = projectHistory([{role:'assistant',content:'🚁'.repeat(8200)}]);
  assert.equal(long.content,'🚁'.repeat(8192));
});

test('a proposal prioritizes changed files and keeps the original sources intact', () => {
  const saved = Object.freeze({'README.md':'doc','main.py':'','src/old.py':'data'});
  const files = {...saved,'config/test.json':'{}','main.py':'print(1)','src/old.py':''};
  assert.deepEqual(reviewProjectFiles(saved,files),[
    {key:'main.py',status:'修改'},
    {key:'src/old.py',status:'清空'},
    {key:'config/test.json',status:'新增'},
    {key:'README.md',status:'未变'},
  ]);
  assert.ok(reviewProjectFiles(saved,saved).every(entry => entry.status === '未变'));
});

test('a missing file or a malformed proposal cannot erase existing work', () => {
  const saved = {'main.py':'original','src/custom.py':'local edits'};
  for (const proposal of [null,[],{'main.py':'new'}, {...saved,'main.py':3}]) {
    assert.throws(() => reviewProjectFiles(saved,proposal));
  }
});

test('drafts survive repeated reads and clearing a project preserves every other one', () => {
  const data = new Map();
  const drafts = editorDrafts({
    getItem:key => data.get(key) ?? null,
    setItem:(key,value) => data.set(key,value),
    removeItem:key => data.delete(key),
  });
  const action = {name:'动作',revision:'v1',path:'experiment.py',script:'takeoff()',files:null};
  const ros = {name:'ROS',revision:'v2',path:'main.py',files:{'main.py':'print(1)'}};
  data.set('rflyEditorDraft',JSON.stringify(action));
  drafts.put(ros);
  assert.deepEqual(drafts.get(action.name),action);
  drafts.put(action);
  assert.deepEqual(drafts.get(ros.name),ros);
  drafts.remove(ros.name);
  assert.equal(drafts.get(ros.name),undefined);
  assert.deepEqual(drafts.get(action.name),action);
  drafts.remove(action.name);
  assert.equal(data.size,0);
});

test('explicit conflict recovery preserves server-only files and never edits the original snapshots', () => {
  const project = {name:'demo',kind:'ros2',revision:'new',files:{'main.py':'server','src/new.py':'new'}};
  const local = {name:'demo',revision:'old',files:{'main.py':'local'}};
  const recovered = restoreEditorDraft(project,local);
  assert.deepEqual(recovered.files,{'main.py':'local','src/new.py':'new'});
  assert.equal(recovered.revision,'new');
  assert.equal(project.files['main.py'],'server');
  assert.equal(local.revision,'old');
  const action = {name:'demo',revision:'new',script:'server'};
  assert.throws(() => restoreEditorDraft(action,local));
  assert.throws(() => restoreEditorDraft({...project,name:'other'},local));
  assert.deepEqual(restoreEditorDraft(action,{name:'demo',revision:'old',files:null,script:''}),
    {name:'demo',revision:'new',files:null,script:''});
});
