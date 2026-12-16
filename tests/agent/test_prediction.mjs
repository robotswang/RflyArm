// Run with node --test tests/agent/test_prediction.mjs (no npm packages).
import test from 'node:test';
import assert from 'node:assert/strict';
import { predict } from '../../rflyarm/agent/static/prediction.mjs';

const examples = ['起飞到 1.5 米，稳定悬停 3 秒。', '闭合夹爪，保持 1 秒后重新张开。'];
const suffix = (value, messages = []) => predict(value, messages, examples, 1500);

test('complete a common command without changing the draft', () => {
  assert.equal(suffix('起飞'), '到 1.5 米，稳定悬停 3 秒。');
  assert.equal(suffix('闭合夹爪'), '，保持 1 秒后重新张开。');
  assert.equal(suffix('分析当前'), '仿真状态。');
  assert.equal(suffix(''), '');
  assert.equal(suffix('   '), '');
  assert.equal(suffix('无匹配项'), '');
  assert.equal(suffix(examples[0]), '');
});

test('use the most recent matching user request, not assistant text or other sessions', () => {
  const history = [
    {role:'user',content:'起飞到 2 米'},
    {role:'user',content:'起飞后悬停 5 秒'},
    {role:'assistant',content:'起飞指令已执行'},
  ];
  assert.equal(suffix('起飞',history), '后悬停 5 秒');
  assert.equal(suffix('起飞',[]), '到 1.5 米，稳定悬停 3 秒。');
});

test('preserve numbers, spacing and all previous lines', () => {
  assert.equal(suffix('起飞到1.25米'), '，稳定悬停 3 秒。');
  assert.equal(suffix('起飞至 2 '), '米并悬停 3 秒。');
  assert.equal(suffix('起飞到 1.25 米\n  悬停 5'), ' 秒。');
  assert.equal(suffix('起飞到 3.5'), '');
  assert.equal(suffix('悬停 50'), '');
  assert.equal(suffix('起飞\n'), '');
  assert.equal(suffix('字'.repeat(1497) + '\n起飞'), '');
});
