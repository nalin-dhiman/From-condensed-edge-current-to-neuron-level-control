const test = require('node:test');
const assert = require('node:assert/strict');
const {graph, reachability, sample} = require('../site/simulator.js');
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-12, `${a} != ${b}`);

test('two-step reachability agrees with hand-enumerated weighted routes', () => {
  close(reachability(graph({rule:'closed',intervention:'none'}),0),0);
  close(reachability(graph({rule:'closed',intervention:'none'}),1),0);
  close(reachability(graph({rule:'closed',intervention:'none'}),2),.6*3/4);
  close(reachability(graph({rule:'budget',outside:12,intervention:'none'}),2),.6*3/16);
  close(reachability(graph({rule:'closed',targets:'both',intervention:'none'}),2),.6*3/4+.4/4);
});
test('full and graded output blocks preserve unblocked rows', () => {
  close(reachability(graph({rule:'closed',candidate:'A',intervention:'block'}),2),0);
  close(reachability(graph({rule:'closed',candidate:'A',intervention:'block',blockFraction:.5}),2),.225);
  const base=graph({rule:'closed',intervention:'none'}), blocked=graph({rule:'closed',intervention:'block'});
  assert.deepEqual(base.matrix[0],blocked.matrix[0]);
  assert.deepEqual(base.matrix[2],blocked.matrix[2]);
});
test('removal reroutes surviving edges and targets absorb immediately', () => {
  const removed=graph({rule:'closed',candidate:'A',intervention:'remove'});
  close(removed.matrix[0][2],1);
  close(reachability(removed,3),.75*(2/3));
  const both=graph({rule:'closed',targets:'both'});
  close(reachability(both,0,4),1);
  close(reachability(both,50,5),1);
  close(both.matrix[4].reduce((a,b)=>a+b,0),0);
});
test('horizon increases access; blocks and output deficits cannot increase it', () => {
  for (const rule of ['closed','budget']) {
    let previous=0;
    for(let horizon=0;horizon<=50;horizon++){
      const baseline=reachability(graph({rule,intervention:'none'}),horizon);
      assert.ok(baseline>=previous-1e-12);assert.ok(baseline<=1+1e-12);previous=baseline;
      for(const candidate of ['A','B','C'])assert.ok(reachability(graph({rule,candidate,intervention:'block'}),horizon)<=baseline+1e-12);
      if(rule==='budget')assert.ok(baseline<=reachability(graph({rule:'closed',intervention:'none'}),horizon)+1e-12);
    }
  }
});
test('seeded samples reproduce and agree with exact probabilities', () => {
  const model=graph({rule:'budget',candidate:'B',intervention:'block',blockFraction:.35});
  const result=sample(model,12,100000,17);
  assert.deepEqual(result,sample(model,12,100000,17));
  assert.notEqual(result.successes,sample(model,12,100000,18).successes);
  assert.ok(Math.abs(result.successes/result.count-reachability(model,12))<.005);
  assert.equal(result.paths.length,40);
  assert.equal(sample(graph({intervention:'block',candidate:'A'}),1,100,1).successes,0);
});
