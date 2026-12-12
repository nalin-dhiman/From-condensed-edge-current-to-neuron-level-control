"use strict";
const assert = require("node:assert/strict");
const { test } = require("node:test");
const { createModel } = require("../site/graph-engine.js");

function close(actual, expected, epsilon = 1e-12) {
  assert.ok(Math.abs(actual - expected) < epsilon, `${actual} differs from ${expected}`);
}
function fixture(ids, strengths, edges, defaultSources = [ids[0]], defaultTargets = [ids.at(-1)]) {
  return {
    nodes: ids.map((id, i) => ({ id, type: id, instance: id, outStrength: strengths[i] })),
    edges, defaultSources, defaultTargets
  };
}
const cycle = fixture(["S", "A", "T"], [1, 2, 0], [[0, 1, 1], [1, 1, 1], [1, 2, 1]]);
const boundary = fixture(["S", "A", "T"], [10, 4, 0], [[0, 1, 4], [0, 2, 1], [1, 2, 2]]);

// Independent exhaustive path enumeration on a four-node, three-step graph.
// Each path terminates on the first target, on an outside jump, or at horizon.
function enumerate(data, settings) {
  const nodes = data.nodes, n = nodes.length;
  const indices = Object.fromEntries(nodes.map((node, i) => [node.id, i]));
  const targets = new Set(settings.targets.map(id => indices[id]));
  const blocked = new Set((settings.blocked || []).map(id => indices[id]));
  const sources = settings.sources.map(id => indices[id]).filter(i => !targets.has(i));
  const visits = Array(n).fill(0), flows = Array(data.edges.length).fill(0), endpoints = Array(n).fill(0);
  let success = 0;
  function walk(i, remaining, probability, path, route) {
    if (targets.has(i)) {
      success += probability;
      endpoints[i] += probability;
      for (const node of path) visits[node] += probability;
      for (const edge of route) flows[edge] += probability;
      return;
    }
    if (remaining === 0 || blocked.has(i)) return;
    const outgoing = [];
    let denominator = settings.rule === "budget" ? nodes[i].outStrength : 0;
    data.edges.forEach(([source, target, original], index) => {
      if (source !== i) return;
      const key = `${nodes[source].id}>${nodes[target].id}`;
      const weight = settings.edgeOverrides?.[key] ?? original;
      if (settings.rule === "budget") denominator += weight - original;
      if (weight >= settings.minSynapses) {
        outgoing.push([target, weight, index]);
        if (settings.rule === "closed") denominator += weight;
      }
    });
    if (denominator) for (const [target, weight, index] of outgoing) walk(target, remaining - 1, probability * weight / denominator, [...path, target], [...route, index]);
  }
  for (const source of sources) walk(source, settings.horizon, 1 / sources.length, [source], []);
  return { success, visits, flows, endpoints };
}

test("first-target absorption, finite horizon and cycle currents have hand-calculated values", () => {
  const model = createModel(cycle);
  const result = model.analyze({ rule: "closed", horizon: 3 });
  close(result.baselineSuccess, 0.75);
  close(result.interventionSuccess, 0.75);
  close(result.endpoints[0].intervention, 0.75);
  close(result.nodeCurrent[1].expectedVisits, 1.75);
  close(result.nodeCurrent[1].successfulVisits, 1);
  close(result.nodeCurrent[1].conditionalSuccessfulVisits, 4 / 3);
  close(result.edgeCurrent.find(e => e.key === "A>A").successfulTraversals, 0.25);
  close(result.edgeCurrent.find(e => e.key === "A>T").successfulTraversals, 0.75);
  close(model.analyze({ horizon: 1 }).interventionSuccess, 0);
  close(model.analyze({ horizon: 2 }).interventionSuccess, 0.5);
  close(model.analyze({ horizon: 3, blocked: ["A"] }).relativeLoss, 1);
});

test("target outputs are absorbing even when the underlying graph has outgoing edges", () => {
  const model = createModel(fixture(["S", "A", "T"], [1, 1, 1], [[0, 2, 1], [2, 1, 1], [1, 2, 1]]));
  const result = model.analyze({ rule: "closed", horizon: 8 });
  close(result.interventionSuccess, 1);
  close(result.nodeCurrent[2].expectedVisits, 1);
  close(result.nodeCurrent[1].expectedVisits, 0);
  close(result.edgeCurrent.find(e => e.key === "T>A").expectedTraversals, 0);
});

test("budget preserves outside and thresholded weight; closed redistributes eligible visible weight", () => {
  const model = createModel(boundary);
  close(model.analyze({ horizon: 2 }).interventionSuccess, 0.3);
  const thresholded = model.analyze({ horizon: 2, minSynapses: 2 });
  close(thresholded.interventionSuccess, 0.2);
  close(thresholded.nodeCurrent[0].outputDenominator, 10);
  close(thresholded.nodeCurrent[0].outgoingProbability, 0.4);
  assert.deepEqual(thresholded.edgeCurrent.map(e => e.key), ["S>A", "A>T"]);
  close(model.analyze({ rule: "closed", horizon: 2, minSynapses: 2 }).interventionSuccess, 1);
  const empty = model.analyze({ rule: "closed", horizon: 2, minSynapses: 20 });
  close(empty.interventionSuccess, 0);
  assert.deepEqual(empty.edgeCurrent, []);
});

test("edge edits change the full budget by their net synapse edit and keep outside contacts fixed", () => {
  const model = createModel(boundary);
  const stronger = model.analyze({ horizon: 2, edgeOverrides: { "S>A": 8 } });
  close(stronger.interventionSuccess, 5 / 14);
  close(stronger.nodeCurrent[0].outputDenominator, 14);
  close(model.analyze({ horizon: 2, edgeOverrides: { "S>T": 0 } }).interventionSuccess, 2 / 9);
  const blocked = model.analyze({ horizon: 2, blocked: ["A"], edgeOverrides: { "S>A": 8 } });
  close(blocked.baselineSuccess, 5 / 14);
  close(blocked.interventionSuccess, 1 / 14);
  close(blocked.relativeLoss, 0.8);
});

test("multiple output blocks are simultaneous, source distribution is uniform over distinct non-target sources", () => {
  const data = fixture(["S", "A", "B", "T"], [2, 1, 1, 0], [[0, 1, 1], [0, 2, 1], [1, 3, 1], [2, 3, 1]]);
  const model = createModel(data);
  close(model.analyze({ horizon: 2, blocked: ["A"] }).interventionSuccess, 0.5);
  close(model.analyze({ horizon: 2, blocked: ["A", "B"] }).interventionSuccess, 0);
  const result = model.analyze({ horizon: 1, sources: ["S", "A", "A", "T"] });
  close(result.interventionSuccess, 0.5);
  assert.deepEqual(result.settings.sources, ["S", "A"]);
  assert.equal(result.excludedTargetSourceCount, 1);
  const screen = model.screenCandidates({ horizon: 2 }, { candidates: ["A", "B"], limit: 2 });
  assert.equal(screen.screenedCount, 2);
  screen.results.forEach(row => close(row.relativeLoss, 0.5));
  close(model.screenCandidates({ horizon: 2, blocked: ["A"] }, { candidates: ["A", "B", "T"] }).results[0].relativeLoss, 1);
});

test("dynamic programming and successful currents match exhaustive path enumeration", () => {
  const data = fixture(["S", "A", "U", "T"], [9, 7, 3, 1], [[0, 1, 3], [0, 2, 2], [0, 3, 1], [1, 0, 1], [1, 1, 1], [1, 3, 3], [2, 3, 2], [3, 1, 1]], ["S", "A"], ["U", "T"]);
  const model = createModel(data);
  for (const rule of ["budget", "closed"]) for (const minSynapses of [1, 2, 3]) for (const blocked of [[], ["A"]]) {
    const options = { sources: ["S", "A", "U"], targets: ["U", "T"], rule, horizon: 4, minSynapses, blocked, edgeOverrides: { "S>A": 4, "A>T": 2 } };
    const result = model.analyze(options), expected = enumerate(data, options);
    close(result.interventionSuccess, expected.success);
    result.nodeCurrent.forEach((row, i) => close(row.successfulVisits, expected.visits[i]));
    result.edgeCurrent.forEach(row => close(row.successfulTraversals, expected.flows[row.index]));
    result.endpoints.forEach(row => close(row.intervention, expected.endpoints[row.index]));
    close(result.endpoints.reduce((sum, row) => sum + row.intervention, 0), result.interventionSuccess);
  }
});

test("zero horizon and impossible routes yield finite zero currents and no sampled successes", () => {
  const model = createModel(cycle);
  const result = model.analyze({ horizon: 0 });
  close(result.baselineSuccess, 0);
  assert.equal(result.relativeLoss, null);
  assert.equal(result.conditionalCurrentDefined, false);
  result.nodeCurrent.forEach(row => assert.equal(row.conditionalSuccessfulVisits, 0));
  result.edgeCurrent.forEach(row => assert.equal(row.conditionalSuccessfulTraversals, 0));
  assert.deepEqual(model.samplePaths({ horizon: 0 }).paths, []);
  assert.deepEqual(model.samplePaths({ blocked: ["S"] }).paths, []);
});

test("conditional sampling returns rare successful paths, is reproducible, and stops at first target", () => {
  const rare = createModel(fixture(["S", "A", "T"], [1000, 1000, 0], [[0, 1, 1], [1, 2, 1]]));
  const sample = rare.samplePaths({ horizon: 2 }, { count: 50, seed: 12 });
  close(sample.success, 0.000001);
  assert.equal(sample.paths.length, 50);
  sample.paths.forEach(path => assert.deepEqual(path.nodes, ["S", "A", "T"]));
  const model = createModel(fixture(["S", "U", "T"], [4, 1, 0], [[0, 1, 3], [0, 2, 1], [1, 2, 1]], ["S"], ["U", "T"]));
  const options = { horizon: 5 }, sampling = { count: 500, seed: 12345 };
  const first = model.samplePaths(options, sampling);
  assert.deepEqual(first, model.samplePaths(options, sampling));
  first.paths.forEach(path => assert.equal(path.nodes.length, 2));
  const uFraction = first.paths.filter(path => path.target === "U").length / 500;
  close(uFraction, 0.75, 0.06);
  const cyclePaths = createModel(cycle).samplePaths({ horizon: 3 }, { count: 500, seed: 2 }).paths;
  assert.ok(cyclePaths.some(path => path.length === 2));
  assert.ok(cyclePaths.some(path => path.length === 3));
  cyclePaths.forEach(path => assert.equal(path.target, "T"));
});

test("conditional starting sources are weighted by their exact success rather than uniformly", () => {
  const model = createModel(fixture(["S", "Q", "T"], [1, 100, 0], [[0, 2, 1], [1, 2, 1]], ["S", "Q"], ["T"]));
  const result = model.samplePaths({ horizon: 1 }, { count: 500, seed: 765 });
  close(result.success, 0.505);
  assert.ok(result.paths.filter(path => path.nodes[0] === "S").length > 480);
});

test("invalid graph and intervention settings are rejected explicitly", () => {
  const model = createModel(cycle);
  for (const settings of [
    { targets: [] }, { sources: [] }, { sources: ["T"] }, { blocked: ["T"] }, { sources: ["missing"] },
    { horizon: -1 }, { horizon: 101 }, { horizon: 1.5 }, { minSynapses: 0 }, { rule: "other" },
    { edgeOverrides: { "T>S": 1 } }, { edgeOverrides: { "S>A": -1 } }, { edgeOverrides: { "S>A": 0.5 } }
  ]) assert.throws(() => model.analyze(settings), Error);
  assert.throws(() => createModel(fixture(["S", "T"], [0, 0], [[0, 1, 1]])), /Visible output/);
  assert.throws(() => createModel(fixture(["S", "T"], [2, 0], [[0, 1, 1], [0, 1, 1]])), /Duplicate edge/);
  assert.throws(() => createModel(fixture(["S", "S"], [0, 0], [])), /unique/);
  assert.throws(() => model.samplePaths({}, { count: 501 }), /Path count/);
  assert.throws(() => model.samplePaths({}, { seed: -1 }), /Seed/);
});
