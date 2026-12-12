/* Exact finite-horizon calculations on a selected, directed CNS subgraph.
 * No network access or external dependencies. Runs in browsers and Node.
 */
(function (root) {
  "use strict";

  function requireInteger(value, name, low, high = Number.MAX_SAFE_INTEGER) {
    if (!Number.isSafeInteger(value) || value < low || value > high) {
      throw new Error(`${name} must be an integer from ${low} to ${high}.`);
    }
    return value;
  }

  function seededRandom(seed) {
    let state = seed >>> 0;
    return () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 4294967296;
    };
  }

  function createModel(data) {
    if (!data || !Array.isArray(data.nodes) || !data.nodes.length || !Array.isArray(data.edges)) {
      throw new Error("A graph requires a nonempty nodes array and an edges array.");
    }
    const ids = new Map();
    const nodes = data.nodes.map((node, index) => {
      const id = String(node.id ?? "");
      if (!id || id.includes(">") || ids.has(id)) throw new Error("Node IDs must be unique, nonempty, and contain no > character.");
      requireInteger(node.outStrength, `Full-CNS output strength for ${id}`, 0);
      ids.set(id, index);
      return Object.freeze({ ...node, id, index });
    });
    const n = nodes.length;
    const edgeLookup = new Map();
    const originalVisible = new Float64Array(n);
    const edges = data.edges.map((edge, index) => {
      if (!Array.isArray(edge) || edge.length !== 3) throw new Error("Each edge must be [sourceIndex, targetIndex, weight].");
      const [source, target, weight] = edge;
      requireInteger(source, "Source index", 0, n - 1);
      requireInteger(target, "Target index", 0, n - 1);
      requireInteger(weight, "Synapse weight", 1);
      const key = `${nodes[source].id}>${nodes[target].id}`;
      if (edgeLookup.has(key)) throw new Error(`Duplicate edge ${key}.`);
      edgeLookup.set(key, index);
      originalVisible[source] += weight;
      return Object.freeze({ index, source, target, weight, key });
    });
    for (let i = 0; i < n; i++) {
      if (originalVisible[i] > nodes[i].outStrength) throw new Error(`Visible output exceeds full-CNS strength for ${nodes[i].id}.`);
    }

    function nodeSet(values, name, defaults) {
      const input = values === undefined ? defaults : values;
      if (!Array.isArray(input)) throw new Error(`${name} must be an array of node IDs.`);
      const indices = new Set();
      for (const value of input) {
        const index = ids.get(String(value));
        if (index === undefined) throw new Error(`Unknown ${name.toLowerCase()} node: ${String(value)}.`);
        indices.add(index);
      }
      return [...indices].sort((a, b) => a - b);
    }

    function normalize(options = {}) {
      const targets = nodeSet(options.targets, "Targets", data.defaultTargets || []);
      if (!targets.length) throw new Error("Select at least one target.");
      const targetSet = new Set(targets);
      const requestedSources = nodeSet(options.sources, "Sources", data.defaultSources || []);
      const sources = requestedSources.filter(i => !targetSet.has(i));
      if (!sources.length) throw new Error("Select at least one source that is not a target.");
      const blocked = nodeSet(options.blocked, "Blocked", []);
      if (blocked.some(i => targetSet.has(i))) throw new Error("Targets cannot be output-blocked; remove the target or its block.");
      const rule = options.rule === undefined ? "budget" : options.rule;
      if (rule !== "budget" && rule !== "closed") throw new Error("Rule must be budget or closed.");
      const horizon = requireInteger(options.horizon === undefined ? 50 : options.horizon, "Horizon", 0, 100);
      const minSynapses = requireInteger(options.minSynapses === undefined ? 1 : options.minSynapses, "Minimum synapses", 1);
      const requestedOverrides = options.edgeOverrides === undefined ? {} : options.edgeOverrides;
      if (!requestedOverrides || typeof requestedOverrides !== "object" || Array.isArray(requestedOverrides)) throw new Error("Edge overrides must be an object keyed by sourceId>targetId.");
      const edgeOverrides = {};
      for (const key of Object.keys(requestedOverrides).sort()) {
        if (!edgeLookup.has(key)) throw new Error(`Edge override ${key} is not an existing graph edge.`);
        edgeOverrides[key] = requireInteger(requestedOverrides[key], `Weight for ${key}`, 0);
      }
      return { sources, requestedSources, targets, targetSet, blocked, rule, horizon, minSynapses, edgeOverrides };
    }

    function exportedSettings(settings) {
      const asIds = rows => rows.map(i => nodes[i].id);
      return {
        sources: asIds(settings.sources), targets: asIds(settings.targets), blocked: asIds(settings.blocked),
        rule: settings.rule, horizon: settings.horizon, minSynapses: settings.minSynapses,
        edgeOverrides: { ...settings.edgeOverrides }
      };
    }

    function transitions(settings, blocked = settings.blocked) {
      const blockedSet = new Set(blocked);
      const weights = new Float64Array(edges.length);
      const denominator = Float64Array.from(nodes, node => settings.rule === "budget" ? node.outStrength : 0);
      const retained = new Float64Array(n);
      for (const edge of edges) {
        const weight = Object.prototype.hasOwnProperty.call(settings.edgeOverrides, edge.key) ? settings.edgeOverrides[edge.key] : edge.weight;
        weights[edge.index] = weight;
        if (settings.rule === "budget") denominator[edge.source] += weight - edge.weight;
        if (weight >= settings.minSynapses) {
          retained[edge.source] += weight;
          if (settings.rule === "closed") denominator[edge.source] += weight;
        }
      }
      const outgoing = Array.from({ length: n }, () => []);
      const probabilities = new Float64Array(edges.length);
      const rowMass = new Float64Array(n);
      for (const edge of edges) {
        const { source, index } = edge;
        if (settings.targetSet.has(source) || blockedSet.has(source) || !denominator[source] || weights[index] < settings.minSynapses) continue;
        const probability = weights[index] / denominator[source];
        probabilities[index] = probability;
        rowMass[source] += probability;
        outgoing[source].push(index);
      }
      for (let i = 0; i < n; i++) {
        if (!Number.isSafeInteger(denominator[i]) || !Number.isSafeInteger(retained[i]) || denominator[i] < 0 || rowMass[i] > 1 + 1e-10) throw new Error(`Invalid output normalization for ${nodes[i].id}.`);
      }
      return { outgoing, probabilities, weights, denominator, retained, rowMass };
    }

    function backward(settings, graph) {
      const values = Array.from({ length: settings.horizon + 1 }, () => new Float64Array(n));
      for (const target of settings.targets) values[0][target] = 1;
      for (let t = 1; t <= settings.horizon; t++) {
        const previous = values[t - 1], current = values[t];
        for (const target of settings.targets) current[target] = 1;
        for (const edge of edges) current[edge.source] += graph.probabilities[edge.index] * previous[edge.target];
      }
      return values;
    }

    function meanSource(values, sources) {
      let value = 0;
      for (const source of sources) value += values[source] / sources.length;
      return value;
    }

    function forward(settings, graph, values, collectCurrent) {
      let mass = new Float64Array(n);
      for (const source of settings.sources) mass[source] = 1 / settings.sources.length;
      const endpoints = new Float64Array(n);
      const expectedVisits = new Float64Array(n);
      const successfulVisits = new Float64Array(n);
      const expectedTraversals = new Float64Array(edges.length);
      const successfulTraversals = new Float64Array(edges.length);
      for (let t = 0; t <= settings.horizon; t++) {
        for (const target of settings.targets) endpoints[target] += mass[target];
        if (collectCurrent) {
          const remaining = values[settings.horizon - t];
          for (let i = 0; i < n; i++) {
            expectedVisits[i] += mass[i];
            successfulVisits[i] += mass[i] * remaining[i];
          }
        }
        if (t === settings.horizon) break;
        const next = new Float64Array(n);
        for (const edge of edges) {
          const flow = mass[edge.source] * graph.probabilities[edge.index];
          next[edge.target] += flow;
          if (collectCurrent) {
            expectedTraversals[edge.index] += flow;
            successfulTraversals[edge.index] += flow * values[settings.horizon - t - 1][edge.target];
          }
        }
        mass = next;
      }
      return { endpoints, expectedVisits, successfulVisits, expectedTraversals, successfulTraversals };
    }

    function analyze(options = {}) {
      const settings = normalize(options);
      const graph = transitions(settings);
      const values = backward(settings, graph);
      const interventionSuccess = meanSource(values[settings.horizon], settings.sources);
      const current = forward(settings, graph, values, true);
      const baselineGraph = settings.blocked.length ? transitions(settings, []) : graph;
      const baselineValues = settings.blocked.length ? backward(settings, baselineGraph) : values;
      const baselineSuccess = meanSource(baselineValues[settings.horizon], settings.sources);
      const baseline = settings.blocked.length ? forward(settings, baselineGraph, baselineValues, false) : current;
      const absoluteLoss = Math.max(0, baselineSuccess - interventionSuccess);
      const conditional = value => interventionSuccess > 0 ? value / interventionSuccess : 0;
      const nodeCurrent = nodes.map((node, i) => ({
        id: node.id, index: i,
        expectedVisits: current.expectedVisits[i], successfulVisits: current.successfulVisits[i],
        conditionalSuccessfulVisits: conditional(current.successfulVisits[i]),
        outputDenominator: graph.denominator[i], retainedOutput: graph.retained[i],
        retainedFraction: graph.denominator[i] > 0 ? graph.retained[i] / graph.denominator[i] : 0,
        outgoingProbability: graph.rowMass[i]
      }));
      const edgeCurrent = edges.filter(edge => graph.weights[edge.index] >= settings.minSynapses).map(edge => ({
        key: edge.key, index: edge.index,
        source: nodes[edge.source].id, target: nodes[edge.target].id,
        sourceIndex: edge.source, targetIndex: edge.target,
        originalWeight: edge.weight, weight: graph.weights[edge.index],
        probability: graph.probabilities[edge.index],
        expectedTraversals: current.expectedTraversals[edge.index],
        successfulTraversals: current.successfulTraversals[edge.index],
        conditionalSuccessfulTraversals: conditional(current.successfulTraversals[edge.index])
      }));
      return {
        settings: exportedSettings(settings), requestedSourceCount: settings.requestedSources.length,
        sourceCount: settings.sources.length, excludedTargetSourceCount: settings.requestedSources.length - settings.sources.length,
        baselineSuccess, interventionSuccess, absoluteLoss, relativeLoss: baselineSuccess > 0 ? absoluteLoss / baselineSuccess : null,
        conditionalCurrentDefined: interventionSuccess > 0,
        endpoints: settings.targets.map(i => ({ id: nodes[i].id, index: i, baseline: baseline.endpoints[i], intervention: current.endpoints[i], shareOfSuccess: conditional(current.endpoints[i]) })),
        nodeCurrent, edgeCurrent
      };
    }

    function samplePaths(options = {}, sampling = {}) {
      const settings = normalize(options);
      const count = requireInteger(sampling.count === undefined ? 24 : sampling.count, "Path count", 0, 500);
      const seed = requireInteger(sampling.seed === undefined ? 20261212 : sampling.seed, "Seed", 0, 4294967295);
      const graph = transitions(settings);
      const values = backward(settings, graph);
      const success = meanSource(values[settings.horizon], settings.sources);
      const paths = [];
      if (!success) return { paths, success, seed, requestedCount: count, conditional: true };
      const random = seededRandom(seed);
      function choose(indices, getWeight) {
        let sum = 0;
        for (const index of indices) sum += getWeight(index);
        let draw = random() * sum;
        let last = -1;
        for (const index of indices) {
          const weight = getWeight(index);
          if (!(weight > 0)) continue;
          last = index;
          draw -= weight;
          if (draw < 0) return index;
        }
        if (last < 0) throw new Error("No positive conditional transition is available.");
        return last;
      }
      for (let draw = 0; draw < count; draw++) {
        let current = choose(settings.sources, i => values[settings.horizon][i]);
        const path = [nodes[current].id], edgeKeys = [], edgeIndices = [];
        for (let remaining = settings.horizon; remaining > 0 && !settings.targetSet.has(current); remaining--) {
          const index = choose(graph.outgoing[current], i => graph.probabilities[i] * values[remaining - 1][edges[i].target]);
          edgeKeys.push(edges[index].key);
          edgeIndices.push(index);
          current = edges[index].target;
          path.push(nodes[current].id);
        }
        if (!settings.targetSet.has(current)) throw new Error("Conditional route did not reach a target.");
        paths.push({ nodes: path, edgeKeys, edgeIndices, target: nodes[current].id, length: edgeKeys.length });
      }
      return { paths, success, seed, requestedCount: count, conditional: true };
    }

    function screenCandidates(options = {}, screening = {}) {
      const settings = normalize(options);
      const limit = requireInteger(screening.limit === undefined ? 15 : screening.limit, "Screening limit", 1, 100);
      const blockedSet = new Set(settings.blocked);
      let candidates;
      if (screening.candidates === undefined) {
        const result = analyze(options);
        candidates = result.nodeCurrent.filter(node => !settings.targetSet.has(node.index) && !blockedSet.has(node.index))
          .sort((a, b) => b.successfulVisits - a.successfulVisits || a.index - b.index).slice(0, limit).map(node => node.index);
      } else {
        candidates = nodeSet(screening.candidates, "Candidates", []).filter(i => !settings.targetSet.has(i) && !blockedSet.has(i));
        if (candidates.length > 100) throw new Error("Screen at most 100 candidates at a time.");
      }
      const graph = transitions(settings);
      const baseline = meanSource(backward(settings, graph)[settings.horizon], settings.sources);
      const results = candidates.map(i => {
        const blockedGraph = transitions(settings, [...settings.blocked, i]);
        const success = meanSource(backward(settings, blockedGraph)[settings.horizon], settings.sources);
        const absoluteLoss = Math.max(0, baseline - success);
        return { id: nodes[i].id, index: i, success, absoluteLoss, relativeLoss: baseline > 0 ? absoluteLoss / baseline : null };
      });
      results.sort((a, b) => b.absoluteLoss - a.absoluteLoss || a.index - b.index);
      return { baselineSuccess: baseline, screenedCount: candidates.length, results: results.slice(0, limit) };
    }

    return Object.freeze({ nodes: Object.freeze(nodes), edges: Object.freeze(edges), analyze, samplePaths, screenCandidates });
  }

  const api = { createModel, seededRandom };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.GraphEngine = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
