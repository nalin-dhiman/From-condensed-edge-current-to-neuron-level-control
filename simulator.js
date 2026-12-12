/* Exact finite-horizon teaching model. This module also runs in Node tests. */
(function (root) {
  "use strict";
  const nodes = ["S", "A", "B", "C", "U", "T"];
  function graph(options = {}) {
    const weight = Number(options.directWeight ?? 3);
    const outside = Number(options.outside ?? 12);
    const edges = [[0,1,6],[0,2,4],[1,5,weight],[1,3,1],[2,3,3],[2,4,1],[3,5,2],[3,1,1],[3,4,1],[4,0,1]];
    const removed = options.intervention === "remove" ? nodes.indexOf(options.candidate || "A") : -1;
    const targets = options.targets === "both" ? [4,5] : [5];
    const matrix = nodes.map(() => nodes.map(() => 0));
    const external = nodes.map((_,i) => i === 1 ? outside : 0);
    for (let i=0; i<nodes.length; i++) {
      if (targets.includes(i) || i === removed) continue;
      const surviving = edges.filter(e => e[0] === i && e[1] !== removed);
      const denominator = surviving.reduce((sum,e) => sum+e[2],0) + (options.rule === "budget" ? external[i] : 0);
      if (denominator) for (const [,j,w] of surviving) matrix[i][j] = w/denominator;
      if (options.intervention === "block" && nodes[i] === (options.candidate || "A")) {
        const remaining = 1-Number(options.blockFraction ?? 1);
        matrix[i] = matrix[i].map(p => p*remaining);
      }
    }
    return {nodes, edges, matrix, targets, external, removed};
  }
  function reachability(model, horizon, source = 0) {
    let values = model.nodes.map((_,i) => model.targets.includes(i) ? 1 : 0);
    for (let t=0; t<horizon; t++) values = values.map((_,i) => model.targets.includes(i) ? 1 : model.matrix[i].reduce((sum,p,j) => sum+p*values[j],0));
    return values[source];
  }
  function seededRandom(seed) {
    let state = seed >>> 0;
    return () => { state = (1664525*state+1013904223) >>> 0; return state/4294967296; };
  }
  function sample(model, horizon, count = 1000, seed = 20261212) {
    const random = seededRandom(seed);
    const paths = [];
    let successes = 0;
    for (let n=0;n<count;n++) {
      let current = 0, path = [0], success = model.targets.includes(0);
      for (let t=0;t<horizon && !success;t++) {
        let value = random(), next = -1;
        for (let j=0;j<model.nodes.length;j++) { value -= model.matrix[current][j]; if (value<0) {next=j;break;} }
        if (next<0) {path.push(-1);break;}
        path.push(next); current=next; success=model.targets.includes(current);
      }
      if (success) successes++;
      if (paths.length<40) paths.push({nodes:path, success});
    }
    return {successes, count, paths};
  }
  const api = {nodes, graph, reachability, sample};
  if (typeof module !== "undefined" && module.exports) module.exports=api;
  else root.RouteToy=api;
})(typeof globalThis !== "undefined" ? globalThis : this);
