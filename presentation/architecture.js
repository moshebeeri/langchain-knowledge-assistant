/* Architecture walkthrough: a 3D map of the pipeline, narrated step by step.
   Numbers come from results.js, which export_data.py writes from the evaluation runs. */
(function () {
  const R = window.RESULTS;
  const COLORS = { build: 0x2dd4bf, answer: 0xfbbf24, measure: 0xa78bfa };
  const pct = (x) => (100 * x).toFixed(0) + "%";
  const f3 = (x) => x.toFixed(3);

  // id: [label, sublabel, lane, x, y, z]
  const NODES = {
    corpus:   ["Corpus", "49,514 chunks", "build", -15.6, 0, -9],
    bm25idx:  ["BM25 index", "keywords, full text", "build", -7.2, 2.2, -9],
    embedder: ["Embedding model", "bge-small, local", "build", -7.2, -2.2, -9],
    matrix:   ["Vector matrix", "49,514 x 384", "build", 0.0, -2.2, -9],
    question: ["Question", "title + body", "answer", -18.0, 0, 0],
    bm25:     ["Keyword search", "top 100", "answer", -10.8, 2.2, 0],
    dense:    ["Vector search", "top 100", "answer", -10.8, -2.2, 0],
    rrf:      ["Rank fusion", "RRF", "answer", -4.2, 0, 0],
    context:  ["Context", "top 8, de-duplicated", "answer", 1.8, 0, 0],
    llm:      ["LLM", "one call, JSON out", "answer", 7.8, 0, 0],
    check:    ["Citation check", "every [n] is real", "answer", 13.2, 0, 0],
    answer:   ["Answer", "status + sources", "answer", 18.6, 0, 0],
    split:    ["Dev / test split", "61 / 142 questions", "measure", -15.6, 0, 9],
    retrieval:["Retrieval metrics", "from gold labels", "measure", -4.2, 0, 9],
    nuggets:  ["Nugget judge", "answer quality", "measure", 7.8, 2.2, 9],
    citejudge:["Citation judge", "is each claim backed", "measure", 7.8, -2.2, 9],
    abstain:  ["Abstention test", "should refuse", "measure", 15.6, 0, 9],
  };
  const EDGES = [
    ["corpus", "bm25idx"], ["corpus", "embedder"], ["embedder", "matrix"],
    ["question", "bm25"], ["question", "dense"], ["bm25idx", "bm25"], ["matrix", "dense"],
    ["bm25", "rrf"], ["dense", "rrf"], ["rrf", "context"], ["context", "llm"],
    ["llm", "check"], ["check", "answer"],
    ["split", "retrieval"], ["rrf", "retrieval"], ["answer", "nuggets"], ["answer", "citejudge"],
    ["answer", "abstain"], ["split", "nuggets"],
  ];

  const retrievalTable = () => {
    const rows = [["Keyword (BM25)", "bm25"], ["Vector", "dense"], ["Hybrid", "hybrid"]];
    const cols = ["ndcg@10", "coverage@8", "coverage@20"];
    const best = (c) => Math.max(...rows.map(([, m]) => R.retrieval[m][c]));
    return `<table><tr><th>Search</th><th>nDCG@10</th><th>Cov@8</th><th>Cov@20</th></tr>` +
      rows.map(([name, m]) => `<tr><td>${name}</td>` + cols.map((c) =>
        `<td class="${R.retrieval[m][c] === best(c) ? "best" : ""}">${f3(R.retrieval[m][c])}</td>`).join("") + `</tr>`).join("") +
      `</table>`;
  };

  const STEPS = [
    { title: "One simple pipeline, measured honestly", nodes: Object.keys(NODES),
      body: `<p>A question goes in. An answer comes out with numbered sources, or a clear statement that the knowledge source does not cover it.</p>
        <ul><li><b>Build once:</b> two search indexes over the corpus.</li>
        <li><b>Answer:</b> two searches, fused, eight chunks, one LLM call.</li>
        <li><b>Measure:</b> retrieval, answer quality, citation support, abstention.</li></ul>
        <p class="why">The brief says complexity earns nothing by itself. Every box here is something I could justify with a number.</p>` },
    { title: "The data, and the split", nodes: ["corpus", "split"],
      body: `<p><b>Corpus:</b> 49,514 pre-chunked pieces of documentation and source code from several repositories. Average about 1,000 tokens each. I keep the chunks as given, so every citation is an original document ID.</p>
        <p><b>Questions:</b> 203 real Stack Overflow questions, each with a reference answer, key facts ("nuggets") and relevance labels.</p>
        <p class="why">Split by a salted hash of the question ID: 61 for development, 142 held out. The split does not depend on row order or a random-number library, and the question data never reaches the assistant.</p>` },
    { title: "Two indexes, built once", nodes: ["corpus", "bm25idx", "embedder", "matrix"],
      body: `<p><b>BM25 index</b> over the full text: 5 seconds to build.</p>
        <p><b>Vector matrix:</b> one 384-number vector per chunk from a small local model: 7 minutes on a laptop, no API key.</p>
        <p class="why">At this size the "vector store" is one file and one matrix multiplication. Exact search over all chunks takes milliseconds, with no recall loss from approximate indexes.</p>
        <p class="alt">Not used: a vector database. It adds setup and solves scale, updates and concurrency problems this prototype does not have.</p>
        <p><b>Known limit:</b> the embedding model reads only the first 512 tokens of a chunk. The keyword index reads all of it.</p>` },
    { title: "Two searches per question", nodes: ["question", "bm25", "dense", "bm25idx", "matrix"],
      body: `<p><b>Keyword search</b> finds exact identifiers: <code>JSONLoader</code>, <code>ConversationalRetrievalChain</code>, an error string.</p>
        <p><b>Vector search</b> finds paraphrase: a question that describes a problem in words the documentation does not use.</p>
        <p>Each returns its top 100.</p>
        <p class="why">Stack Overflow questions contain both kinds of signal, and each search misses what the other catches.</p>` },
    { title: "Rank fusion", nodes: ["bm25", "dense", "rrf", "retrieval"],
      body: `<p>Reciprocal rank fusion: a chunk scores <code>1 / (60 + rank)</code> in each list, and the scores are added.</p>
        <p class="why">BM25 scores and cosine similarities are on different scales, so they cannot be added. Ranks can, and there is no weight to tune.</p>
        <h2>Held-out test split, 142 questions</h2>${retrievalTable()}
        <p>Coverage@k: share of a question's key facts with a supporting chunk in the top k. Hybrid wins clearly at depth 20 and is level with keyword search near the top.</p>` },
    { title: "Context: eight chunks", nodes: ["rrf", "context"],
      body: `<p>The top 8 fused chunks go to the model, numbered 1 to 8. Chunks with identical text are skipped, because the corpus holds the same file under several paths.</p>
        <p class="why">On 12 development questions, 20 chunks instead of 8 doubled the cost (about $0.21 against $0.10 per question) with no clear gain in answer quality.</p>
        <p class="alt">Not used: a re-ranking model. It is the next thing I would test, since coverage rises from ${pct(R.retrieval.hybrid["coverage@8"])} at 8 to ${pct(R.retrieval.hybrid["coverage@20"])} at 20: better ordering could bring those facts into the context.</p>` },
    { title: "Generation: grounded, with a status", nodes: ["context", "llm"],
      body: `<p>One call. The instructions say the chunks are the only source of facts, every claim carries a marker like <code>[3]</code>, and the reply is JSON with two fields:</p>
        <pre><code>{ "status": "answered" | "partial" | "insufficient",
  "answer": "..." }</code></pre>
        <p class="why">The status field turns "I don't know" into something countable. A similarity threshold cannot do this: scores tell you a chunk is on topic, not that it contains the answer.</p>
        <p>The model is one environment variable. Default is Claude Opus 5.5; the report compares it with Haiku 5.5 on cost and quality.</p>` },
    { title: "Citation check", nodes: ["llm", "check", "answer"],
      body: `<p>Code reads every <code>[n]</code> in the prose, confirms it points at a chunk that was provided, and maps it to the document ID and source URL.</p>
        <p class="why">The model writes a number, never a long ID, so it cannot invent a document ID that looks valid.</p>
        <p>One bug found on the development split: <code>response[0]</code> inside a code sample was counted as a citation of chunk 0. Markers inside code are now ignored, with a unit test.</p>` },
    { title: "Measuring retrieval", nodes: ["split", "retrieval", "rrf"],
      body: `<p>Computed from the dataset's relevance labels, so it costs nothing and is exactly reproducible.</p>${retrievalTable()}
        <p><b>Read these as lower bounds.</b> The labels come from a pool of systems, so a relevant chunk nobody labelled counts as a miss. ${pct(R.answers.cited_chunks_unjudged)} of the chunks the assistant cited were never labelled at all.</p>` },
    { title: "Measuring answers and citations", nodes: ["answer", "nuggets", "citejudge", "abstain", "split"],
      body: `<h2>Test split, ${R.answers.questions} questions</h2>
        <table><tr><th>Measure</th><th>Result</th></tr>
        <tr><td>Key facts covered (nugget recall)</td><td>${pct(R.answers.nugget_recall_all)}</td></tr>
        <tr><td>Cited claims fully supported</td><td>${pct(R.answers.citation_supported)}</td></tr>
        <tr><td>Cited claims partly supported</td><td>${pct(R.answers.citation_partial)}</td></tr>
        <tr><td>Cited claims unsupported</td><td>${pct(R.answers.citation_unsupported)}</td></tr>
        <tr><td>Claims with no citation</td><td>${pct(R.answers.uncited_claim_share)}</td></tr>
        <tr><td>Out-of-scope questions refused</td><td>${R.abstention.refused} of ${R.abstention.total}</td></tr>
        <tr><td>Median time, cost per question</td><td>${R.answers.seconds_median.toFixed(0)} s, $${R.answers.cost_usd_per_question.toFixed(2)}</td></tr></table>
        <p>An LLM judge checks each nugget against the answer, and each cited claim against the text of the chunk it cites.</p>` },
    { title: "Limits, and what I would do next", nodes: ["embedder", "retrieval", "nuggets", "citejudge"],
      body: `<ul><li><b>Retrieval is the ceiling.</b> When the right chunk is not in the top 8, the best outcome is an honest "partial".</li>
        <li><b>512-token embeddings.</b> Tested afterwards: a 1,024-token window lifts hybrid coverage@8 on test from 0.42 to 0.46, at five times the indexing time. Not yet adopted.</li>
        <li><b>Incomplete labels.</b> Retrieval numbers are lower bounds.</li>
        <li><b>The judge is an LLM</b> from the same model family as the generator. A human-labelled sample would calibrate it.</li>
        <li><b>Single turn.</b> No follow-up questions or conversation memory.</li></ul>
        <p class="why">Next, in order: re-ranking, longer-context embeddings, neighbour-chunk expansion, then an agentic variant where the model searches iteratively. Each one measured against this baseline on the same held-out questions.</p>` },
  ];

  // ---------- scene ----------
  const canvas = document.getElementById("scene");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0f1c);
  scene.fog = new THREE.Fog(0x0a0f1c, 70, 150);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
  camera.position.set(0, 30, 44);
  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true;
  scene.add(new THREE.AmbientLight(0xffffff, 0.35));
  const sun = new THREE.DirectionalLight(0xffffff, 0.55);
  sun.position.set(8, 20, 14);
  scene.add(sun);
  const grid = new THREE.GridHelper(80, 40, 0x1b2540, 0x141c33);
  grid.position.y = -4.5;
  scene.add(grid);

  const meshes = {}, labels = {};
  const labelRoot = document.getElementById("labels");
  for (const [id, [name, sub, lane, x, y, z]] of Object.entries(NODES)) {
    const material = new THREE.MeshStandardMaterial({ color: COLORS[lane], emissive: COLORS[lane], emissiveIntensity: 0.1, roughness: 0.6, transparent: true });
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(3.2, 1.5, 1.6), material);
    mesh.position.set(x, y, z);
    scene.add(mesh);
    meshes[id] = mesh;
    const div = document.createElement("div");
    div.className = "label";
    div.innerHTML = `${name}<small>${sub}</small>`;
    labelRoot.appendChild(div);
    labels[id] = div;
  }

  const edges = EDGES.map(([from, to]) => {
    const a = meshes[from].position, b = meshes[to].position;
    const mid = a.clone().add(b).multiplyScalar(0.5);
    mid.y += 0.6 + a.distanceTo(b) * 0.06;
    const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
    const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(curve.getPoints(32)),
      new THREE.LineBasicMaterial({ color: 0x5b6b95, transparent: true }));
    scene.add(line);
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.16, 12, 12), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    scene.add(dot);
    return { from, to, curve, line, dot, phase: Math.random() };
  });

  // ---------- steps ----------
  let step = 0;
  const VIEW_DIRECTION = new THREE.Vector3(0, 0.95, 1).normalize();
  const camGoal = new THREE.Vector3(0, 30, 44), targetGoal = new THREE.Vector3();
  const dots = document.getElementById("dots");
  STEPS.forEach((_, i) => {
    const dot = document.createElement("i");
    dot.onclick = () => show(i);
    dots.appendChild(dot);
  });

  function show(i) {
    step = Math.max(0, Math.min(STEPS.length - 1, i));
    const s = STEPS[step], active = new Set(s.nodes);
    document.getElementById("title").textContent = s.title;
    document.getElementById("body").innerHTML = s.body;
    document.getElementById("body").scrollTop = 0;
    document.getElementById("counter").textContent = `${step + 1} / ${STEPS.length}`;
    document.getElementById("prev").disabled = step === 0;
    document.getElementById("next").disabled = step === STEPS.length - 1;
    [...dots.children].forEach((d, j) => d.classList.toggle("on", j === step));
    for (const [id, mesh] of Object.entries(meshes)) {
      const on = active.has(id);
      mesh.material.opacity = on ? 1 : 0.22;
      mesh.material.emissiveIntensity = on ? 0.22 : 0.02;
      labels[id].classList.toggle("dim", !on);
    }
    for (const e of edges) {
      e.active = active.has(e.from) && active.has(e.to);
      e.line.material.opacity = e.active ? 0.95 : 0.15;
      e.dot.visible = e.active;
    }
    const centre = new THREE.Vector3();
    s.nodes.forEach((id) => centre.add(meshes[id].position));
    targetGoal.copy(centre.multiplyScalar(1 / s.nodes.length));
    // Frame the active nodes: back off in proportion to how far apart they are.
    const radius = Math.max(...s.nodes.map((id) => meshes[id].position.distanceTo(targetGoal)));
    camGoal.copy(targetGoal).add(VIEW_DIRECTION.clone().multiplyScalar(8 + radius * 0.95));
    moving = true;
  }
  let moving = true;
  controls.addEventListener("start", () => { moving = false; });
  document.getElementById("prev").onclick = () => show(step - 1);
  document.getElementById("next").onclick = () => show(step + 1);
  window.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === " ") show(step + 1);
    if (e.key === "ArrowLeft") show(step - 1);
  });

  function resize() {
    // Keep the scene centred in the space the side panel leaves free.
    const wide = window.innerWidth > 820;
    const w = window.innerWidth, h = window.innerHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.setViewOffset(w, h, wide ? 220 : 0, wide ? 0 : h * 0.22, w, h);
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  const v = new THREE.Vector3();
  function placeLabels() {
    const w = window.innerWidth, h = window.innerHeight;
    for (const [id, mesh] of Object.entries(meshes)) {
      v.copy(mesh.position);
      v.y += 1.35;
      v.project(camera);
      labels[id].style.display = v.z < 1 ? "" : "none";
      labels[id].style.left = ((v.x + 1) / 2) * w + "px";
      labels[id].style.top = ((1 - v.y) / 2) * h + "px";
    }
  }

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function frame(t) {
    if (moving) {
      const ease = reduceMotion ? 1 : 0.06;
      camera.position.lerp(camGoal, ease);
      controls.target.lerp(targetGoal, ease);
      if (camera.position.distanceTo(camGoal) < 0.05) moving = false;
    }
    for (const e of edges) {
      if (e.active) e.dot.position.copy(e.curve.getPoint(reduceMotion ? 0.5 : (t / 2200 + e.phase) % 1));
    }
    controls.update();
    renderer.render(scene, camera);
    placeLabels();
    requestAnimationFrame(frame);
  }
  show(0);
  requestAnimationFrame(frame);
})();
