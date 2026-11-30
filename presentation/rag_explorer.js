/* RAG explorer: what retrieval found for one question, in 3D.
   Saved examples come from rag_data.js (written by export_data.py from the evaluation run).
   Live questions come from `rag serve` (POST /api/ask). */
(function () {
  const D = window.RAG_DATA;
  const SCALE = { local: 14, corpus: 60 };
  const COLOR = { bm25: 0xfb923c, dense: 0x60a5fa, both: 0xc084fc, neither: 0x64748b, gold: 0x4ade80, question: 0xff4d8d };
  const CSS_COLOR = { bm25: "var(--bm25)", dense: "var(--dense)", both: "var(--both)", neither: "var(--neither)" };
  const state = { view: "local", question: null, selected: null, layers: { bm25: true, dense: true, gold: true } };

  // ---------- scene ----------
  const canvas = document.getElementById("scene");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0f1c);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 800);
  camera.position.set(0, 8, 40);
  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.autoRotateSpeed = 1.2;

  const palette = D.repos.map((_, i) => new THREE.Color().setHSL(i / D.repos.length, 0.45, 0.42));
  const cloudPositions = new Float32Array(D.cloud.length * 3), cloudColors = new Float32Array(D.cloud.length * 3);
  D.cloud.forEach((p, i) => {
    cloudPositions.set(p.map((c) => c * SCALE.corpus), i * 3);
    palette[D.cloud_repo[i]].toArray(cloudColors, i * 3);
  });
  const cloudGeometry = new THREE.BufferGeometry();
  cloudGeometry.setAttribute("position", new THREE.BufferAttribute(cloudPositions, 3));
  cloudGeometry.setAttribute("color", new THREE.BufferAttribute(cloudColors, 3));
  const cloud = new THREE.Points(cloudGeometry,
    new THREE.PointsMaterial({ size: 0.22, vertexColors: true, transparent: true, opacity: 0.4 }));
  scene.add(cloud);

  const overlay = new THREE.Group();
  scene.add(overlay);
  const sphere = new THREE.SphereGeometry(1, 20, 20);
  const labelRoot = document.getElementById("labels");
  let markers = [], labels = [];

  // ---------- chunk helpers ----------
  const foundBy = (c) => (c.bm25 && c.dense ? "both" : c.bm25 ? "bm25" : c.dense ? "dense" : "neither");
  const position = (item) => new THREE.Vector3(...item[state.view]).multiplyScalar(SCALE[state.view]);
  const fileName = (id) => id.split("/").pop().replace(/_\d+_\d+$/, "");
  const folder = (id) => id.split("/").slice(0, -1).join("/");
  function isVisible(c) {
    if (c.n) return true; // chunks sent to the model are always shown
    const kind = foundBy(c);
    if (kind === "neither") return c.gold && state.layers.gold; // relevant chunks both searches missed
    return kind === "both" ? state.layers.bm25 || state.layers.dense : state.layers[kind];
  }

  function addLabel(text, point, extraClass, background) {
    const div = document.createElement("div");
    div.className = "num-label " + (extraClass || "");
    if (background) div.style.background = background;
    div.textContent = text;
    labelRoot.appendChild(div);
    labels.push({ div, point });
  }

  function draw() {
    const q = state.question, unit = state.view === "local" ? 1 : 0.55;
    overlay.clear();
    labelRoot.innerHTML = "";
    markers = [];
    labels = [];
    cloud.visible = state.view === "corpus";
    const origin = position(q.query);
    const queryMesh = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color: COLOR.question }));
    queryMesh.position.copy(origin);
    queryMesh.scale.setScalar(0.6 * unit);
    overlay.add(queryMesh);
    addLabel("Q", origin, "q");

    q.chunks.forEach((c, index) => {
      if (!isVisible(c)) return;
      const point = position(c), radius = (c.n ? 0.55 : 0.26) * unit;
      const mesh = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color: COLOR[foundBy(c)] }));
      mesh.position.copy(point);
      mesh.scale.setScalar(radius);
      mesh.userData.index = index;
      overlay.add(mesh);
      markers.push(mesh);
      if (c.gold && state.layers.gold) {
        const halo = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color: COLOR.gold, wireframe: true, transparent: true, opacity: 0.75 }));
        halo.position.copy(point);
        halo.scale.setScalar(radius * 1.7);
        overlay.add(halo);
      }
      if (index === state.selected) {
        const ring = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true }));
        ring.position.copy(point);
        ring.scale.setScalar(radius * 2.3);
        overlay.add(ring);
      }
      if (c.n) {
        addLabel(String(c.n), point, "", CSS_COLOR[foundBy(c)]);
        const line = new THREE.BufferGeometry().setFromPoints([origin, point]);
        overlay.add(new THREE.Line(line, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.3 })));
      }
    });
  }

  // ---------- camera ----------
  const camGoal = new THREE.Vector3(), targetGoal = new THREE.Vector3();
  let moving = false;
  function flyTo(point, distance) {
    const direction = camera.position.clone().sub(controls.target).normalize();
    targetGoal.copy(point);
    camGoal.copy(point).add(direction.multiplyScalar(distance));
    moving = true;
  }
  function fit() {
    const points = markers.map((m) => m.position).concat([position(state.question.query)]);
    const ball = new THREE.Box3().setFromPoints(points).getBoundingSphere(new THREE.Sphere());
    flyTo(ball.center, Math.max(ball.radius, 1) / Math.sin((camera.fov * Math.PI) / 360) * 1.25);
  }
  function zoom(factor) {
    const offset = camera.position.clone().sub(controls.target).multiplyScalar(factor);
    targetGoal.copy(controls.target);
    camGoal.copy(controls.target).add(offset);
    moving = true;
  }
  controls.addEventListener("start", () => { moving = false; });

  // ---------- side panel ----------
  const escapeHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function renderAnswer(text) {
    const parts = escapeHtml(text).split(/```[a-z]*\n?([\s\S]*?)```/g);
    return parts.map((part, i) => (i % 2 ? `<pre><code>${part}</code></pre>` :
      part.replace(/`([^`\n]+)`/g, "<code>$1</code>")
          .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
          .replace(/\[(\d+)\]/g, '<span class="cite" data-n="$1">$1</span>'))).join("");
  }
  function chips(c) {
    const out = [];
    if (c.bm25) out.push(`<span class="chip k">keyword #${c.bm25}</span>`);
    if (c.dense) out.push(`<span class="chip v">vector #${c.dense}</span>`);
    if (c.cited) out.push(`<span class="chip c">cited</span>`);
    if (c.gold) out.push(`<span class="chip g">labelled relevant</span>`);
    return `<div class="chips">${out.join("")}</div>`;
  }
  const tile = (value, label) => `<div class="tile"><b>${value}</b><span>${label}</span></div>`;

  function tiles(q) {
    const overlap = q.chunks.filter((c) => c.bm25 && c.dense).length;
    const agree = tile(`${overlap}/20`, "found by both searches");
    if (q.live) return tile(`${q.seconds}s`, "to answer") + tile(`$${q.cost_usd.toFixed(2)}`, "cost") + agree;
    const gold = q.chunks.filter((c) => c.gold);
    return tile(`${Math.round(100 * q.nugget_recall)}%`, "key facts covered") +
      tile(`${gold.filter((c) => c.n).length}/${gold.length}`, "relevant chunks reached the model") + agree;
  }

  function selectedBox(q) {
    if (state.selected === null) return "";
    const c = q.chunks[state.selected];
    return `<div class="selected-box"><div class="name">${c.n ? `[${c.n}] ` : ""}${escapeHtml(fileName(c.id))}</div>
      <div class="path">${escapeHtml(c.id)}</div>${chips(c)}
      <pre>${escapeHtml(c.preview)}${c.preview.length >= 700 ? "…" : ""}</pre>
      <a href="${escapeHtml(c.url)}" target="_blank" rel="noopener">${escapeHtml(c.url)}</a></div>`;
  }

  function renderPanel() {
    const q = state.question;
    const cards = q.chunks.map((c, index) => ({ c, index })).filter(({ c }) => c.n).sort((a, b) => a.c.n - b.c.n)
      .map(({ c, index }) => `<button class="card ${index === state.selected ? "selected" : ""}" data-index="${index}">
        <span class="n" style="background:${CSS_COLOR[foundBy(c)]}">${c.n}</span>
        <span><span class="name">${escapeHtml(fileName(c.id))}</span>
        <div class="path">${escapeHtml(folder(c.id))}</div>${chips(c)}</span></button>`).join("");
    const nuggets = q.nuggets ? `<details><summary>Key facts, as judged (${q.nuggets.length})</summary>
      ${q.nuggets.map((n) => `<div class="nugget ${n.verdict}">${escapeHtml(n.text)}</div>`).join("")}</details>` : "";
    document.getElementById("detail").innerHTML = `
      <p class="title"><span class="badge ${q.status}">${q.status}</span> ${escapeHtml(q.title)}</p>
      <div class="tiles">${tiles(q)}</div>
      ${selectedBox(q)}
      <h2>Sent to the model</h2>${cards}
      <details><summary>Answer</summary><div class="answer-text">${renderAnswer(q.answer)}</div></details>
      ${nuggets}
      <details><summary>Full question</summary><p style="color:var(--muted);white-space:pre-wrap">${escapeHtml(q.text)}</p></details>`;
  }

  function select(index, fly) {
    state.selected = index;
    draw();
    renderPanel();
    if (fly && index !== null) flyTo(position(state.question.chunks[index]), state.view === "local" ? 9 : 6);
  }
  function showQuestion(q) {
    state.question = q;
    state.selected = null;
    draw();
    renderPanel();
    document.getElementById("detail").scrollTop = 0;
    fit();
  }

  // ---------- wiring ----------
  const picker = document.getElementById("picker");
  const questions = D.questions.slice();
  function refreshPicker(selectedIndex) {
    picker.innerHTML = "";
    questions.forEach((q, i) => {
      const prefix = q.live ? "live" : `${Math.round(100 * q.nugget_recall)}%`;
      picker.add(new Option(`${prefix} · ${q.status} · ${q.title}`.slice(0, 95), i));
    });
    picker.value = selectedIndex;
  }
  picker.onchange = () => showQuestion(questions[picker.value]);

  document.getElementById("detail").addEventListener("click", (e) => {
    const card = e.target.closest(".card"), cite = e.target.closest(".cite");
    if (card) select(+card.dataset.index, true);
    if (cite) {
      const index = state.question.chunks.findIndex((c) => c.n === +cite.dataset.n);
      if (index >= 0) select(index, true);
    }
  });
  document.querySelectorAll("#legend input").forEach((box) => {
    box.onchange = () => { state.layers[box.dataset.layer] = box.checked; draw(); };
  });
  document.querySelectorAll("[data-view]").forEach((button) => {
    button.onclick = () => {
      state.view = button.dataset.view;
      document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b === button));
      draw();
      fit();
    };
  });
  document.getElementById("fit").onclick = fit;
  document.getElementById("zoom-in").onclick = () => zoom(0.7);
  document.getElementById("zoom-out").onclick = () => zoom(1.4);
  document.getElementById("rotate").onclick = (e) => {
    controls.autoRotate = !controls.autoRotate;
    e.target.classList.toggle("on", controls.autoRotate);
  };
  document.getElementById("counts").textContent =
    `${D.total_chunks.toLocaleString()} chunks`;

  // Click a dot to select it; ignore the click that ends a drag.
  const raycaster = new THREE.Raycaster(), mouse = new THREE.Vector2(), tooltip = document.getElementById("tooltip");
  let downAt = null;
  function pick(e) {
    mouse.set((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
    raycaster.setFromCamera(mouse, camera);
    const hit = raycaster.intersectObjects(markers)[0];
    return hit ? hit.object.userData.index : null;
  }
  canvas.addEventListener("pointerdown", (e) => { downAt = [e.clientX, e.clientY]; });
  canvas.addEventListener("pointerup", (e) => {
    if (downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) < 5) select(pick(e), false);
  });
  canvas.addEventListener("mousemove", (e) => {
    const index = pick(e);
    tooltip.style.display = index === null ? "none" : "block";
    canvas.style.cursor = index === null ? "" : "pointer";
    if (index !== null) {
      tooltip.textContent = state.question.chunks[index].id;
      tooltip.style.left = e.clientX + 14 + "px";
      tooltip.style.top = e.clientY + 14 + "px";
    }
  });

  // ---------- live questions (needs `rag serve`) ----------
  const askInput = document.getElementById("ask-input"), askButton = document.getElementById("ask-button");
  const askStatus = document.getElementById("ask-status");
  function setAsking(busy) { askInput.disabled = busy; askButton.disabled = busy; }
  fetch("api/health").then((r) => r.json()).then((health) => {
    setAsking(false);
    askStatus.textContent = `Live: answers come from the same pipeline as the CLI (${health.model}).`;
  }).catch(() => {
    askStatus.textContent = "Saved examples only. For live questions run `uv run rag serve` and open http://127.0.0.1:8000/rag_explorer.html";
  });
  document.getElementById("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const question = askInput.value.trim();
    if (!question) return;
    setAsking(true);
    askStatus.textContent = "Searching and answering… about 10 seconds.";
    fetch("api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question }) })
      .then((r) => r.json())
      .then((view) => {
        if (view.error) throw new Error(view.error);
        questions.unshift(view);
        refreshPicker(0);
        showQuestion(view);
        askStatus.textContent = `Answered in ${view.seconds}s for $${view.cost_usd.toFixed(3)}.`;
        askInput.value = "";
      })
      .catch((error) => { askStatus.textContent = "Failed: " + error.message; })
      .finally(() => setAsking(false));
  });

  // ---------- layout and loop ----------
  function resize() {
    const w = window.innerWidth, h = window.innerHeight, wide = w > 820;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.setViewOffset(w, h, wide ? 220 : 0, wide ? 0 : h * 0.22, w, h);
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  const projected = new THREE.Vector3();
  function placeLabels() {
    const w = window.innerWidth, h = window.innerHeight;
    for (const { div, point } of labels) {
      projected.copy(point).project(camera);
      div.style.display = projected.z < 1 ? "" : "none";
      div.style.left = ((projected.x + 1) / 2) * w + "px";
      div.style.top = ((1 - projected.y) / 2) * h + "px";
    }
  }

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function frame() {
    if (moving) {
      const ease = reduceMotion ? 1 : 0.08;
      camera.position.lerp(camGoal, ease);
      controls.target.lerp(targetGoal, ease);
      if (camera.position.distanceTo(camGoal) < 0.03) moving = false;
    }
    controls.update();
    renderer.render(scene, camera);
    placeLabels();
    requestAnimationFrame(frame);
  }
  refreshPicker(0);
  showQuestion(questions[0]);
  requestAnimationFrame(frame);
})();
