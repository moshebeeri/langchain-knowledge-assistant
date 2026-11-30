/* RAG explorer: the corpus as a 3D point cloud, with one real test question at a time.
   Data comes from rag_data.js, written by export_data.py from the evaluation run. */
(function () {
  const D = window.RAG_DATA;
  const SCALE = 60; // PCA coordinates are small; spread them out
  const LAYERS = { bm25: 0xfb923c, dense: 0x60a5fa, context: 0xffffff, gold: 0x4ade80 };
  const SIZES = { bm25: 0.32, dense: 0.32, context: 0.6, gold: 0.45 };
  const pos = (i) => new THREE.Vector3(...D.points[i]).multiplyScalar(SCALE);

  const canvas = document.getElementById("scene");
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0f1c);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 500);
  camera.position.set(0, 10, 55);
  const controls = new THREE.OrbitControls(camera, canvas);
  controls.enableDamping = true;

  // Background cloud: every sampled chunk, tinted by source repository.
  const palette = D.repos.map((_, i) => new THREE.Color().setHSL(i / D.repos.length, 0.45, 0.42));
  const cloudPositions = new Float32Array(D.points.length * 3);
  const cloudColors = new Float32Array(D.points.length * 3);
  D.points.forEach((p, i) => {
    cloudPositions.set(p.map((c) => c * SCALE), i * 3);
    palette[D.point_repo[i]].toArray(cloudColors, i * 3);
  });
  const cloudGeometry = new THREE.BufferGeometry();
  cloudGeometry.setAttribute("position", new THREE.BufferAttribute(cloudPositions, 3));
  cloudGeometry.setAttribute("color", new THREE.BufferAttribute(cloudColors, 3));
  const cloud = new THREE.Points(cloudGeometry,
    new THREE.PointsMaterial({ size: 0.28, vertexColors: true, transparent: true, opacity: 0.55 }));
  scene.add(cloud);

  const overlay = new THREE.Group();
  scene.add(overlay);
  const sphere = new THREE.SphereGeometry(1, 16, 16);
  let current = null, pickable = [];
  const visible = { bm25: true, dense: true, context: true, gold: true };

  function marker(point, color, size, name) {
    const mesh = new THREE.Mesh(sphere, new THREE.MeshBasicMaterial({ color }));
    mesh.position.copy(point);
    mesh.scale.setScalar(size);
    mesh.userData.name = name;
    return mesh;
  }

  function drawQuestion(q) {
    current = q;
    overlay.clear();
    pickable = [];
    const origin = new THREE.Vector3(...q.vector).multiplyScalar(SCALE);
    overlay.add(marker(origin, 0xff4d8d, 0.8, "Question: " + q.title));
    // Draw big-to-small so smaller layers stay visible when a chunk is in several.
    for (const layer of ["context", "gold", "bm25", "dense"]) {
      if (!visible[layer]) continue;
      for (const i of q[layer]) {
        const mesh = marker(pos(i), LAYERS[layer], SIZES[layer], D.point_id[i]);
        overlay.add(mesh);
        pickable.push(mesh);
        if (layer === "context") {
          const geometry = new THREE.BufferGeometry().setFromPoints([origin, pos(i)]);
          overlay.add(new THREE.Line(geometry, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35 })));
        }
      }
    }
    flyTo(origin, 34);
    renderDetail(q);
  }

  // ---------- side panel ----------
  const escapeHtml = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  function renderAnswer(text) {
    const parts = escapeHtml(text).split(/```[a-z]*\n?([\s\S]*?)```/g);
    return parts.map((part, i) => i % 2 ? `<pre><code>${part}</code></pre>` :
      part.replace(/`([^`\n]+)`/g, "<code>$1</code>")
          .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
          .replace(/\[(\d+)\]/g, '<span class="cite" data-n="$1">$1</span>')).join("");
  }

  function sourceRow(q, n) {
    const i = q.context[n - 1], inList = (key) => q[key].indexOf(i) + 1;
    const tags = [];
    if (inList("bm25")) tags.push(`keyword rank ${inList("bm25")}`);
    if (inList("dense")) tags.push(`vector rank ${inList("dense")}`);
    if (q.gold.includes(i)) tags.push("labelled relevant");
    if (q.cited.includes(i)) tags.push("cited");
    return `<div class="source" data-point="${i}"><b>[${n}]</b> ${escapeHtml(D.point_id[i])}<small>${tags.join(" · ")}</small></div>`;
  }

  function renderDetail(q) {
    const overlap = q.bm25.filter((i) => q.dense.includes(i)).length;
    const goldInContext = q.gold.filter((i) => q.context.includes(i)).length;
    document.getElementById("detail").innerHTML = `
      <p><span class="badge ${q.status}">${q.status}</span>
         &nbsp;key facts covered: <b>${(100 * q.nugget_recall).toFixed(0)}%</b></p>
      <p style="color:var(--muted)">${escapeHtml(q.text.slice(0, 360))}${q.text.length > 360 ? "…" : ""}</p>
      <h2>What retrieval did</h2>
      <ul><li>Keyword and vector search agree on <b>${overlap}</b> of their top 20 chunks.</li>
          <li><b>${goldInContext}</b> of ${q.gold.length} labelled-relevant chunks reached the model.</li></ul>
      <h2>Answer</h2><div class="answer-text">${renderAnswer(q.answer)}</div>
      <h2>Key facts, as judged</h2>
      ${q.nuggets.map((n) => `<div class="nugget ${n.verdict}">${escapeHtml(n.text)}</div>`).join("")}
      <h2>Chunks sent to the model</h2>
      ${q.context.map((_, k) => sourceRow(q, k + 1)).join("")}`;
    document.getElementById("detail").scrollTop = 0;
  }

  document.getElementById("detail").addEventListener("click", (e) => {
    const cite = e.target.closest(".cite"), source = e.target.closest(".source");
    if (cite && current.context[cite.dataset.n - 1] !== undefined) flyTo(pos(current.context[cite.dataset.n - 1]), 10);
    if (source) flyTo(pos(+source.dataset.point), 10);
  });

  const picker = document.getElementById("picker");
  D.questions.forEach((q, i) => {
    picker.add(new Option(`${(100 * q.nugget_recall).toFixed(0)}% · ${q.status} · ${q.title}`.slice(0, 90), i));
  });
  picker.onchange = () => drawQuestion(D.questions[picker.value]);
  document.querySelectorAll("#legend input").forEach((box) => {
    box.onchange = () => { visible[box.dataset.layer] = box.checked; drawQuestion(current); };
  });
  document.getElementById("variance").textContent =
    `${D.points.length.toLocaleString()} of ${D.total_chunks.toLocaleString()} chunks`;
  document.querySelector(".panel > .hint:last-child").textContent +=
    ` The 3D view is a projection that keeps ${(100 * D.explained_variance).toFixed(0)}% of the variance of the 384-dimensional vectors, so distances here are approximate.`;

  // ---------- camera, hover, loop ----------
  const camGoal = new THREE.Vector3(), targetGoal = new THREE.Vector3();
  let moving = false;
  function flyTo(point, distance) {
    targetGoal.copy(point);
    const direction = camera.position.clone().sub(controls.target).normalize();
    camGoal.copy(point).add(direction.multiplyScalar(distance));
    moving = true;
  }
  controls.addEventListener("start", () => { moving = false; });

  const raycaster = new THREE.Raycaster(), mouse = new THREE.Vector2(), tooltip = document.getElementById("tooltip");
  canvas.addEventListener("mousemove", (e) => {
    mouse.set((e.clientX / window.innerWidth) * 2 - 1, -(e.clientY / window.innerHeight) * 2 + 1);
    raycaster.setFromCamera(mouse, camera);
    const hit = raycaster.intersectObjects(pickable)[0];
    tooltip.style.display = hit ? "block" : "none";
    if (hit) {
      tooltip.textContent = hit.object.userData.name;
      tooltip.style.left = e.clientX + 14 + "px";
      tooltip.style.top = e.clientY + 14 + "px";
    }
  });

  function resize() {
    const w = window.innerWidth, h = window.innerHeight, wide = w > 820;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.setViewOffset(w, h, wide ? 220 : 0, wide ? 0 : h * 0.22, w, h);
    camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize);
  resize();

  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function frame() {
    if (moving) {
      const ease = reduceMotion ? 1 : 0.07;
      camera.position.lerp(camGoal, ease);
      controls.target.lerp(targetGoal, ease);
      if (camera.position.distanceTo(camGoal) < 0.05) moving = false;
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(frame);
  }
  drawQuestion(D.questions[0]);
  requestAnimationFrame(frame);
})();
