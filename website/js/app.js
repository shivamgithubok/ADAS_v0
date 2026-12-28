/* Walkthrough interactions: nav, architecture, workflow, demo, Mermaid. */

(function () {
  const data = window.ADAS;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  /* ---------- nav ---------- */
  const nav = $("#nav");
  const menuBtn = $("#menuBtn");
  const items = $$(".nav a.item");

  menuBtn?.addEventListener("click", () => nav.classList.toggle("open"));
  items.forEach((a) =>
    a.addEventListener("click", () => nav.classList.remove("open"))
  );

  const sections = items
    .map((a) => document.getElementById(a.getAttribute("href").slice(1)))
    .filter(Boolean);

  const spy = () => {
    const y = window.scrollY + 80;
    let current = sections[0];
    for (const sec of sections) {
      if (sec.offsetTop <= y) current = sec;
    }
    items.forEach((a) =>
      a.classList.toggle("active", a.getAttribute("href") === "#" + current.id)
    );
  };
  window.addEventListener("scroll", spy, { passive: true });
  spy();

  /* ---------- architecture ---------- */
  const inspector = $("#inspector");
  const board = $("#archBoard");
  let selected = "lanes";

  function related(id) {
    const set = new Set([id]);
    data.edges.forEach(([a, b]) => {
      if (a === id) set.add(b);
      if (b === id) set.add(a);
    });
    return set;
  }

  function renderInspector(id) {
    const n = data.nodes[id];
    if (!n) return;
    inspector.innerHTML = `
      <div class="tag">${n.layer}</div>
      <h3>${n.title}</h3>
      <p class="muted">${n.role}</p>
      <dl>
        <dt>Source</dt><dd><code>${n.file}</code></dd>
        <dt>Inputs</dt><dd>${n.inputs}</dd>
        <dt>Outputs</dt><dd>${n.outputs}</dd>
        <dt>Notes</dt><dd>${n.notes}</dd>
      </dl>`;
  }

  function highlight(id) {
    selected = id;
    const rel = related(id);
    $$(".node", board).forEach((el) => {
      const nid = el.dataset.id;
      el.classList.toggle("active", nid === id);
      el.classList.toggle("dim", !rel.has(nid));
    });
    renderInspector(id);
    drawFlow(id);
  }

  function nodeCenter(id) {
    const el = board.querySelector(`.node[data-id="${id}"]`);
    if (!el) return null;
    const br = board.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    return {
      x: r.left - br.left + r.width / 2,
      y: r.top - br.top + r.height / 2,
    };
  }

  function drawFlow(focus) {
    const svg = $("#flowSvg");
    const w = board.clientWidth;
    const h = board.clientHeight;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.innerHTML = "";
    const rel = related(focus);
    data.edges.forEach(([a, b], i) => {
      const p1 = nodeCenter(a);
      const p2 = nodeCenter(b);
      if (!p1 || !p2) return;
      const midY = (p1.y + p2.y) / 2;
      const d = `M ${p1.x} ${p1.y} C ${p1.x} ${midY}, ${p2.x} ${midY}, ${p2.x} ${p2.y}`;
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", d);
      path.setAttribute("id", "e" + i);
      const on = a === focus || b === focus;
      if (on) path.classList.add("active");
      if (!rel.has(a) || !rel.has(b)) path.style.opacity = "0.22";
      svg.appendChild(path);
      if (on && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("r", "3.2");
        c.classList.add("pulse");
        const anim = document.createElementNS("http://www.w3.org/2000/svg", "animateMotion");
        anim.setAttribute("dur", "1.8s");
        anim.setAttribute("repeatCount", "indefinite");
        anim.setAttribute("path", d);
        c.appendChild(anim);
        svg.appendChild(c);
      }
    });
  }

  $$(".node", board).forEach((el) => {
    el.addEventListener("click", () => highlight(el.dataset.id));
  });
  highlight("lanes");
  window.addEventListener("resize", () => drawFlow(selected));
  window.addEventListener("load", () => drawFlow(selected));
  requestAnimationFrame(() => drawFlow(selected));

  /* ---------- mermaid ---------- */
  const mermaidHost = $("#mermaidHost");
  const mermaidViews = {
    system: data.mermaid.system,
    pipeline: data.mermaid.pipeline,
    qwen: data.mermaid.qwen,
  };

  async function showMermaid(key) {
    $$("[data-mermaid]").forEach((b) => b.classList.toggle("on", b.dataset.mermaid === key));
    mermaidHost.innerHTML = `<pre class="mermaid">${mermaidViews[key]}</pre>`;
    if (window.mermaid) {
      try {
        await window.mermaid.run({ nodes: mermaidHost.querySelectorAll(".mermaid") });
      } catch (err) {
        mermaidHost.innerHTML = `<pre class="code">${mermaidViews[key]}</pre>`;
      }
    }
  }

  $$("[data-mermaid]").forEach((b) =>
    b.addEventListener("click", () => showMermaid(b.dataset.mermaid))
  );

  function bootMermaid() {
    if (!window.mermaid) {
      mermaidHost.innerHTML = `<pre class="code">${data.mermaid.system}</pre>`;
      return;
    }
    window.mermaid.initialize({
      startOnLoad: false,
      theme: "dark",
      securityLevel: "strict",
      flowchart: { useMaxWidth: false, htmlLabels: true, nodeSpacing: 36, rankSpacing: 48, padding: 12 },
      sequence: { useMaxWidth: false, actorFontSize: 14, noteFontSize: 13, messageFontSize: 13 },
      themeVariables: {
        darkMode: true,
        background: "#0c0d14",
        primaryColor: "#181826",
        primaryTextColor: "#f4f4f8",
        primaryBorderColor: "#9488e0",
        lineColor: "#4cd6ff",
        secondaryColor: "#12121c",
        tertiaryColor: "#0c0d14",
        fontFamily: "Inter, sans-serif",
        fontSize: "14px",
      },
    });
    showMermaid("system");
  }

  if (window.mermaid) bootMermaid();
  else window.addEventListener("load", bootMermaid);

  /* ---------- workflow ---------- */
  let step = 0;
  const stepBtns = $$("#stepper button");
  const progress = $("#stepProgress");

  function renderStep(i) {
    step = (i + data.workflow.length) % data.workflow.length;
    const s = data.workflow[step];
    stepBtns.forEach((b, idx) => b.classList.toggle("on", idx === step));
    progress.style.width = ((step + 1) / data.workflow.length) * 100 + "%";
    $("#stepTitle").textContent = s.title;
    $("#stepFile").textContent = s.file;
    $("#stepSummary").textContent = s.summary;
    $("#stepDetail").innerHTML = s.detail.map((d) => `<li>${d}</li>`).join("");
    $("#stepCode").textContent = s.code;
  }

  stepBtns.forEach((b, i) => b.addEventListener("click", () => renderStep(i)));
  $("#stepPrev").addEventListener("click", () => renderStep(step - 1));
  $("#stepNext").addEventListener("click", () => renderStep(step + 1));
  document.addEventListener("keydown", (e) => {
    if (e.target.matches("input, textarea")) return;
    if (e.key === "ArrowRight") renderStep(step + 1);
    if (e.key === "ArrowLeft") renderStep(step - 1);
  });
  renderStep(0);

  /* ---------- components filter ---------- */
  $$("#compFilters button").forEach((b) => {
    b.addEventListener("click", () => {
      $$("#compFilters button").forEach((x) => x.classList.toggle("on", x === b));
      const g = b.dataset.group;
      $$("#compList .acc").forEach((acc) => {
        acc.classList.toggle("hidden", g !== "all" && acc.dataset.group !== g);
      });
    });
  });

  /* ---------- demo gallery ---------- */
  const stageImg = $("#stageImg");
  const stageTitle = $("#stageTitle");
  const stageText = $("#stageText");
  function showDemo(i) {
    const d = data.demos[i];
    stageImg.src = d.src;
    stageImg.alt = d.title + " cluster state";
    stageTitle.textContent = d.title;
    stageText.textContent = d.text;
    $$("#thumbs button").forEach((b, idx) => b.classList.toggle("on", idx === i));
  }
  $$("#thumbs button").forEach((b, i) => b.addEventListener("click", () => showDemo(i)));
  showDemo(0);
})();
