const userInput = document.getElementById("graph-user-id");
const refreshBtn = document.getElementById("graph-refresh-btn");
const autoToggle = document.getElementById("graph-auto");
const detailsBox = document.getElementById("graph-details");
const memText = document.getElementById("mem-text");
const memType = document.getElementById("mem-type");
const memSens = document.getElementById("mem-sens");
const memImp = document.getElementById("mem-imp");
const memCreateBtn = document.getElementById("mem-create-btn");
const memUpdateBtn = document.getElementById("mem-update-btn");
const memDeleteBtn = document.getElementById("mem-delete-btn");

let graphInstance = null;
let currentData = { nodes: [], links: [] };
let selectedNode = null;
let autoTimer = null;
let resizeBound = false;

function resizeGraph() {
  if (!graphInstance) return;
  const container = document.getElementById("graph-3d");
  if (!container) return;
  const width = container.clientWidth || window.innerWidth * 0.7;
  const height = container.clientHeight || window.innerHeight - 56;
  graphInstance.width(width);
  graphInstance.height(height);
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function nodeColor(group) {
  const g = (group || "").toLowerCase();
  if (g === "user") return "#2563eb";
  if (g.startsWith("entity")) return "#22c55e";
  if (g === "event") return "#f97316";
  if (g === "assertion") return "#8b5cf6";
  if (g === "source") return "#64748b";
  return "#6b7280";
}

function detailRow(label, value) {
  if (value === undefined || value === null || value === "") return "";
  return `<div><strong>${escapeHtml(label)}:</strong> ${escapeHtml(value)}</div>`;
}

function renderDetails(node) {
  if (!node) {
    detailsBox.innerHTML = '<div class=\"muted\">点击节点查看详情。</div>';
    memUpdateBtn.disabled = true;
    memDeleteBtn.disabled = true;
    return;
  }
  selectedNode = node;
  const group = (node.group || "").toLowerCase();
  const isEvent = group === "event";
  memUpdateBtn.disabled = !isEvent;
  memDeleteBtn.disabled = !isEvent;

  let body = "";
  if (group === "user") {
    body += '<div class="graph-details-title">用户</div>';
    body += detailRow("ID", node.id ? node.id.replace("user:", "") : "");
    body += detailRow("名称", node.label || "");
  } else if (group.startsWith("entity")) {
    body += '<div class="graph-details-title">实体</div>';
    body += detailRow("名称", node.label || "");
    body += detailRow("类型", node.entity_type || node.group || "");
    body += detailRow("隐私", node.privacy_level || "");
    body += detailRow("别名", (node.aliases || []).join(", "));
    if (node.description || node.title) {
      body += '<div class="graph-details-section-title">描述</div>';
      body += `<div class="graph-details-body">${escapeHtml(node.description || node.title || "")}</div>`;
    }
  } else if (group === "event") {
    body += '<div class="graph-details-title">事件</div>';
    body += detailRow("类型", node.event_type || "");
    body += detailRow("重要性", node.importance);
    body += detailRow("状态", node.status || "");
    body += detailRow("隐私", node.privacy_level || "");
    body += detailRow("时间", node.start_ts || "");
    body += '<div class="graph-details-section-title">摘要</div>';
    body += `<div class="graph-details-body">${escapeHtml(node.summary || node.label || "")}</div>`;
  } else if (group === "assertion") {
    body += '<div class="graph-details-title">断言</div>';
    body += detailRow("谓词", node.predicate || "");
    body += detailRow("对象类型", node.object_kind || "");
    body += detailRow("对象", node.object_literal || "");
    body += detailRow("置信度", node.confidence);
    body += detailRow("重要性", node.importance);
    body += detailRow("状态", node.status || "");
    body += detailRow("隐私", node.privacy_level || "");
    body += detailRow("冲突", node.dispute_status || "");
    body += detailRow("生效时间", node.valid_from || "");
    body += detailRow("键", node.assertion_key || "");
  } else if (group === "source") {
    body += '<div class="graph-details-title">来源</div>';
    body += detailRow("类型", node.source_type || "");
    body += detailRow("隐私", node.privacy_level || "");
    body += detailRow("时间", node.ts || "");
    body += detailRow("会话", node.session_id || "");
    body += '<div class="graph-details-section-title">片段</div>';
    body += `<div class="graph-details-body">${escapeHtml(node.snippet || node.label || "")}</div>`;
  } else {
    body += '<div class="graph-details-title">节点</div>';
    body += detailRow("名称", node.label || "");
  }

  if (isEvent) {
    memText.value = node.summary || "";
    memType.value = node.event_type || "note";
    memSens.value = node.privacy_level || "normal";
    try {
      memImp.value = Number(node.importance || 0.5).toFixed(2);
    } catch (err) {
      memImp.value = "0.5";
    }
  }

  detailsBox.innerHTML = body;
}

async function loadGraph() {
  const rawUid = userInput.value.trim();
  const uid = !rawUid || rawUid === "??" || rawUid === "?" || rawUid === "？" ? "小智" : rawUid;
  if (uid !== rawUid) {
    userInput.value = uid;
  }
  detailsBox.innerHTML = '<div class=\"muted\">加载中...</div>';
  try {
    const resp = await fetch(`/api/graph?user_id=${encodeURIComponent(uid)}`);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const data = await resp.json();
    const nodes = data.nodes.map((n) => ({
      ...n,
      color: nodeColor(n.group),
    }));
    const links = data.edges.map((e) => ({
      source: e.from,
      target: e.to,
      label: e.label,
    }));
    currentData = { nodes, links };
    renderDetails(null);

    if (!graphInstance) {
      graphInstance = ForceGraph3D()(document.getElementById("graph-3d"))
        .nodeAutoColorBy("group")
        .nodeLabel((n) => `${n.label}\n${n.title || ""}`)
        .nodeRelSize(6)
        .linkLabel((l) => l.label || "")
        .linkDirectionalParticles(2)
        .linkDirectionalParticleSpeed(0.002)
        .onNodeClick((node) => {
          renderDetails(node);
        })
        .nodeThreeObject((node) => {
          const group = new THREE.Group();
          const radius = 6;
          const sphere = new THREE.Mesh(
            new THREE.SphereGeometry(radius, 16, 16),
            new THREE.MeshBasicMaterial({ color: node.color || nodeColor(node.group) })
          );
          group.add(sphere);
          const label = node.label || "";
          if (label) {
            const sprite = new SpriteText(label);
            sprite.color = "#ffffff";
            sprite.textHeight = 4;
            sprite.position.set(0, 0, radius + 0.5);
            group.add(sprite);
          }
          return group;
        })
        .nodeThreeObjectExtend(true);
      resizeGraph();
      if (!resizeBound) {
        window.addEventListener("resize", () => {
          resizeGraph();
        });
        resizeBound = true;
      }
    }
    graphInstance.graphData(currentData);
    resizeGraph();
    setTimeout(() => {
      graphInstance.zoomToFit(800, 80);
    }, 200);
  } catch (err) {
    detailsBox.innerHTML = `<div class=\"muted\">加载失败：${escapeHtml(
      err.message
    )}</div>`;
  }
}

async function createMemory() {
  const uid = userInput.value.trim() || "小智";
  const body = {
    user_id: uid,
    text: memText.value.trim(),
    memory_type: memType.value.trim() || "note",
    sensitivity: memSens.value,
    importance: parseFloat(memImp.value) || 0.5,
  };
  if (!body.text) {
    alert("请填写摘要");
    return;
  }
  const resp = await fetch("/api/graph/memory", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    alert("创建失败");
    return;
  }
  await loadGraph();
}

async function updateMemory() {
  if (!selectedNode || String(selectedNode.group || "").toLowerCase() !== "event") {
    alert("请选择事件节点进行更新");
    return;
  }
  const body = {
    text: memText.value.trim() || undefined,
    memory_type: memType.value.trim() || undefined,
    sensitivity: memSens.value || undefined,
    importance: memImp.value ? parseFloat(memImp.value) : undefined,
  };
  const resp = await fetch(`/api/graph/memory/${selectedNode.id}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    alert("更新失败");
    return;
  }
  await loadGraph();
}

async function deleteMemory() {
  if (!selectedNode || String(selectedNode.group || "").toLowerCase() !== "event") {
    alert("请选择事件节点进行删除");
    return;
  }
  const resp = await fetch(`/api/graph/memory/${selectedNode.id}`, {
    method: "DELETE",
  });
  if (!resp.ok) {
    alert("删除失败");
    return;
  }
  selectedNode = null;
  await loadGraph();
}

refreshBtn.addEventListener("click", loadGraph);
memCreateBtn.addEventListener("click", createMemory);
memUpdateBtn.addEventListener("click", updateMemory);
memDeleteBtn.addEventListener("click", deleteMemory);
autoToggle.addEventListener("change", (e) => {
  if (e.target.checked) {
    if (autoTimer) clearInterval(autoTimer);
    autoTimer = setInterval(loadGraph, 10000);
  } else {
    if (autoTimer) clearInterval(autoTimer);
    autoTimer = null;
  }
});

window.addEventListener("load", loadGraph);
