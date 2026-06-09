const userInput = document.getElementById("lance-user-id");
const limitInput = document.getElementById("lance-limit");
const refreshBtn = document.getElementById("lance-refresh-btn");
const autoToggle = document.getElementById("lance-auto");
const detailsBox = document.getElementById("lance-details");

let graphInstance = null;
let currentData = { nodes: [], links: [] };
let selectedNode = null;
let autoTimer = null;
let resizeBound = false;

function resizeGraph() {
  if (!graphInstance) return;
  const container = document.getElementById("lance-graph-3d");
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
  if (group === "user") return "#2563eb";
  if (group === "type") return "#22c55e";
  if (group === "doc") return "#8b5cf6";
  if (group === "summary") return "#f97316";
  return "#6b7280";
}

function nodeDisplayLabel(node) {
  if (!node) return "";
  if (node.group === "user") return node.label || node.user_id || "user";
  if (node.group === "type") return node.label || "分类";
  if (node.group === "doc") return node.label || node.source || node.doc_id || "文件";
  if (node.group === "summary") return "摘要";
  return node.label || node.group || node.id || "";
}

function detailRow(label, value) {
  if (value === undefined || value === null || value === "") return "";
  return `<div><strong>${escapeHtml(label)}:</strong> ${escapeHtml(value)}</div>`;
}

function translateTags(tags) {
  if (!tags) return "";
  return String(tags)
    .replace(/category:/gi, "类别:")
    .replace(/keywords:/gi, "关键词:")
    .replace(/topics:/gi, "主题:")
    .replace(/file_kind_cn:/gi, "文件类型:")
    .replace(/file_kind:/gi, "文件类型:")
    .replace(/file_type:/gi, "后缀:");
}

function renderDetails(node) {
  if (!detailsBox) return;
  if (!node) {
    detailsBox.innerHTML = '<div class="muted">点击节点查看详情。</div>';
    return;
  }
  selectedNode = node;
  const group = (node.group || "").toLowerCase();

  let body = "";
  if (group === "user") {
    body += '<div class="graph-details-title">用户</div>';
    body += detailRow("ID", node.id ? node.id.replace("user:", "") : "");
    body += detailRow("名称", node.label || "");
  } else if (group === "type") {
    body += '<div class="graph-details-title">分类</div>';
    body += detailRow("类别", node.label || "");
    body += detailRow("关键词", node.keywords || "");
  } else if (group === "doc") {
    body += '<div class="graph-details-title">文件</div>';
    body += detailRow("标题", node.label || "");
    body += detailRow("类别", node.category || "");
    body += detailRow("关键词", node.keywords || "");
    body += detailRow("来源类型", node.source_type || "");
    body += detailRow("创建时间", node.created_at || "");
    body += detailRow("来源", node.source || "");
    if (node.tags) {
      body += '<div class="graph-details-section-title">标签</div>';
      body += `<div class="graph-details-body">${escapeHtml(translateTags(node.tags))}</div>`;
    }
  } else if (group === "summary") {
    body += '<div class="graph-details-title">摘要</div>';
    body += detailRow("文件ID", node.doc_id || "");
    body += '<div class="graph-details-section-title">内容</div>';
    body += `<div class="graph-details-body">${escapeHtml(node.text || "")}</div>`;
  } else {
    body += '<div class="graph-details-title">节点</div>';
    body += detailRow("名称", node.label || node.id || "");
  }

  detailsBox.innerHTML = body;
}

async function loadGraph() {
  const rawUid = (userInput && userInput.value ? userInput.value.trim() : "") || "小智";
  const uid = rawUid;
  if (userInput) userInput.value = uid;
  const limit = parseInt((limitInput && limitInput.value) || "120", 10) || 120;
  if (detailsBox) {
    detailsBox.innerHTML = '<div class="muted">加载中...</div>';
  }

  try {
    const resp = await fetch(
      `/api/lance_graph?user_id=${encodeURIComponent(uid)}&limit=${encodeURIComponent(limit)}`
    );
    if (!resp.ok) {
      const msg = await resp.text().catch(() => "");
      throw new Error(`HTTP ${resp.status}${msg ? `: ${msg.slice(0, 180)}` : ""}`);
    }
    const data = await resp.json();
    const nodes = (data.nodes || []).map((n) => ({
      ...n,
      color: nodeColor(n.group),
      labelText: nodeDisplayLabel(n),
    }));
    const links = (data.edges || []).map((e) => ({
      source: e.from,
      target: e.to,
      label: e.label,
    }));
    currentData = { nodes, links };
    renderDetails(selectedNode || null);

    if (!graphInstance) {
      const container = document.getElementById("lance-graph-3d");
      graphInstance = ForceGraph3D()(container)
        .nodeAutoColorBy("group")
        .nodeLabel((n) => `${n.labelText || ""}\n${n.keywords || ""}`)
        .nodeRelSize(6)
        .linkLabel((l) => l.label || "")
        .linkDirectionalParticles(2)
        .linkDirectionalParticleSpeed(0.002)
        .onNodeClick((node) => {
          renderDetails(node);
        })
        .onNodeHover((node) => {
          if (node) {
            renderDetails(node);
          } else if (selectedNode) {
            renderDetails(selectedNode);
          }
        })
        .nodeThreeObject((node) => {
          const group = new THREE.Group();
          const radius = 6;
          const sphere = new THREE.Mesh(
            new THREE.SphereGeometry(radius, 16, 16),
            new THREE.MeshBasicMaterial({ color: node.color || nodeColor(node.group) })
          );
          group.add(sphere);
          const label = node.labelText || "";
          if (label && typeof SpriteText === "function") {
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
      try {
        graphInstance.zoomToFit(800, 80);
      } catch (err) {
        /* ignore */
      }
    }, 200);
  } catch (err) {
    if (detailsBox) {
      detailsBox.innerHTML = `<div class="muted">加载失败：${escapeHtml(
        err.message
      )}</div>`;
    }
  }
}

if (refreshBtn) {
  refreshBtn.addEventListener("click", loadGraph);
}

if (autoToggle) {
  autoToggle.addEventListener("change", (e) => {
    if (e.target.checked) {
      if (autoTimer) clearInterval(autoTimer);
      autoTimer = setInterval(loadGraph, 10000);
    } else {
      if (autoTimer) clearInterval(autoTimer);
      autoTimer = null;
    }
  });
}

window.addEventListener("load", loadGraph);
