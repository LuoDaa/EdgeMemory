(() => {
  const app = document.getElementById("app");
  const globalStatus = document.getElementById("global-status");
  const chatList = document.getElementById("chat-list");
  const attachBtn = document.getElementById("attach-btn");
  const fileInput = document.getElementById("file-input");
  const attachHint = document.getElementById("attach-hint");
  const fileChips = document.getElementById("file-chips");
  const clearBtn = document.getElementById("clear-files");
  const prompt = document.getElementById("prompt");
  const sendBtn = document.getElementById("send-btn");
  const uploadStatus = document.getElementById("upload-status");

  const MAX_HISTORY = 4;
  const userId = "小智";
  const uploads = new Map();
  const queue = [];
  let running = false;
  let threadId = "";
  const messages = [];

  const statusText = {
    queued: "排队中",
    uploading: "解析中",
    done: "已完成",
    failed: "失败",
    timeout: "超时",
  };

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  const fileKey = (file) => `${file.name}-${file.size}-${file.lastModified}`;

  const setMode = (mode) => {
    app.dataset.mode = mode;
  };

  const setHasUploads = (has) => {
    app.dataset.hasUploads = has ? "true" : "false";
  };

  const hasPending = () =>
    Array.from(uploads.values()).some((item) => item.status === "queued" || item.status === "uploading");

  const updateGlobalStatus = (text) => {
    globalStatus.textContent = text;
  };

  const updateHint = () => {
    const count = uploads.size;
    if (count) {
      attachHint.textContent = `已添加${count} 个文件`;
    } else {
      attachHint.textContent = "拖入文件或图片";
    }
  };

  const updateSendState = () => {
    const pending = hasPending();
    sendBtn.disabled = pending;
    prompt.disabled = false;
    clearBtn.disabled = pending;
    if (pending) {
      uploadStatus.textContent = "文件解析中，暂不可对话";
      updateGlobalStatus("解析中");
      return;
    }

    if (!uploads.size) {
      uploadStatus.textContent = "";
      updateGlobalStatus("准备就绪");
      return;
    }

    const total = uploads.size;
    const ok = Array.from(uploads.values()).filter((item) => item.status === "done").length;
    if (ok === total) {
      uploadStatus.textContent = "文件解析完成，可以开始对话";
    } else {
      uploadStatus.textContent = "部分文件解析失败，可继续对话";
    }
    updateGlobalStatus("准备就绪");
  };

  const renderChips = () => {
    fileChips.innerHTML = "";
    if (!uploads.size) {
      fileChips.style.display = "none";
      return;
    }
    fileChips.style.display = "flex";
    uploads.forEach((item) => {
      const chip = document.createElement("div");
      chip.className = "file-chip";
      chip.dataset.status = item.status;

      const textWrap = document.createElement("div");
      textWrap.className = "chip-text";

      const title = document.createElement("div");
      title.className = "chip-title";
      title.textContent = item.title || item.name;
      textWrap.appendChild(title);

      const meta = document.createElement("div");
      meta.className = "chip-meta";
      const suffix = item.error ? ` · ${item.error}` : "";
      meta.textContent = `${statusText[item.status] || "处理中"}${suffix}`;
      textWrap.appendChild(meta);

      const indicator = document.createElement("div");
      indicator.className = "status-indicator";
      indicator.dataset.status = item.status;

      const remove = document.createElement("button");
      remove.className = "chip-remove";
      remove.type = "button";
      remove.textContent = "×";
      remove.title = "移除";
      remove.disabled = item.status === "uploading";
      remove.addEventListener("click", () => removeFile(item.key));

      chip.appendChild(textWrap);
      chip.appendChild(indicator);
      chip.appendChild(remove);
      fileChips.appendChild(chip);
    });
  };

  const removeFile = (key) => {
    if (hasPending()) {
      uploadStatus.textContent = "文件解析中，无法清空";
      return;
    }
    uploads.delete(key);
    const index = queue.indexOf(key);
    if (index >= 0) {
      queue.splice(index, 1);
    }
    setHasUploads(uploads.size > 0);
    updateHint();
    renderChips();
    updateSendState();
  };

  const clearFiles = () => {
    if (hasPending()) {
      uploadStatus.textContent = "文件解析中，无法清空";
      return;
    }
    uploads.clear();
    queue.length = 0;
    setHasUploads(false);
    updateHint();
    renderChips();
    updateSendState();
  };

  const requestJson = async (res) => {
    const text = await res.text();
    if (!text) {
      return {};
    }
    try {
      return JSON.parse(text);
    } catch (err) {
      return { detail: text };
    }
  };

  const pollUploadStatus = async (jobId, fallbackTitle) => {
    const deadline = Date.now() + 120000;
    let lastError = "";
    while (Date.now() < deadline) {
      await sleep(1000);
      const res = await fetch(`/upload_status/${jobId}`, { cache: "no-store" });
      if (res.status === 404) {
        continue;
      }
      const data = await requestJson(res);
      if (!res.ok) {
        lastError = data.detail || data.message || `状态查询失败(${res.status})`;
        continue;
      }
      const status = String(data.status || "").toLowerCase();
      if (status === "done") {
        return { status: "done", title: data.title || fallbackTitle };
      }
      if (status === "failed") {
        return { status: "failed", error: data.detail || data.message || "解析失败" };
      }
    }
    return { status: "timeout", error: lastError || "解析超时" };
  };

  const uploadFile = async (item) => {
    const form = new FormData();
    form.append("file", item.file, item.name);
    form.append("thread_id", ensureThreadId());
    form.append("user_id", userId);
    const res = await fetch("/upload", {
      method: "POST",
      body: form,
    });
    const data = await requestJson(res);
    if (!res.ok) {
      throw new Error(data.detail || data.message || `上传失败(${res.status})`);
    }
    const title = data.title || item.name;
    const jobId = data.job_id || "";
    if (!jobId) {
      return { status: "done", title };
    }
    return pollUploadStatus(jobId, title);
  };

  const processQueue = async () => {
    if (running) {
      return;
    }
    if (!queue.length) {
      updateSendState();
      return;
    }
    running = true;
    updateSendState();

    while (queue.length) {
      const key = queue.shift();
      const item = uploads.get(key);
      if (!item) {
        continue;
      }
      item.status = "uploading";
      item.error = "";
      renderChips();
      try {
        const result = await uploadFile(item);
        item.status = result.status;
        item.error = result.error || "";
        item.title = result.title || item.name;
      } catch (err) {
        item.status = "failed";
        item.error = err.message || String(err);
      }
      renderChips();
      updateSendState();
    }

    running = false;
    updateSendState();
  };

  const queueFiles = (fileList) => {
    const files = Array.from(fileList || []);
    let added = 0;
    files.forEach((file) => {
      const key = fileKey(file);
      if (uploads.has(key)) {
        return;
      }
      uploads.set(key, {
        key,
        file,
        name: file.name,
        status: "queued",
        error: "",
        title: "",
      });
      queue.push(key);
      added += 1;
    });
    if (!added) {
      return;
    }
    ensureThreadId();
    setHasUploads(true);
    updateHint();
    renderChips();
    processQueue();
  };

  const escapeHtml = (value) =>
    String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  const renderMarkdown = (text) => {
    const escaped = escapeHtml(text || "");
    const lines = escaped.split(/\r?\n/);
    const rendered = lines.map((line) => {
      const stripped = line.replace(/^\s+/, "");
      let content = stripped;
      if (stripped.startsWith("###")) {
        content = `<b>${stripped.slice(3).trim()}</b>`;
      } else if (stripped.startsWith("##")) {
        content = `<b>${stripped.slice(2).trim()}</b>`;
      } else if (stripped.startsWith("#")) {
        content = `<b>${stripped.slice(1).trim()}</b>`;
      } else if (stripped.startsWith("- ")) {
        content = `• ${stripped.slice(2).trim()}`;
      } else if (stripped.startsWith("* ")) {
        content = `• ${stripped.slice(2).trim()}`;
      }
      content = content.replace(/\*\*\*(.+?)\*\*\*/g, "<b>$1</b>");
      content = content.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
      return content;
    });
    return rendered.join("<br>");
  };

  const appendMessage = (role, text) => {
    const row = document.createElement("div");
    row.className = `msg ${role}`;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = renderMarkdown(text);
    row.appendChild(bubble);
    chatList.appendChild(row);
    chatList.scrollTop = chatList.scrollHeight;
  };

  const createThreadId = () => {
    if (typeof crypto !== "undefined" && crypto.randomUUID) {
      return crypto.randomUUID().replace(/-/g, "");
    }
    return `thread-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  };

  const ensureThreadId = () => {
    if (!threadId) {
      threadId = createThreadId();
    }
    return threadId;
  };

  const sendMessage = async () => {
    const text = prompt.value.trim();
    if (!text) {
      return;
    }
    if (hasPending()) {
      uploadStatus.textContent = "文件解析中，请稍候";
      return;
    }
    const wasEmpty = !threadId;
    const currentThread = ensureThreadId();
    if (wasEmpty) {
      setMode("chat");
    }
    appendMessage("user", text);
    messages.push({ role: "user", content: text });
    prompt.value = "";
    sendBtn.disabled = true;
    updateGlobalStatus("正在回答...");

    const payload = {
      query: text,
      messages: messages.slice(-MAX_HISTORY),
      user_id: userId,
      thread_id: currentThread,
    };

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await requestJson(res);
      if (!res.ok) {
        throw new Error(data.detail || data.message || `请求失败(${res.status})`);
      }
      const answer = data.answer || "（未返回内容）";
      appendMessage("assistant", answer);
      messages.push({ role: "assistant", content: answer });
    } catch (err) {
      appendMessage("assistant", `[错误] ${err.message || String(err)}`);
    } finally {
      sendBtn.disabled = false;
      updateGlobalStatus("准备就绪");
    }
  };

  attachBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (event) => {
    queueFiles(event.target.files);
    fileInput.value = "";
  });

  clearBtn.addEventListener("click", clearFiles);
  sendBtn.addEventListener("click", sendMessage);
  prompt.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  });

  let dragCounter = 0;
  document.addEventListener("dragenter", (event) => {
    if (event.dataTransfer && event.dataTransfer.types.includes("Files")) {
      dragCounter += 1;
      app.classList.add("dragging");
      event.preventDefault();
    }
  });
  document.addEventListener("dragover", (event) => {
    if (event.dataTransfer && event.dataTransfer.types.includes("Files")) {
      event.preventDefault();
    }
  });
  document.addEventListener("dragleave", (event) => {
    if (event.dataTransfer && event.dataTransfer.types.includes("Files")) {
      dragCounter -= 1;
      if (dragCounter <= 0) {
        app.classList.remove("dragging");
      }
    }
  });
  document.addEventListener("drop", (event) => {
    if (event.dataTransfer && event.dataTransfer.files.length) {
      event.preventDefault();
      dragCounter = 0;
      app.classList.remove("dragging");
      queueFiles(event.dataTransfer.files);
    }
  });

  setMode("hero");
  setHasUploads(false);
  updateHint();
  updateSendState();
  updateGlobalStatus("准备就绪");
})();
