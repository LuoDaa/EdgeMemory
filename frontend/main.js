const chatContainer = document.getElementById("chat-container");
const userInput = document.getElementById("user-input");
const userIdInput = document.getElementById("user-id");
const sendBtn = document.getElementById("send-btn");
const clearBtn = document.getElementById("clear-btn");
const debugOutput = document.getElementById("debug-output");

const API_BASE = ""; // 同源，留空即可

function appendMessage(role, text) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";
  bubble.innerText = text;

  wrapper.appendChild(bubble);
  chatContainer.appendChild(wrapper);
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

async function sendMessage() {
  const text = userInput.value.trim();
  if (!text) return;

  const userId = userIdInput.value.trim() || "??";

  appendMessage("user", text);
  userInput.value = "";
  userInput.focus();

  // 显示一个简单的“思考中”
  const loadingId = `loading-${Date.now()}`;
  const loadingWrapper = document.createElement("div");
  loadingWrapper.className = "msg-row assistant";
  loadingWrapper.id = loadingId;
  const loadingBubble = document.createElement("div");
  loadingBubble.className = "msg-bubble loading";
  loadingBubble.innerText = "正在思考...";
  loadingWrapper.appendChild(loadingBubble);
  chatContainer.appendChild(loadingWrapper);
  chatContainer.scrollTop = chatContainer.scrollHeight;

  try {
    const resp = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: userId, message: text }),
    });

    if (!resp.ok) {
      const err = await resp.text();
      throw new Error(err || `HTTP ${resp.status}`);
    }

    const data = await resp.json();

    // 删除 loading
    const node = document.getElementById(loadingId);
    if (node) node.remove();

    appendMessage("assistant", data.reply);

    // 调试信息展示
    debugOutput.textContent = JSON.stringify(data.debug, null, 2);
  } catch (err) {
    const node = document.getElementById(loadingId);
    if (node) node.remove();
    appendMessage("assistant", `出错了：${err.message}`);
  }
}

sendBtn.addEventListener("click", sendMessage);

userInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

clearBtn.addEventListener("click", () => {
  chatContainer.innerHTML = "";
  debugOutput.textContent = "";
});
