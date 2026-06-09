# win_agent.py  (在 Windows 上运行)
import base64, io, os, time
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
import pyautogui
import mss
from PIL import Image

TOKEN = os.environ.get("WIN_AGENT_TOKEN", "change-me")

app = FastAPI()

def auth(x_token: str | None):
    if TOKEN and x_token != TOKEN:
        raise HTTPException(status_code=401, detail="bad token")

class ClickReq(BaseModel):
    x: int
    y: int
    button: str = "left"
    clicks: int = 1
    interval: float = 0.05

class TypeReq(BaseModel):
    text: str
    interval: float = 0.02

class HotkeyReq(BaseModel):
    keys: list[str]

class LaunchReq(BaseModel):
    cmd: str

@app.get("/health")
def health(x_token: str | None = Header(default=None)):
    auth(x_token)
    return {"ok": True, "ts": time.time()}

@app.post("/screenshot")
def screenshot(x_token: str | None = Header(default=None)):
    auth(x_token)
    with mss.mss() as sct:
        mon = sct.monitors[1]  # 主屏
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.rgb)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {"png_base64": b64, "width": raw.size[0], "height": raw.size[1]}

@app.post("/click")
def click(req: ClickReq, x_token: str | None = Header(default=None)):
    auth(x_token)
    pyautogui.click(x=req.x, y=req.y, button=req.button, clicks=req.clicks, interval=req.interval)
    return {"ok": True}

@app.post("/type")
def type_text(req: TypeReq, x_token: str | None = Header(default=None)):
    auth(x_token)
    pyautogui.write(req.text, interval=req.interval)
    return {"ok": True}

@app.post("/hotkey")
def hotkey(req: HotkeyReq, x_token: str | None = Header(default=None)):
    auth(x_token)
    pyautogui.hotkey(*req.keys)
    return {"ok": True}

@app.post("/launch")
def launch(req: LaunchReq, x_token: str | None = Header(default=None)):
    auth(x_token)
    os.system(f'start "" {req.cmd}')
    return {"ok": True}
  