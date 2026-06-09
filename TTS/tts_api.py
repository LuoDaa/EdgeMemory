import requests
from pathlib import Path


class TTSClient:
    def __init__(
        self,
        voice_file: str,
        token: str = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ6aXBvbmUiLCJleHAiOjE3NzEwNTY2NzZ9.-0rFFPAZx04X16lu3xG4xLBE_WBGj5WNxeNMT8ljK0Q',
        base_url: str = "http://localhost:9865",
        timeout: int = 60,
    ):
        self.url = f"{base_url}/tts/create-sync"
        self.params = {"response_type": "file"}
        self.timeout = timeout

        self.headers = {
            "Authorization": f"Bearer {token}"
        }

        voice_path = Path(voice_file)
        if not voice_path.exists():
            raise FileNotFoundError(f"音频文件不存在: {voice_file}")

        # 文件只在 init 时准备好
        self.voice_file = {
            "voice_file": (
                voice_path.name,
                open(voice_path, "rb"),
                "audio/mpeg",
            )
        }

    def synthesize(self, text: str) -> bytes:
        if not text or not text.strip():
            raise ValueError("text 不能为空")

        data = {
            "text": text
        }

        response = requests.post(
            self.url,
            params=self.params,
            headers=self.headers,
            files=self.voice_file,
            data=data,
            timeout=self.timeout,
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"TTS 请求失败 [{response.status_code}]: {response.text}"
            )

        return response.content

    def close(self):
        """关闭文件句柄（很重要）"""
        file_obj = self.voice_file["voice_file"][1]
        if not file_obj.closed:
            file_obj.close()



tts = TTSClient(
    voice_file="TTS1128.MP3",
)

audio_bytes = tts.synthesize(
    "二零二五年就要结束了，来回顾一下今年的热点吧"
)

with open("tts_output2.wav", "wb") as f:
    f.write(audio_bytes)

tts.close()
