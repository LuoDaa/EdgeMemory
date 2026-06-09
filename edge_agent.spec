# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import collect_all

datas = [('scripts\\\\start_llama_and_server.ps1', 'scripts'), ('core\\\\src\\\\static', 'static'), ('core\\\\src', 'core\\\\src'), ('edge_agent.yaml', '.'), ('pipelines\\\\memory_dataprocess(7)', 'pipelines\\\\memory_dataprocess(7)'), ('pipelines\\\\memory_dataprocess(6)', 'pipelines\\\\memory_dataprocess(6)'), ('pipelines\\\\memory_dataprocess(4)', 'pipelines\\\\memory_dataprocess(4)'), ('tools\\\\mount_lora', 'tools\\\\mount_lora'), ('llama-b7342-bin-win-cuda-12.4-x64', 'llama-b7342-bin-win-cuda-12.4-x64'), ('TTS\\\\tts_api.py', 'TTS'), ('TTS\\\\TTS1128.MP3', 'TTS')]
binaries = []
hiddenimports = ['src.llm.local_llm', 'src.server', 'src.rag.retriever', 'task.upload', 'task.tmpclean', 'augment.llm_augment', 'utils.chat_preprocessor', 'utils.word_preprocessor', 'utils.imgs_preprocessor', 'utils.chat_inf_get', 'utils.llm_agent', 'utils.llm_agent.vlm', 'utils.llm_agent.embedding', 'utils.tools', 'utils.llm_schedule', 'fitz', 'pptx', 'docx', 'pypdf', 'openpyxl', 'xlrd', 'tifffile', 'paddleocr', 'paddle', 'pynvml', 'json_repair', 'langchain_core', 'langgraph', 'openai', 'uvicorn', 'fastapi', 'multipart', 'starlette', 'kuzu', 'lancedb', 'lancedb.pydantic', 'pyarrow', 'pandas']
hiddenimports += collect_submodules('PySide6.QtWebEngineCore')
hiddenimports += collect_submodules('PySide6.QtWebEngineWidgets')
hiddenimports += collect_submodules('PySide6.QtMultimedia')
hiddenimports += collect_submodules('PySide6.QtMultimediaWidgets')
hiddenimports += collect_submodules('src.rag')
hiddenimports += collect_submodules('src.nodes')
tmp_ret = collect_all('fitz')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pptx')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('docx')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pypdf')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('openpyxl')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('xlrd')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('tifffile')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('paddleocr')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('paddle')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pynvml')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('json_repair')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('langchain_core')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('langgraph')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('openai')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('uvicorn')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('fastapi')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('multipart')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('starlette')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('kuzu')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('lancedb')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pyarrow')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pandas')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['D:\\code\\edge_agent\\apps\\\\launcher\\\\edge_agent_main.py'],
    pathex=['D:\\code\\edge_agent', 'D:\\code\\edge_agent\\apps', 'D:\\code\\edge_agent\\core', 'D:\\code\\edge_agent\\pipelines\\\\memory_dataprocess(7)', 'D:\\code\\edge_agent\\pipelines\\\\memory_dataprocess(6)\\\\memory_dataprocess(5)', 'D:\\code\\edge_agent\\pipelines\\\\memory_dataprocess(4)'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'torchaudio', 'torchtext', 'torchdata', 'functorch', 'transformers', 'safetensors', 'bitsandbytes', 'accelerate', 'xformers', 'triton'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='edge_agent',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='edge_agent',
)
