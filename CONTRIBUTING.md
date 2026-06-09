# Contributing to EdgeMemory

We welcome community contributions! Please follow these guidelines.

## Reporting Issues

1. Search existing issues before creating a new one.
2. Include reproduction steps, log output, and environment details (OS, Python version, GPU/CPU info).
3. For model-related issues, specify model name, quantization level, and LoRA version if applicable.

## Submitting Pull Requests

1. **Structure**: New modules go under `core/src/` in the appropriate sub-package. Utility scripts go in `tools/`.
2. **Documentation**: All public functions/classes should include docstrings. Key business logic should have inline comments.
3. **Code Style**: Follow PEP 8. Use UTF-8 encoding.
4. **Dependencies**: Update `requirements.txt` when adding new packages.
5. **Models**: Do NOT commit model files (.gguf, .bin, .safetensors). Provide download links in documentation.
6. **Tests**: Run existing smoke tests before submitting; add tests for new functionality when possible.

## PR Checklist

1. Brief description of changes and motivation
2. How to verify: steps, sample input/output, any model requirements
3. Changes to core modules (rag, memory, vector_store) require verification that retrieval and memory write flows still work correctly

## Community Guidelines

- Be respectful and constructive in discussions.
- Default ports: LLM=8080, Embedding=8081. Keep watchdog scripts updated.
- If adding new features, include usage documentation (CLI commands, API examples).

For quick questions, open a Discussion or Issue. We're excited to see what you build with EdgeMemory!
