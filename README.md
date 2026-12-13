# Local AI Chat

A private AI chat that runs fully on your PC. No account, no cloud, nothing leaves your machine.

```
pip install llama-cpp-python gradio huggingface_hub
python chat.py
```

The first run downloads the model (WizardCoder Python 7B, GGUF, about 4 GB), then the chat opens in your browser.
It uses your GPU when llama.cpp is built with GPU support.
