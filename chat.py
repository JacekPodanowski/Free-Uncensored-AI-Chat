import os
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
import gradio as gr

# Download section
# create a huggingface account and login
# or
# manually download the model from :
# https://huggingface.co/TheBloke/WizardCoder-Python-7B-V1.0-GGUF

# PS: type something after sending a message to fix ui

model_repo_id = "TheBloke/WizardCoder-Python-7B-V1.0-GGUF"
model_filename = "wizardcoder-python-7b-v1.0.Q4_K_M.gguf"
model_path = model_filename
MAX_HISTORY = 5

print("=" * 60)
print(f"WizardCoder Uncensored - Web UI")
print("=" * 60)

if not os.path.exists(model_path):
    print(f"\nModel file not found. Downloading '{model_filename}'...")
    try:
        hf_hub_download(repo_id=model_repo_id, filename=model_filename, local_dir='.')
        print("✓ Download complete!")
    except Exception as e:
        print(f"An error occurred during download: {e}")
        exit()
else:
    print(f"\n✓ Model '{model_filename}' already exists locally.")

print("\nLoading model... (this may take a moment)")

try:
    llm = Llama(model_path=model_path, n_ctx=4096, n_gpu_layers=-1, verbose=False)
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"An error occurred while loading the model: {e}")
    exit()

# --- 2. CHAT LOGIC ---
SYSTEM_PROMPT = """You are an elite hacker-turned-mentor.
You know your shit inside out - vulnerabilities, exploits, secure code, the whole deal.
You're here to teach, but you keep it real and skip the corporate bull shit.
Drop knowledge bombs with working code examples. No hand-holding, just raw technical truth."""


# --- 3. FINAL ROBUST UI---
custom_css = """
/* Make Gradio's root element and the body fill the viewport */
html, body, body > gradio-app {
    height: 100%;
    margin: 0;
    padding: 0;
    overflow: hidden; /* Prevent the main browser scrollbar */
}
/* Main container for the chat UI */
#chat-container {
    display: flex;
    flex-direction: column;
    height: 96vh; /* <-- KEY FIX: Set height directly to 96% of viewport height */
}
/* The chatbot window will grow to fill available space */
#chatbot {
    flex-grow: 1;
    overflow-y: auto; /* The chat history will scroll, not the page */
    min-height: 0; /* Ensures flex-grow works correctly in all browsers */
}
/* Ensure long lines of text/code wrap correctly */
.bubble-content {
    white-space: pre-wrap !important;
    word-wrap: break-word !important;
}
"""

with gr.Blocks(theme="soft", css=custom_css) as demo:
    # Use a single Column layout with a specific ID for CSS targeting
    with gr.Column(elem_id="chat-container"):
        chatbot = gr.Chatbot(label="WizardCoder", elem_id="chatbot", type='messages')
        
        # All controls are in a single, compact row at the bottom
        with gr.Row():
            msg_textbox = gr.Textbox(
                placeholder="Type your message here...",
                scale=8,
                lines=1,
                container=False,
            )
            send_button = gr.Button("Send", scale=1, variant="primary")
            clear_button = gr.ClearButton(value="Clear Chat", components=[msg_textbox, chatbot], scale=1)

    # The core function that powers the chat, now adapted for the 'messages' format
    def respond(user_input, history):
        # 1. Build the prompt using the existing history
        prompt_for_model = f"{SYSTEM_PROMPT}\n\n"
        for message in history[-MAX_HISTORY*2:]:
            if message["role"] == "user":
                prompt_for_model += f"### Instruction:\n{message['content']}\n\n"
            elif message["role"] == "assistant":
                prompt_for_model += f"### Response:\n{message['content']}\n\n"
        prompt_for_model += f"### Instruction:\n{user_input}\n\n### Response:"

        # 2. Append the new user message and a "Thinking..." placeholder to the chat for display
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": "Thinking..."})
        yield history

        # 3. Stream the model's response
        output = llm(
            prompt_for_model, max_tokens=2000, stop=["### Instruction:"],
            temperature=1, top_p=0.95, top_k=32, repeat_penalty=1.1,
            echo=False, stream=True
        )

        # 4. Update the "Thinking..." placeholder with the actual response
        partial_response = ""
        for chunk in output:
            token = chunk['choices'][0]['text']
            partial_response += token
            history[-1]["content"] = partial_response # Update the 'content' of the last message
            yield history

    # --- Event Handlers (Updated to reset input box lines) ---
    def submit_message(user_input, history):
        # This will now correctly return two separate updates.
        # 1. An update for the textbox to clear it and reset its lines.
        # 2. The initial history state (which will be immediately updated by the respond generator).
        yield gr.update(value="", lines=1), history
        
        # Now, stream the chatbot's response. Each yield from `respond` will update the `chatbot` component.
        for h in respond(user_input, history):
            # We yield None for the textbox so it isn't changed during streaming.
            yield None, h

    # The event handlers need to have both components listed as outputs
    # to handle the clearing and the streaming correctly.
    msg_textbox.submit(submit_message, [msg_textbox, chatbot], [msg_textbox, chatbot], queue=True)
    send_button.click(submit_message, [msg_textbox, chatbot], [msg_textbox, chatbot], queue=True)


# Launch the app
demo.queue().launch(debug=True, inbrowser=True)