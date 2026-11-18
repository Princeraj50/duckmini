import gradio as gr
from fastapi import FastAPI

from backend.main import app as fastapi_app

with gr.Blocks() as demo:
    gr.Markdown("# Duckmini Robotics")
    gr.Markdown(
        "Duckmini: direct movement commands bring a two-legged humanoid to life inside "
        "a virtual MuJoCo room. Gemini and webcam vision are optional."
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/")