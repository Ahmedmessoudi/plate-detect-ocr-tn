import os

from gradio_app import CSS, THEME, build

if __name__ == "__main__":
    build().queue().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        show_error=True,
        theme=THEME,
        css=CSS,
    )
