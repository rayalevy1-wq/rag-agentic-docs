import gradio as gr
from workflow import RagWorkflow

flow = RagWorkflow(timeout=60)


async def answer(message, history):
    result = await flow.run(question=message)
    text = result["answer"]
    if result["sources"]:
        text += f"\n\n📄 מקורות: {', '.join(result['sources'])}"
    return text


demo = gr.ChatInterface(fn=answer, title="שאלות על קבצי ה-md")
demo.launch()