"""LLM fallback for low-confidence OCR."""
import openai

def llm_fallback(image) -> str:
    response = openai.ChatCompletion.create(
        model="gpt-4-vision-preview",
        messages=[{"role": "user", "content": "Extract text from this image", "image": image}]
    )
    return response.choices[0].message.content