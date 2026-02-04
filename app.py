import os
import uuid

from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import asyncio

from openai import AsyncOpenAI
from runware import Runware, IImageInference

# app = Flask(__name__)
app = Flask(
    __name__,
    static_url_path="/media",
    static_folder="static"
)

CORS(app)

RUNWARE_API_KEY = os.getenv("RUNWARE_API_KEY")
RUNWARE_URL = "https://api.runware.ai/v1/images/generations"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")



@app.route("/api/generate_slides", methods=["POST"])
async def generate_slides():
    data = request.get_json()

    topic = data["topic"]
    slide_count = int(data["slide_count"])
    language = data["language"]
    extra = data["extra"]
    grade = data["grade"]
    #
    # slides = []
    #
    # for i in range(slide_count):
    #     # image_prompt = f"""
    #     # Educational illustration for school grade {data['grade']}.
    #     # Topic: {topic}.
    #     # Extra Info: {extra}.
    #     # Language: {language}
    #     # """
    #
    #     img_url = await generate_image(image_prompt)
    #
    #     slides.append({
    #         "id": str(uuid.uuid4()),
    #         "title": f"Слайд {i + 1}",
    #         "img": img_url,
    #         "audio": "https://download.samplelib.com/mp3/sample-6s.mp3",
    #         "text": ""
    #     })
    #
    # return jsonify({"slides": slides})

    tasks = [
        generate_slide(topic, grade, language, extra, i)
        for i in range(slide_count)
    ]

    slides = await asyncio.gather(*tasks)

    return jsonify({"slides": slides})


# async def generate_image(prompt: str) -> str:
#     runware = Runware(api_key=RUNWARE_API_KEY)
#     await runware.connect()
#     request = IImageInference(
#         positivePrompt=prompt,
#         model="runware:101@1",
#         width=1024,
#         height=1024,
#         steps=30,
#         seed=None
#     )
#     images = await runware.imageInference(requestImage=request)
#
#     return images[0].imageURL

async def generate_image(topic, grade, language, extra, slide_number) -> str:
    runware = Runware(api_key=RUNWARE_API_KEY)
    await runware.connect()
    image_prompt = f"""
            Educational illustration for school grade {grade}.
            Topic: {topic}.
            Slide number: {slide_number}.
            Extra Info: {extra}.
            """
    request = IImageInference(
        positivePrompt=image_prompt,
        model="runware:101@1",
        width=1024,
        height=1024,
        steps=30,
        seed=None
    )
    images = await runware.imageInference(requestImage=request)

    return images[0].imageURL


async def generate_slide_text(topic, grade, language, extra, slide_number):
    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    response = await openai_client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "Ты опытный школьный преподаватель."},
            {"role": "user", "content": translate_and_get_prompt(topic, grade, language, extra, slide_number)}
        ],
        temperature=0.6
    )

    return response.choices[0].message.content.strip()


async def generate_audio(text, slide_id):
    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
    os.makedirs("static/audio", exist_ok=True)
    audio_path = f"static/audio/{slide_id}.mp3"

    response = await openai_client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice="alloy",
        input=text
    )

    with open(audio_path, "wb") as f:
        f.write(response.read())

    return f"http://127.0.0.1:5000/media/audio/{slide_id}.mp3"
    # return f"/static/audio/{slide_id}.mp3"


async def generate_slide(topic, grade, language, extra, slide_number):
    slide_id = str(uuid.uuid4())

    text = await generate_slide_text(topic, grade, language, extra, slide_number)
    image_task = generate_image(topic, grade, language, extra, slide_number)
    audio_task = generate_audio(text, slide_id)

    img_url, audio_url = await asyncio.gather(image_task, audio_task)

    return {
        "id": slide_id,
        "title": f"Слайд {slide_number}",
        "text": text,
        "img": img_url,
        "audio": audio_url
    }


def translate_and_get_prompt(topic, grade, language, extra, slide_number):
    if language == "Русский":
        prompt = f"""
                Ты школьный учитель.
                Предмет: {topic}
                Класс: {grade}
                Язык: Русский

                Напиши текст для слайда №{slide_number}.
                2–3 абзаца, понятно школьнику.
                Без списков и markdown.

                Дополнительно:
                {extra}
                """
    elif language == "Казахский":
        prompt = f"""
                Сіз мектеп мұғалімісіз.
                Пән: {topic}
                Сынып: {grade}
                Тіл: Қазақ
                
                Слайд №{slide_number} үшін мәтін жазыңыз.
                2-3 абзац, мектеп оқушысына түсінікті.
                Тізімдер немесе шектеулер жоқ.
                
                Қосымша:
                {extra}
                """
    else:
        prompt = f"""
                You are a school teacher.
                Subject: {topic}
                Class: {grade}
                Language: English
                
                Write the text for slide #{slide_number}.
                2-3 paragraphs, understandable to a schoolchild.
                No lists or markdown.
                
                Additional:
                {extra}
                """
    return prompt


if __name__ == "__main__":
    app.run(debug=True)
