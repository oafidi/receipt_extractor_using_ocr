import json
import cv2
import easyocr
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from openai import OpenAI
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

app = FastAPI(title="Extracteur de Reçus API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

reader = easyocr.Reader(['en'], gpu=True)
client = OpenAI()
MODEL = "gpt-4o-mini"

def prompt_gpt(prompt: str):
    return client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
    ).choices[0].message.content

@app.post("/extract-receipt")
async def extract_receipt(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Veuillez envoyer une image.")
    
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Impossible de lire l'image.")

        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        result = reader.readtext(img_gray, detail=0)
        total_string = " ".join(result).replace("\n", " ")

        if not total_string.strip():
            raise HTTPException(status_code=400, detail="Aucun texte détecté sur l'image.")

        # --- NOUVEAU PROMPT ---
        prompt = f"""Given a string of text from an OCR of a receipt. Extract the shopping cart items and the overall total amount of the receipt. Return them in a valid JSON format. 

            The JSON must be an object with two keys:
            1. "items": an array of objects, where each object has the following keys:
                - "item": the description or name of the item
                - "quantity": the quantity purchased (as an integer)
                - "unit_price": the price per unit (as a float)
                - "total_price": the total price for that item (as a float)
            2. "receipt_total": the overall total amount to pay extracted from the receipt (as a float).

            Do not include any introductory or concluding text. Do not wrap the response in markdown code blocks. Return ONLY the raw JSON.

            The string is: {total_string}"""

        response_text = prompt_gpt(prompt)
        json_data = json.loads(response_text)
        
        return json_data

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="L'IA n'a pas renvoyé un JSON valide.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))