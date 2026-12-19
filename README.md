# MediScan AI

A premium dark-themed medicine image analysis prototype.

## Features
- YOLO general object detection
- EasyOCR text extraction
- Image annotation
- Scan history during the session
- Downloadable scan reports

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Model
Place the trained model at weights/best.pt.

## Limitations
The detector uses a single general class. OCR does not verify
medicine identity, authenticity, ingredients or safety.
