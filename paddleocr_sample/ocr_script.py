from paddleocr import PaddleOCR, draw_ocr
import cv2
import os

def run_ocr(image_path):
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Initialize PaddleOCR
    logger.info("Initializing PaddleOCR...")
    # use_angle_cls=True enables orientation classification
    # lang='en' for English
    ocr = PaddleOCR(use_angle_cls=True, lang='en') 
    
    # Run OCR on the image
    result = ocr.ocr(image_path, cls=True)
    
    # Print results
    for idx in range(len(result)):
        res = result[idx]
        for line in res:
            print(f"Detected Text: {line[1][0]}, Confidence: {line[1][1]}")

if __name__ == "__main__":
    # Placeholder for image path
    image_path = "sample_image.jpg"
    if os.path.exists(image_path):
        run_ocr(image_path)
    else:
        print(f"Please provide a valid image at {image_path}")
