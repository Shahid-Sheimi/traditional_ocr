"""
Microsoft OCR Engine (Azure Computer Vision) - Uses preprocessing from Task 1.1
"""
import cv2
import os
import time
from typing import List, Dict, Tuple

import requests

from section1_ocr.task_1_1_preprocessing.preprocessing import preprocess_image


# Azure Computer Vision configuration
AZURE_ENDPOINT = os.getenv("AZURE_COMPUTER_VISION_ENDPOINT", "")
AZURE_API_KEY = os.getenv("AZURE_COMPUTER_VISION_KEY", "")
AZURE_OCR_URL_SUFFIX = "/vision/v3.2/read/analyze"


def _get_azure_ocr_url():
    """Construct the full Azure OCR URL."""
    if not AZURE_ENDPOINT:
        raise ValueError(
            "AZURE_COMPUTER_VISION_ENDPOINT environment variable not set. "
            "Set it to your Azure Computer Vision endpoint, e.g., "
            "https://<resource-name>.cognitiveservices.azure.com"
        )
    # Remove trailing slash
    endpoint = AZURE_ENDPOINT.rstrip('/')
    return endpoint + AZURE_OCR_URL_SUFFIX


def extract_text_and_sentences(
    image_path: str,
    confidence_threshold: float = 0.5,
    remove_metadata: bool = True,
    poll_interval: float = 1.0,
    timeout: float = 30.0
) -> Tuple[str, List[str], List[Dict]]:
    """
    Extract text using Azure Computer Vision OCR with preprocessing.
    
    Args:
        image_path: Path to input image
        confidence_threshold: Minimum confidence for word detection (0-1)
        remove_metadata: If True, filter out page metadata
        poll_interval: Seconds to wait between polling for results
        timeout: Maximum seconds to wait for OCR operation
        
    Returns:
        Tuple of (raw_text, sentences, low_confidence_regions)
        
    Raises:
        ValueError: If Azure credentials not configured
        RuntimeError: If OCR operation fails or times out
    """
    # Validate Azure configuration
    if not AZURE_API_KEY:
        raise ValueError(
            "AZURE_COMPUTER_VISION_KEY environment variable not set. "
            "Set it to your Azure Computer Vision API key."
        )
    
    ocr_url = _get_azure_ocr_url()
    headers = {
        'Ocp-Apim-Subscription-Key': AZURE_API_KEY,
        'Content-Type': 'application/octet-stream'
    }
    
    # Preprocess image using Task 1.1 pipeline
    processed = preprocess_image(image_path)
    
    # Encode image to bytes
    _, img_encoded = cv2.imencode('.png', processed)
    image_bytes = img_encoded.tobytes()
    
    # Submit OCR request
    response = requests.post(
        ocr_url,
        headers=headers,
        data=image_bytes,
        params={'language': 'en', 'model-version': 'latest'}
    )
    
    if response.status_code != 202:
        raise RuntimeError(
            f"Azure OCR request failed: {response.status_code} - {response.text}"
        )
    
    # Get operation URL from response headers
    operation_url = response.headers.get('Operation-Location')
    if not operation_url:
        raise RuntimeError("No Operation-Location header in Azure response")
    
    # Poll for results
    start_time = time.time()
    result = None
    
    while time.time() - start_time < timeout:
        result_response = requests.get(
            operation_url,
            headers={'Ocp-Apim-Subscription-Key': AZURE_API_KEY}
        )
        
        if result_response.status_code != 200:
            raise RuntimeError(
                f"Failed to get OCR result: {result_response.status_code} - {result_response.text}"
            )
        
        result_data = result_response.json()
        status = result_data.get('status')
        
        if status == 'succeeded':
            result = result_data
            break
        elif status == 'failed':
            error_msg = result_data.get('analyzeResult', {}).get('error', {}).get('message', 'Unknown error')
            raise RuntimeError(f"Azure OCR failed: {error_msg}")
        
        # Still running - wait
        time.sleep(poll_interval)
    
    if result is None:
        raise RuntimeError(f"Azure OCR timed out after {timeout} seconds")
    
    # Parse results
    return _parse_azure_result(result, confidence_threshold, remove_metadata)


def _parse_azure_result(
    result: dict,
    confidence_threshold: float,
    remove_metadata: bool
) -> Tuple[str, List[str], List[Dict]]:
    """
    Parse Azure Computer Vision Read API response.
    
    Args:
        result: Azure response JSON
        confidence_threshold: Minimum confidence threshold
        remove_metadata: Whether to filter metadata
        
    Returns:
        Tuple of (raw_text, sentences, low_confidence_regions)
    """
    lines = []
    low_conf = []
    
    analyze_result = result.get('analyzeResult', {})
    read_results = analyze_result.get('readResults', [])
    
    for page in read_results:
        for line in page.get('lines', []):
            line_text = line.get('text', '')
            lines.append(line_text)
            
            # Check words for low confidence
            for word in line.get('words', []):
                word_confidence = word.get('confidence', 1.0)
                if word_confidence < confidence_threshold:
                    # Get bounding box (list of 4 points)
                    bounding_box = word.get('boundingBox', [])
                    geometry = {}
                    if len(bounding_box) >= 4:
                        x_coords = [bounding_box[i] for i in range(0, len(bounding_box), 2)]
                        y_coords = [bounding_box[i+1] for i in range(0, len(bounding_box), 2)]
                        geometry = {
                            "x1": float(min(x_coords)),
                            "y1": float(min(y_coords)),
                            "x2": float(max(x_coords)),
                            "y2": float(max(y_coords))
                        }
                    
                    low_conf.append({
                        "text": word.get('text', ''),
                        "confidence": float(word_confidence),
                        "geometry": geometry
                    })
    
    raw_text = " ".join(lines)
    raw_text = _clean_text(raw_text)
    
    sentences = _segment_into_sentences(raw_text)
    
    if remove_metadata:
        sentences = [s for s in sentences if not _is_likely_metadata(s)]
    
    return raw_text, sentences, low_conf


def _clean_text(text: str) -> str:
    """Basic text cleaning."""
    import re
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^A-Za-z0-9.,!?\'"()\-\s]', ' ', text)
    return text.strip()


def _segment_into_sentences(text: str) -> List[str]:
    """Segment text into sentences."""
    import re
    text = re.sub(r'\s+([.,!?])', r'\1', text)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if len(s.strip()) > 2]


def _is_likely_metadata(text: str) -> bool:
    """Check if text is likely page metadata."""
    import re
    patterns = [
        r'^\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}',
        r'^page\s*\d+',
        r'^\d{4}[\/\-]\d{2}[\/\-]\d{2}',
        r'^title',
        r'^date'
    ]
    t = text.lower().strip()
    return any(re.search(p, t) for p in patterns)


def extract_text_simple(image_path: str) -> str:
    """Simple extraction returning only text."""
    text, _, _ = extract_text_and_sentences(image_path)
    return text