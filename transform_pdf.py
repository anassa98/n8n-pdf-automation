#!/usr/bin/env python3
"""
PDF to Pixar/Disney Style Transformation Script
================================================
This script:
1. Downloads a PDF from Google Drive
2. Converts each page to a PNG image
3. Sends each PNG to ChatGPT (DALL-E) for Pixar/Disney style transformation
4. Uploads the transformed images back to Google Drive

Dependencies:
    pip install pdf2image Pillow openai google-api-python-client google-auth-httplib2 google-auth-oauthlib requests

System dependency:
    sudo apt-get install poppler-utils
"""

import argparse
import base64
import io
import json
import os
import sys
import time
import logging
import requests
from pathlib import Path

import pdf2image
from PIL import Image
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from openai import OpenAI

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PIXAR_PROMPT = (
    "Transform the provided image into a Pixar / Disney animated movie style "
    "illustration. The character should have large expressive eyes, smooth skin, "
    "and a friendly emotional expression suitable for a children's cartoon. "
    "Use bright vibrant colors, soft cinematic lighting, and a magical playful "
    "atmosphere. Add subtle 3D depth, smooth shading, and high-quality animated "
    "film rendering similar to Pixar or Disney animated films. The environment "
    "should feel warm, whimsical, and child-friendly, with soft textures, colorful "
    "details, and storytelling elements. Maintain the original pose and composition "
    "of the image, but stylize everything into a high-quality animated movie frame. "
    "Style: Pixar / Disney animation, cinematic lighting, 3D cartoon render, "
    "vibrant colors, child-friendly design, ultra-detailed animation frame, "
    "storytelling mood. Important thing is that in transformation text should be "
    "ignored and not be shown in output."
)

RETRY_PAUSE_SECONDS = 15 * 60  # 15 minutes
MAX_RETRIES = 10               # Safety cap on retries per page

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Google Drive helpers
# ---------------------------------------------------------------------------

def get_drive_service(credentials_path: str):
    """Build a Google Drive API service from a service account JSON key file."""
    SCOPES = ["https://www.googleapis.com/auth/drive"]
    creds = service_account.Credentials.from_service_account_file(
        credentials_path, scopes=SCOPES
    )
    return build("drive", "v3", credentials=creds)


def download_file_from_drive(service, file_id: str, dest_path: str):
    """Download a file from Google Drive by its file ID."""
    request = service.files().get_media(fileId=file_id)
    with open(dest_path, "wb") as f:
        downloader = MediaIoBaseDownload(f, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    logger.info(f"Downloaded file to {dest_path}")


def find_file_in_folder(service, folder_id: str, file_name: str) -> str | None:
    """Search for a file by name inside a specific Drive folder. Returns file ID."""
    query = (
        f"name = '{file_name}' and '{folder_id}' in parents and trashed = false"
    )
    results = (
        service.files()
        .list(q=query, fields="files(id, name)", pageSize=1)
        .execute()
    )
    files = results.get("files", [])
    if files:
        return files[0]["id"]
    return None


def upload_file_to_drive(service, local_path: str, folder_id: str, file_name: str):
    """Upload a local file to a specific Google Drive folder."""
    file_metadata = {"name": file_name, "parents": [folder_id]}
    media = MediaFileUpload(local_path, resumable=True)
    uploaded = (
        service.files()
        .create(body=file_metadata, media_body=media, fields="id")
        .execute()
    )
    logger.info(f"Uploaded {file_name} -> Drive ID: {uploaded['id']}")
    return uploaded["id"]


# ---------------------------------------------------------------------------
# PDF -> PNG extraction
# ---------------------------------------------------------------------------

def extract_pdf_pages(pdf_path: str, output_dir: str) -> list[str]:
    """Convert each page of a PDF to a PNG file. Returns list of PNG paths."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    images = pdf2image.convert_from_path(pdf_path, dpi=200, fmt="png")
    png_paths = []
    for i, img in enumerate(images, start=1):
        out_path = os.path.join(output_dir, f"page-{i}.png")
        img.save(out_path, "PNG")
        png_paths.append(out_path)
        logger.info(f"Extracted page {i} -> {out_path}")

    logger.info(f"Total pages extracted: {len(png_paths)}")
    return png_paths


# ---------------------------------------------------------------------------
# ChatGPT / DALL-E image transformation
# ---------------------------------------------------------------------------

def encode_image_to_base64(image_path: str) -> str:
    """Read an image file and return its base64-encoded string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def transform_image_with_chatgpt(client: OpenAI, image_path: str) -> str | None:
    """
    Send an image to the ChatGPT vision model with the Pixar prompt.
    Uses GPT-4o to analyze the image, then DALL-E 3 to generate the
    Pixar-style transformation.

    Returns the path to the transformed image, or None on failure.
    """
    base64_image = encode_image_to_base64(image_path)

    try:
        # Step 1: Use GPT-4o vision to describe the image content
        logger.info(f"Analyzing image: {image_path}")
        analysis_response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Describe this image in detail for the purpose of "
                                "recreating it in a Pixar/Disney animation style. "
                                "Focus on: characters, poses, expressions, clothing, "
                                "environment, lighting, and composition. Ignore any "
                                "text in the image."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=1000,
        )

        image_description = analysis_response.choices[0].message.content
        logger.info(f"Image description obtained ({len(image_description)} chars)")

        # Step 2: Use DALL-E 3 to generate the Pixar-style version
        combined_prompt = f"{PIXAR_PROMPT}\n\nImage description: {image_description}"

        logger.info("Generating Pixar-style image with DALL-E 3...")
        dalle_response = client.images.generate(
            model="dall-e-3",
            prompt=combined_prompt,
            size="1024x1024",
            quality="hd",
            n=1,
        )

        image_url = dalle_response.data[0].url
        if not image_url:
            logger.warning("DALL-E returned no image URL")
            return None

        # Step 3: Download the generated image
        transformed_path = image_path.replace(".png", "_transformed.png")
        img_response = requests.get(image_url, timeout=120)
        img_response.raise_for_status()

        with open(transformed_path, "wb") as f:
            f.write(img_response.content)

        logger.info(f"Transformed image saved: {transformed_path}")
        return transformed_path

    except Exception as e:
        logger.error(f"Transformation failed for {image_path}: {e}")
        return None


def is_valid_image(file_path: str) -> bool:
    """Check if a file is a valid image."""
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_pdf(
    pdf_name: str,
    drive_folder_id: str,
    credentials_path: str,
    source_folder_id: str | None = None,
    local_pdf_path: str | None = None,
):
    """
    Full pipeline:
    1. Download PDF from Drive (or use local copy)
    2. Extract pages as PNGs
    3. Transform each page via ChatGPT/DALL-E (with retry logic)
    4. Upload transformed images to Drive
    """
    # --- Setup ---
    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        logger.error("OPENAI_API_KEY environment variable is not set")
        sys.exit(1)

    client = OpenAI(api_key=openai_api_key)

    work_dir = os.path.join("/tmp", "pdf_transform", pdf_name.replace(".pdf", ""))
    pages_dir = os.path.join(work_dir, "pages")
    Path(work_dir).mkdir(parents=True, exist_ok=True)

    drive_service = get_drive_service(credentials_path)

    # --- Step 1: Get the PDF ---
    pdf_path = local_pdf_path
    if not pdf_path:
        pdf_path = os.path.join(work_dir, pdf_name)
        if source_folder_id:
            file_id = find_file_in_folder(drive_service, source_folder_id, pdf_name)
            if not file_id:
                logger.error(
                    f"PDF '{pdf_name}' not found in folder {source_folder_id}"
                )
                sys.exit(1)
            download_file_from_drive(drive_service, file_id, pdf_path)
        else:
            logger.error("Either --local-pdf or --source-folder-id must be provided")
            sys.exit(1)

    logger.info(f"Processing PDF: {pdf_path}")

    # --- Step 2: Extract pages ---
    png_paths = extract_pdf_pages(pdf_path, pages_dir)
    if not png_paths:
        logger.error("No pages extracted from PDF")
        sys.exit(1)

    # --- Step 3: Transform each page ---
    pdf_base_name = pdf_name.replace(".pdf", "")
    transformed_paths = []

    for i, png_path in enumerate(png_paths, start=1):
        logger.info(f"=== Processing page {i}/{len(png_paths)} ===")
        retries = 0
        transformed_path = None

        while retries < MAX_RETRIES:
            transformed_path = transform_image_with_chatgpt(client, png_path)

            if transformed_path and is_valid_image(transformed_path):
                logger.info(f"Page {i} transformed successfully")
                break
            else:
                retries += 1
                if retries >= MAX_RETRIES:
                    logger.error(
                        f"Page {i}: Max retries ({MAX_RETRIES}) exceeded. Skipping."
                    )
                    break
                logger.warning(
                    f"Page {i}: Attempt {retries} failed. "
                    f"Pausing for {RETRY_PAUSE_SECONDS // 60} minutes..."
                )
                time.sleep(RETRY_PAUSE_SECONDS)

        if transformed_path and os.path.exists(transformed_path):
            # Rename to the required naming convention
            final_name = f"{pdf_base_name}_page_{i}_transformed.png"
            final_path = os.path.join(work_dir, final_name)
            os.rename(transformed_path, final_path)
            transformed_paths.append((final_path, final_name))

    # --- Step 4: Upload transformed images to Drive ---
    logger.info(f"Uploading {len(transformed_paths)} transformed images to Drive...")
    for local_path, drive_name in transformed_paths:
        upload_file_to_drive(drive_service, local_path, drive_folder_id, drive_name)

    # --- Also upload the extracted page PNGs ---
    logger.info("Uploading extracted page PNGs to Drive...")
    for png_path in png_paths:
        page_name = os.path.basename(png_path)
        upload_file_to_drive(drive_service, png_path, drive_folder_id, page_name)

    logger.info(
        f"DONE. Processed {len(png_paths)} pages, "
        f"transformed {len(transformed_paths)} successfully."
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Transform PDF pages to Pixar/Disney style using ChatGPT"
    )
    parser.add_argument(
        "--pdf-name",
        required=True,
        help="Name of the PDF file (e.g., 'document.pdf')",
    )
    parser.add_argument(
        "--drive-folder-id",
        required=True,
        help="Google Drive folder ID where outputs will be uploaded",
    )
    parser.add_argument(
        "--credentials-path",
        required=True,
        help="Path to Google service account credentials JSON",
    )
    parser.add_argument(
        "--source-folder-id",
        default=None,
        help="Google Drive folder ID of the 'ABC' folder containing the PDF",
    )
    parser.add_argument(
        "--local-pdf",
        default=None,
        help="Path to a local PDF file (skips Drive download)",
    )

    args = parser.parse_args()

    process_pdf(
        pdf_name=args.pdf_name,
        drive_folder_id=args.drive_folder_id,
        credentials_path=args.credentials_path,
        source_folder_id=args.source_folder_id,
        local_pdf_path=args.local_pdf,
    )


if __name__ == "__main__":
    main()
