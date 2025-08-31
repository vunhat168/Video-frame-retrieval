from qdrant_client import QdrantClient
import streamlit as st
import clip
import torch
import numpy as np
import pandas as pd
import os
from PIL import Image, ImageDraw, ImageFont
from translate import Translator
from deep_translator import GoogleTranslator
from qdrant_client.http import models
from dotenv import load_dotenv
st.title("SEARCH")

load_dotenv()
QDRANT_DB_URL = os.getenv("QDRANT_DB_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

if 'text_record' not in st.session_state:
    st.session_state.text_record = None
if 'show_nearest_frames' not in st.session_state:
    st.session_state.show_nearest_frames = False
if 'client' not in st.session_state:
    st.session_state.client = QdrantClient(
        url=QDRANT_DB_URL,
        api_key=QDRANT_API_KEY,
        timeout=1000
    )
if 'device' not in st.session_state or 'model' not in st.session_state:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = clip.load("ViT-L/14", device=device)
    st.session_state.device = device
    st.session_state.model = model

def set_text_record(new_record):
    translator = Translator(from_lang='vi', to_lang='en')
    translated = translator.translate(new_record)
    # translated = GoogleTranslator(source='vi', target='en').translate(new_record)
    return translated

def get_image_from_text(text):
    client = st.session_state.client
    device = st.session_state.device
    model = st.session_state.model

    text_input = clip.tokenize([text]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(text_input)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        text_features = np.squeeze(text_features)

    return client.search(
        collection_name=COLLECTION_NAME,
        query_vector=text_features,
        limit=150,
        query_filter=models.Filter(
            must_not=[
                models.FieldCondition(
                    key="Video",
                    match=models.MatchText(text="L24")
                )
            ]
        )
    )

def display_image_with_text(image_path, name_vid, frame_idx):
    if os.path.exists(image_path):
        # Load the image and prepare text
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)

        # Define font size and load font
        font_size = max(15, image.width // 20)
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except IOError:
            font = ImageFont.load_default()  # Use default font if custom font is not available

        # Define text and its bounding box
        text = f"Video: {name_vid}, Frame: {frame_idx}"
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        text_position = (image.width // 2 - text_width // 2, image.height - text_height - 10)

        # Create an image for text
        text_image = Image.new("RGB", (image.width, text_height + 30), (0, 0, 0))
        draw_text = ImageDraw.Draw(text_image)
        draw_text.text((image.width // 2 - text_width // 2, 10), text, fill=(255, 255, 255), font=font)

        # Combine the original image with text image
        combined = Image.new("RGB", (image.width, image.height + text_image.height))
        combined.paste(image, (0, 0))
        combined.paste(text_image, (0, image.height))

        st.image(combined, use_column_width=True)
    else:
        st.write(f"Không tìm thấy ảnh: {image_path}")

def get_n_nearest_frame(record_id, n=10):
    start = record_id - n if record_id - n > 0 else 0
    end = record_id + n if record_id + n < 201246 else 201246

    client = st.session_state.client

    return client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=range(start, end),
    )

text_input = st.text_input('Nhập câu truy vấn')

button_placeholder = st.empty()

if text_input:
    text_input = set_text_record(text_input)
    if not st.session_state.show_nearest_frames:
        records = get_image_from_text(text_input)
        answer_images = []

        col = st.columns(3)
        for idx, record in enumerate(records):
            image_path = record.payload['Image_path']
            name_vid = record.payload['Video']
            frame_idx = record.payload['frame_idx']
            
            if len(answer_images) < 100:
                answer_images.append([name_vid, frame_idx])
            with col[idx % 3]:
                display_image_with_text(image_path, name_vid, frame_idx)
                if st.button(label='Find nearest frame', key=idx):
                    st.session_state.selected_id = record.id
                    st.session_state.show_nearest_frames = True
                    st.rerun()

        if answer_images:
            with button_placeholder.container(): 
                combined_input = st.text_input('Nhập thông tin bổ sung (tùy chọn) và tên file CSV (cách nhau bởi dấu phẩy)', value='')
                    # Kiểm tra nếu người dùng đã nhập gì đó
                if combined_input:
                    # Tách thông tin bổ sung và tên file CSV
                    parts = combined_input.split(',', 1)  # Tách chuỗi dựa trên dấu phẩy

                    if len(parts) == 2:
                        # Trường hợp có cả thông tin bổ sung và tên file CSV
                        additional_info = parts[0].strip()  # Thông tin bổ sung
                        csv_filename = parts[1].strip()  # Tên file CSV
                    else:
                        # Trường hợp chỉ có tên file CSV, không có thông tin bổ sung
                        additional_info = ''
                        csv_filename = parts[0].strip()  # Tên file CSV

                    # Nếu không có tên file CSV, dùng mặc định
                    if not csv_filename:
                        csv_filename = 'image_search_results.csv'

                    # Cập nhật các hàng với thông tin bổ sung nếu có
                    if additional_info:
                        answer_images = [row + [additional_info] for row in answer_images]
                        df = pd.DataFrame(answer_images, columns=["Name_Vid", "Frame_Idx", "Additional_Info"])
                    else:
                        df = pd.DataFrame(answer_images, columns=["Name_Vid", "Frame_Idx"])

                    # Chuyển đổi DataFrame thành định dạng CSV
                    csv = df.to_csv(index=False, header=False)

                    # Cho phép người dùng tải xuống file CSV
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=csv_filename if csv_filename.endswith('.csv') else f"{csv_filename}.csv",
                        mime="text/csv"
                    )

    if st.session_state.show_nearest_frames:
        selected_id = st.session_state.selected_id
        records = get_n_nearest_frame(selected_id)

        st.title(f"Nearest frames to frame:")
        client = st.session_state.client
        selected_frame = client.retrieve(
            collection_name=COLLECTION_NAME,
            ids=[selected_id]
        )[0]
        display_image_with_text(selected_frame.payload['Image_path'], selected_frame.payload['Video'], selected_frame.payload['frame_idx'])
        if st.button(label='Quay lại'):
            st.session_state.show_nearest_frames = False
            st.rerun()
        st.divider()

        col= st.columns(3)
        for idx, record in enumerate(records):
            image_path = record.payload['Image_path']
            name_vid = record.payload['Video']
            frame_idx = record.payload['frame_idx']

            with col[idx % 3]:
                display_image_with_text(image_path, name_vid, frame_idx)