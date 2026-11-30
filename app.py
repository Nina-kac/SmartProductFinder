# SMART PRODUCT FINDER - YOLOv11 + Roboflow + Streamlit

import os  # นำเข้า os เพื่ออ่านค่าตัวแปรสภาพแวดล้อม เช่น API Key โดยไม่ต้องเขียนรหัสลับไว้ในไฟล์
import hashlib  # นำเข้า hashlib เพื่อคำนวณค่าแฮช ใช้แยกแยะภาพที่อัปโหลดแต่ละภาพ
import tempfile  # นำเข้า tempfile เพื่อสร้างไฟล์ภาพชั่วคราวก่อนส่งไฟล์ไปยัง Roboflow
from pathlib import Path  # นำเข้า Path เพื่อจัดการเส้นทางไฟล์และดึงนามสกุลไฟล์จากชื่อไฟล์
from textwrap import dedent  # นำเข้า dedent เพื่อตัดช่องว่างนำหน้าข้อความ HTML ให้จัดรูปแบบได้ถูกต้อง
from collections import Counter  # นำเข้า Counter เพื่อสรุปจำนวนวัตถุที่ตรวจพบแยกตามแบรนด์
from io import BytesIO  # นำเข้า BytesIO เพื่อเปิดภาพจากข้อมูล bytes ในหน่วยความจำโดยไม่ต้องสร้างไฟล์ก่อน

import streamlit as st  # นำเข้า Streamlit และตั้งชื่อย่อ st เพื่อใช้สร้างหน้าเว็บและองค์ประกอบ UI
from PIL import Image, ImageDraw, ImageFont, ImageOps  # นำเข้าเครื่องมือ Pillow สำหรับเปิดภาพ วาดกรอบ วาดข้อความ และปรับทิศภาพ
from inference_sdk import InferenceHTTPClient, InferenceConfiguration  # นำเข้า Client และ Configuration จาก Roboflow Inference SDK เพื่อเรียกใช้งาน Workflow


# 1) ตั้งค่าหน้าเว็บ ต้องอยู่ก่อนคำสั่ง Streamlit อื่น
st.set_page_config(  # เรียกการตั้งค่าหน้าเว็บของ Streamlit
    page_title="Smart Product Finder",  # กำหนดชื่อที่แสดงบนแท็บเบราว์เซอร์
    page_icon="💧",  # กำหนดอีโมจิที่ใช้เป็นไอคอนของหน้าเว็บ
    layout="wide",  # กำหนด Layout เป็น wide เพื่อใช้พื้นที่หน้าจอแนวนอน
    initial_sidebar_state="expanded"  # กำหนดให้ Sidebar เปิดอยู่เมื่อเริ่มต้นเว็บไซต์
)  # ปิดวงเล็บคำสั่ง set_page_config

# 2) ข้อมูล Workflow ใน Roboflow
WORKSPACE_NAME = "ninas-workspace-fwkqy"  # ระบุชื่อ Workspace ในบัญชี Roboflow ที่เก็บ Workflow นี้
WORKFLOW_ID = "smart-product-finder-v2-5-yolo11n-t1-vsmart-product-finder-v2-5-yolo11n-t1-logic"  # ระบุ Workflow ID ที่เชื่อมกับโมเดล YOLOv11 และ Logic ของระบบ
API_KEY = os.getenv("ROBOFLOW_API_KEY")  # อ่าน API Key จาก Environment Variable ชื่อ ROBOFLOW_API_KEY เพื่อไม่ฝังคีย์ไว้ในซอร์สโค้ด


# 3) ฟังก์ชันสร้างการเชื่อมต่อ Roboflow
@st.cache_resource  # ใช้ cache_resource เก็บ Client ไว้ ไม่ต้องสร้างการเชื่อมต่อใหม่ทุกครั้งที่ Streamlit รีรัน
def create_client(api_key):  # ประกาศฟังก์ชันสร้าง Client โดยรับ API Key เป็นพารามิเตอร์
    return InferenceHTTPClient(  # เริ่มสร้างออบเจ็กต์ InferenceHTTPClient สำหรับส่งคำขอไปยัง Roboflow
        api_url="https://serverless.roboflow.com",  # กำหนด URL ของบริการ Serverless Inference ของ Roboflow
        api_key=api_key  # ส่ง API Key ที่รับเข้ามาให้ Client ใช้ยืนยันตัวตน
    ).configure(  # เรียก configure เพื่อกำหนดรูปแบบการส่งข้อมูลยืนยันตัวตน
        InferenceConfiguration(  # สร้าง InferenceConfiguration สำหรับตั้งค่าการเชื่อมต่อ
            api_key_transport="header"  # กำหนดให้ส่ง API Key ผ่าน HTTP Header ซึ่งเหมาะกับ SDK รุ่นที่รองรับ header-based auth
        )  # ปิดวงเล็บ InferenceConfiguration
    )  # ปิดการกำหนดค่า Client


client = create_client(API_KEY) if API_KEY else None  # สร้าง Client เมื่อมี API Key; หากไม่มีคีย์ให้กำหนดเป็น None เพื่อป้องกันการเรียก API โดยไม่มีข้อมูลยืนยันตัวตน


# 4) ฟังก์ชันแสดง HTML
def show_html(content):  # ประกาศฟังก์ชัน show_html โดยรับข้อความ HTML หรือ CSS ในตัวแปร content
    st.markdown(dedent(content).strip(), unsafe_allow_html=True)  # ตัดช่องว่างส่วนเกินด้วย dedent และ strip แล้วส่งให้ Streamlit แสดง HTML โดยอนุญาต HTML ที่กำหนดเอง


# 5) CSS กำหนดสีและรูปแบบหน้าเว็บ
show_html("""
<style> /* เริ่มส่วน Style Sheet; คำสั่งถัดไปเป็น CSS ที่กำหนดรูปลักษณ์เว็บไซต์ */
.stApp { /* เลือกพื้นที่แอปหลักของ Streamlit */
    background: #F3F6FB !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #F3F6FB !important */
    color: #172B4D !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #172B4D !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
header[data-testid="stHeader"] { /* เลือกส่วน Header ด้านบนของ Streamlit */
    background: #F3F6FB !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #F3F6FB !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.main .block-container { /* เลือกกล่องเนื้อหาหลักเพื่อควบคุมความกว้างและระยะขอบ */
    max-width: 1250px; /* จำกัดความกว้างสูงสุดของเนื้อหา */
    padding-top: 2rem; /* กำหนดระยะห่างด้านในจากขอบบน */
    padding-bottom: 3rem; /* กำหนดระยะห่างด้านในจากขอบล่าง */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* Sidebar */
section[data-testid="stSidebar"] { /* เลือก Sidebar ด้านซ้ายของ Streamlit */
    background: #102A43 !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #102A43 !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
section[data-testid="stSidebar"] * { /* เลือกองค์ประกอบทุกชนิดภายใน Sidebar */
    color: #F8FAFC; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #F8FAFC */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-sidebar h2 { /* เลือกหัวข้อระดับ 2 ภายใน Sidebar ที่สร้างเอง */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    font-size: 21px; /* กำหนดขนาดตัวอักษร */
    font-weight: 800; /* กำหนดความหนาของตัวอักษร */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-sidebar h3, /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
.spf-sidebar p, /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
.spf-sidebar div { /* เลือกกล่อง div ภายใน Sidebar */
    color: #F8FAFC !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #F8FAFC !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-sidebar .muted { /* เลือกข้อความรองที่ใช้สีอ่อนใน Sidebar */
    color: #CBD5E1 !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #CBD5E1 !important */
    font-size: 13px; /* กำหนดขนาดตัวอักษร */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-sidebar hr { /* เลือกเส้นคั่นใน Sidebar */
    border: 0; /* กำหนดเส้นขอบขององค์ประกอบ โดยใช้ค่า 0 */
    border-top: 1px solid #40546C; /* กำหนดเส้นขอบเฉพาะด้านบน โดยใช้ค่า 1px solid #40546C */
    margin: 22px 0; /* กำหนดระยะห่างด้านนอกขององค์ประกอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-status { /* เลือกกล่องแสดงสถานะการเชื่อมต่อ API */
    background: #064E3B; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #064E3B */
    color: #D1FAE5 !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #D1FAE5 !important */
    padding: 12px; /* กำหนดระยะห่างด้านในระหว่างเนื้อหากับขอบ */
    border-radius: 10px; /* กำหนดความโค้งมนของมุม */
    font-size: 13px; /* กำหนดขนาดตัวอักษร */
    font-weight: 700; /* กำหนดความหนาของตัวอักษร */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* Hero banner */
.spf-hero { /* เลือกแบนเนอร์หลักด้านบนของหน้าเว็บ */
    background: linear-gradient(120deg, #102A43, #1769AA); /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า linear-gradient(120deg, #102A43, #1769AA) */
    padding: 40px 44px; /* กำหนดระยะห่างด้านในระหว่างเนื้อหากับขอบ */
    border-radius: 20px; /* กำหนดความโค้งมนของมุม */
    margin-bottom: 30px; /* กำหนดระยะห่างด้านล่างขององค์ประกอบ */
    box-shadow: 0 8px 24px rgba(16,42,67,.13); /* เพิ่มเงาเพื่อแยกองค์ประกอบออกจากพื้นหลัง */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-hero .eyebrow { /* เลือกข้อความหมวดหมู่เล็ก ๆ บนแบนเนอร์ */
    color: #C7E4FF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #C7E4FF !important */
    font-size: 12px; /* กำหนดขนาดตัวอักษร */
    font-weight: 800; /* กำหนดความหนาของตัวอักษร */
    letter-spacing: 1.3px; /* กำหนดระยะห่างระหว่างตัวอักษร */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-hero h1 { /* เลือกหัวข้อหลักของแบนเนอร์ */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    font-size: 36px; /* กำหนดขนาดตัวอักษร */
    font-weight: 800; /* กำหนดความหนาของตัวอักษร */
    margin: 18px 0; /* กำหนดระยะห่างด้านนอกขององค์ประกอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-hero p { /* เลือกคำอธิบายใต้หัวข้อแบนเนอร์ */
    color: #F1F7FF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #F1F7FF !important */
    font-size: 16px; /* กำหนดขนาดตัวอักษร */
    line-height: 1.8; /* กำหนดความสูงระหว่างบรรทัดเพื่อให้อ่านง่าย */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-pill { /* เลือกป้ายสถานะ YOLOv11 AI Powered */
    display: inline-block; /* กำหนดรูปแบบการจัดวางขององค์ประกอบ */
    background: #D1FAE5; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #D1FAE5 */
    color: #065F46 !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #065F46 !important */
    padding: 8px 16px; /* กำหนดระยะห่างด้านในระหว่างเนื้อหากับขอบ */
    border-radius: 30px; /* กำหนดความโค้งมนของมุม */
    font-size: 12px; /* กำหนดขนาดตัวอักษร */
    font-weight: 800; /* กำหนดความหนาของตัวอักษร */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* Section headings */
.spf-title { /* เลือกหัวข้อของแต่ละส่วนในหน้าเว็บ */
    color: #102A43 !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #102A43 !important */
    font-size: 24px; /* กำหนดขนาดตัวอักษร */
    font-weight: 800; /* กำหนดความหนาของตัวอักษร */
    margin: 22px 0 16px; /* กำหนดระยะห่างด้านนอกขององค์ประกอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* Metric cards */
[data-testid="stMetric"] { /* เลือกการ์ดตัวชี้วัดของ Streamlit */
    background: #FFFFFF !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    border: 1px solid #DCE5EF !important; /* กำหนดเส้นขอบขององค์ประกอบ โดยใช้ค่า 1px solid #DCE5EF !important */
    border-radius: 14px !important; /* กำหนดความโค้งมนของมุม */
    padding: 18px !important; /* กำหนดระยะห่างด้านในระหว่างเนื้อหากับขอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
[data-testid="stMetricLabel"], /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
[data-testid="stMetricLabel"] p { /* เลือกย่อหน้าข้อความภายในป้ายชื่อ Metric */
    color: #475569 !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #475569 !important */
    opacity: 1 !important; /* กำหนดระดับความทึบขององค์ประกอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
[data-testid="stMetricValue"], /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
[data-testid="stMetricValue"] div { /* เลือกกล่องข้อความค่าหลักภายใน Metric */
    color: #102A43 !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #102A43 !important */
    opacity: 1 !important; /* กำหนดระดับความทึบขององค์ประกอบ */
    font-weight: 800 !important; /* กำหนดความหนาของตัวอักษร */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* Uploader */
[data-testid="stFileUploader"] { /* เลือกกล่องอัปโหลดไฟล์ */
    background: #FFFFFF !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    padding: 14px !important; /* กำหนดระยะห่างด้านในระหว่างเนื้อหากับขอบ */
    border-radius: 14px !important; /* กำหนดความโค้งมนของมุม */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
[data-testid="stFileUploader"] label, /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
[data-testid="stFileUploader"] label p { /* เลือกข้อความในป้ายกำกับของช่องอัปโหลด */
    color: #102A43 !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #102A43 !important */
    font-weight: 700 !important; /* กำหนดความหนาของตัวอักษร */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
[data-testid="stFileUploaderDropzone"] { /* เลือกพื้นที่ลากและวางไฟล์ */
    background: #F8FAFC !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #F8FAFC !important */
    border: 2px dashed #94A3B8 !important; /* กำหนดเส้นขอบขององค์ประกอบ โดยใช้ค่า 2px dashed #94A3B8 !important */
    border-radius: 12px !important; /* กำหนดความโค้งมนของมุม */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
[data-testid="stFileUploaderDropzone"] button { /* เลือกปุ่ม Browse/Upload ในพื้นที่อัปโหลด */
    background: #1769AA !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #1769AA !important */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    border: 0 !important; /* กำหนดเส้นขอบขององค์ประกอบ โดยใช้ค่า 0 !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
[data-testid="stFileUploaderDropzone"] button * { /* เลือกองค์ประกอบย่อยทั้งหมดภายในปุ่มอัปโหลด */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* Buttons */
.stButton > button { /* เลือกปุ่ม Streamlit ที่สร้างด้วย st.button */
    background: #1769AA !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #1769AA !important */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    border: 0 !important; /* กำหนดเส้นขอบขององค์ประกอบ โดยใช้ค่า 0 !important */
    border-radius: 10px !important; /* กำหนดความโค้งมนของมุม */
    font-weight: 700 !important; /* กำหนดความหนาของตัวอักษร */
    min-height: 46px; /* กำหนดความสูงขั้นต่ำขององค์ประกอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.stButton > button p, /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
.stButton > button span { /* เลือกข้อความที่อยู่ใน span ภายในปุ่ม Streamlit */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.stButton > button:hover { /* เลือกสถานะของปุ่มเมื่อผู้ใช้เลื่อนเมาส์ไปวาง */
    background: #12558B !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #12558B !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* How-to card */
.spf-howto { /* เลือกกล่องคู่มือการใช้งาน */
    background: #102A43; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #102A43 */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    padding: 24px; /* กำหนดระยะห่างด้านในระหว่างเนื้อหากับขอบ */
    border-radius: 14px; /* กำหนดความโค้งมนของมุม */
    line-height: 1.9; /* กำหนดความสูงระหว่างบรรทัดเพื่อให้อ่านง่าย */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-howto h3, /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
.spf-howto p, /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
.spf-howto li, /* เป็นบรรทัด CSS สำหรับกำหนดรูปแบบองค์ประกอบบนหน้าเว็บ */
.spf-howto b { /* เลือกข้อความตัวหนาภายในคู่มือ */
    color: #FFFFFF !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
.spf-howto h3 { /* เลือกหัวข้อหลักของกล่องคู่มือ */
    margin-top: 0; /* กำหนดระยะห่างด้านบนขององค์ประกอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */

/* Footer and JSON */
.spf-footer { /* เลือกส่วน Footer ด้านล่างเว็บไซต์ */
    text-align: center; /* กำหนดการจัดแนวข้อความ */
    color: #64748B !important; /* กำหนดสีตัวอักษรขององค์ประกอบนี้ โดยใช้ค่า #64748B !important */
    font-size: 12px; /* กำหนดขนาดตัวอักษร */
    line-height: 1.9; /* กำหนดความสูงระหว่างบรรทัดเพื่อให้อ่านง่าย */
    padding: 30px 0; /* กำหนดระยะห่างด้านในระหว่างเนื้อหากับขอบ */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
[data-testid="stExpander"] { /* เลือกกล่องพับ/ขยายสำหรับแสดง Raw JSON */
    background: #FFFFFF !important; /* กำหนดสีหรือพื้นหลังขององค์ประกอบนี้ โดยใช้ค่า #FFFFFF !important */
    border: 1px solid #DCE5EF !important; /* กำหนดเส้นขอบขององค์ประกอบ โดยใช้ค่า 1px solid #DCE5EF !important */
    border-radius: 12px !important; /* กำหนดความโค้งมนของมุม */
} /* ปิดบล็อก CSS ของ Selector ก่อนหน้า */
</style> <!-- ปิดแท็ก style; จบการกำหนด CSS ของหน้าเว็บ -->
""")  # ปิดข้อความ HTML/CSS และเรียก show_html ให้แสดงสไตล์บนหน้าเว็บ


# 6) Sidebar แสดงข้อมูลโมเดลและแบรนด์ที่รองรับ
with st.sidebar:  # เปิดพื้นที่ Sidebar; HTML ในบล็อกถัดไปจะแสดงอยู่ภายในแถบด้านซ้ายนี้
    show_html("""
    <div class="spf-sidebar"> <!-- เปิดกล่องหลักของข้อมูลที่แสดงใน Sidebar -->
        <div style="font-size:34px;">💧</div> <!-- แสดงอีโมจิหยดน้ำและกำหนดขนาดไอคอนเป็น 34 พิกเซล -->
        <h2>Smart Product Finder</h2> <!-- แสดงชื่อระบบใน Sidebar -->
        <div class="muted">AI Water Brand Recognition System</div> <!-- แสดงคำอธิบายสั้น ๆ ของระบบใต้ชื่อ -->
        <hr> <!-- แสดงเส้นคั่นระหว่างข้อมูลระบบกับข้อมูลโมเดล -->
        <h3>⚙️ Model Information</h3> <!-- แสดงหัวข้อ Model Information -->
        <p><b>Model:</b> YOLOv11 Nano</p> <!-- แสดงชื่อโมเดลที่ใช้ตรวจจับ -->
        <p><b>Platform:</b> Roboflow</p> <!-- แสดงแพลตฟอร์มที่ให้บริการโมเดล -->
        <p><b>Framework:</b> Streamlit</p> <!-- แสดง Framework ที่ใช้สร้างเว็บไซต์ -->
        <p><b>Task:</b> Object Detection</p> <!-- แสดงประเภทงานของโมเดลว่าเป็น Object Detection -->
        <hr> <!-- แสดงเส้นคั่นก่อนรายการแบรนด์ -->
        <h3>🏷️ Supported Brands</h3> <!-- แสดงหัวข้อ Supported Brands -->
        <p>• Aura</p> <!-- แสดงแบรนด์ Aura ที่โมเดลรองรับ -->
        <p>• Crystal</p> <!-- แสดงแบรนด์ Crystal ที่โมเดลรองรับ -->
        <p>• Minere</p> <!-- แสดงแบรนด์ Minere ที่โมเดลรองรับ -->
        <p>• Singha</p> <!-- แสดงแบรนด์ Singha ที่โมเดลรองรับ -->
        <p>• Nestlé</p> <!-- แสดงแบรนด์ Nestlé ที่โมเดลรองรับ -->
        <hr> <!-- แสดงเส้นคั่นท้ายรายการแบรนด์ -->
    </div> <!-- ปิดกล่องหลักของ Sidebar -->
    """)  # ปิดข้อความ HTML ของ Sidebar ที่ส่งให้ show_html
    if API_KEY:  # ตรวจสอบว่ามี API Key ที่อ่านได้จาก Environment Variable หรือไม่
        show_html('<div class="spf-status">● API Key Configured</div>')  # ถ้ามี API Key ให้แสดงสถานะว่าได้ตั้งค่าการเชื่อมต่อแล้ว
    else:  # กรณีเงื่อนไข API_KEY เป็นเท็จ ให้ทำส่วน else
        st.error("ยังไม่ได้ตั้งค่า ROBOFLOW_API_KEY")  # แสดงข้อความแจ้งเตือนเมื่อยังไม่ได้ตั้งค่า API Key


# 7) แบนเนอร์หลักของเว็บไซต์
show_html("""
<div class="spf-hero"> <!-- เปิดกล่องแบนเนอร์หลักที่ใช้คลาส spf-hero -->
    <div class="eyebrow">ARTIFICIAL INTELLIGENCE / OBJECT DETECTION</div> <!-- แสดงข้อความหมวดหมู่ Artificial Intelligence / Object Detection -->
    <h1>💧 Smart Product Finder</h1> <!-- แสดงชื่อ Smart Product Finder พร้อมไอคอนหยดน้ำ -->
    <p>ระบบตรวจจับและจำแนกแบรนด์น้ำดื่มอัตโนมัติด้วยเทคโนโลยี YOLOv11</p> <!-- แสดงคำอธิบายการทำงานของระบบตรวจจับแบรนด์น้ำดื่ม -->
    <span class="spf-pill">YOLOv11 AI Powered</span> <!-- แสดงป้ายบอกว่าเว็บไซต์ใช้ YOLOv11 AI -->
</div> <!-- ปิดกล่องแบนเนอร์หลัก -->
""")  # ปิดข้อความ HTML ของแบนเนอร์ที่ส่งให้ show_html


# 8) System Overview แสดงข้อมูลภาพรวม
show_html('<div class="spf-title">📊 System Overview</div>')  # แสดงหัวข้อ System Overview ผ่าน HTML ที่กำหนดคลาส CSS ไว้
metric1, metric2, metric3 = st.columns(3)  # แบ่งพื้นที่หน้าเว็บออกเป็น 3 คอลัมน์เท่า ๆ กันสำหรับแสดงตัวชี้วัด

with metric1:  # เริ่มวางตัวชี้วัดรายการแรกในคอลัมน์แรก
    st.metric("AI Model", "YOLOv11 Nano")  # แสดงชื่อรุ่นโมเดล AI ที่ใช้ในระบบ
with metric2:  # เริ่มวางตัวชี้วัดรายการที่สองในคอลัมน์ที่สอง
    st.metric("Supported Brands", "5 Brands")  # แสดงจำนวนแบรนด์ที่โมเดลรองรับ
with metric3:  # เริ่มวางตัวชี้วัดรายการที่สามในคอลัมน์ที่สาม
    st.metric("Detection System", "Roboflow API")  # แสดงระบบที่ใช้เรียกโมเดลผ่าน API

st.markdown("---")  # แสดงเส้นคั่นแนวนอนเพื่อแบ่งส่วน Overview กับส่วนประมวลผล


# 9) ฟังก์ชันดึง Predictions จากผล Roboflow Workflow
def extract_predictions(result):  # ประกาศ extract_predictions โดยรับผลลัพธ์ดิบจาก Workflow
    if isinstance(result, list):  # ตรวจสอบว่าผลลัพธ์ที่ได้รับเป็นชนิด list หรือไม่
        result = result[0] if result else {}  # ถ้าเป็น list ให้เลือกสมาชิกตัวแรก; ถ้า list ว่างให้ใช้ dictionary ว่างแทน
    if not isinstance(result, dict):  # ตรวจสอบว่าหลังจากจัดรูปแบบแล้วผลลัพธ์เป็น dictionary หรือไม่
        return []  # ถ้าไม่ใช่ dictionary ให้คืน list ว่าง เพราะไม่สามารถอ่าน Predictions ได้

    data = result.get("predictions", {})  # ดึงข้อมูลในคีย์ predictions ออกจากผลลัพธ์ โดยใช้ dictionary ว่างเป็นค่าเริ่มต้น
    if isinstance(data, dict):  # ตรวจสอบว่าค่าที่ดึงมาเป็น dictionary หรือไม่
        predictions = data.get("predictions", [])  # กรณีเป็น dictionary ให้ดึงรายการ predictions ซ้อนอยู่ด้านใน
    elif isinstance(data, list):  # หากค่าที่ดึงมาเป็น list โดยตรง ให้เข้าเงื่อนไขนี้
        predictions = data  # ใช้ list นั้นเป็นรายการ Predictions ได้ทันที
    else:  # กรณีข้อมูลไม่ใช่ทั้ง dictionary และ list ให้เข้า else
        predictions = []  # กำหนดรายการ Predictions เป็น list ว่างเมื่อรูปแบบข้อมูลไม่ตรงที่รองรับ

    return [p for p in predictions if isinstance(p, dict)]  # คืนเฉพาะสมาชิกที่เป็น dictionary เพื่อป้องกันข้อมูลผิดรูปแบบหลุดไปยังขั้นตอนวาดกรอบ


# 10) ฟังก์ชันวาดกรอบและป้ายชื่อแบรนด์บนภาพ
def draw_boxes(image, predictions):  # ประกาศ draw_boxes โดยรับภาพต้นฉบับและรายการ Predictions
    output = image.copy()  # คัดลอกภาพต้นฉบับก่อนวาด เพื่อไม่แก้ไขออบเจ็กต์ภาพเดิม
    draw = ImageDraw.Draw(output)  # สร้าง ImageDraw สำหรับวาดกรอบและข้อความลงบนภาพสำเนา

    try:  # เริ่มลองโหลดฟอนต์ TrueType สำหรับแสดงชื่อแบรนด์บนภาพ
        font = ImageFont.truetype("arial.ttf", max(14, min(image.size) // 45))  # โหลด Arial และคำนวณขนาดฟอนต์จากด้านที่สั้นที่สุดของภาพ โดยกำหนดขั้นต่ำ 14 พิกเซล
    except OSError:  # หากไม่พบหรือเปิด Arial ไม่ได้ ให้เข้า except สำหรับใช้ฟอนต์สำรอง
        font = ImageFont.load_default()  # โหลดฟอนต์เริ่มต้นของ Pillow เพื่อให้ระบบยังวาดข้อความได้

    thickness = max(3, min(image.size) // 250)  # คำนวณความหนาของเส้นกรอบให้สัมพันธ์กับขนาดภาพ และกำหนดขั้นต่ำ 3 พิกเซล

    for pred in predictions:  # วนซ้ำ Predictions ทีละรายการเพื่อนำข้อมูลแต่ละวัตถุมาวาด
        try:  # เริ่มตรวจสอบข้อมูลของ Prediction แต่ละรายการ เพราะค่าบางรายการอาจหายหรือผิดชนิด
            x = float(pred["x"])  # อ่านพิกัดกึ่งกลางแนวนอนของกรอบและแปลงเป็นตัวเลขทศนิยม
            y = float(pred["y"])  # อ่านพิกัดกึ่งกลางแนวตั้งของกรอบและแปลงเป็นตัวเลขทศนิยม
            w = float(pred["width"])  # อ่านความกว้างของกรอบตรวจจับและแปลงเป็นตัวเลขทศนิยม
            h = float(pred["height"])  # อ่านความสูงของกรอบตรวจจับและแปลงเป็นตัวเลขทศนิยม
            brand = str(pred.get("class", "unknown"))  # อ่านชื่อคลาสหรือแบรนด์ หากไม่มีให้ใช้คำว่า unknown
            confidence = float(pred.get("confidence", 0))  # อ่านค่าความมั่นใจของโมเดล หากไม่มีให้ใช้ค่า 0
        except (KeyError, TypeError, ValueError):  # ดักจับกรณีคีย์หายหรือแปลงค่าตัวเลขไม่ได้
            continue  # ข้าม Prediction ที่ข้อมูลไม่ครบหรือไม่ถูกต้อง แล้วไปอ่านรายการถัดไป

        left = max(0, int(x - w / 2))  # คำนวณพิกัดขอบซ้ายจากจุดกึ่งกลางลบครึ่งหนึ่งของความกว้าง และจำกัดไม่ให้ต่ำกว่า 0
        top = max(0, int(y - h / 2))  # คำนวณพิกัดขอบบนจากจุดกึ่งกลางลบครึ่งหนึ่งของความสูง และจำกัดไม่ให้ต่ำกว่า 0
        right = min(image.width - 1, int(x + w / 2))  # คำนวณพิกัดขอบขวาและจำกัดไม่ให้เกินขอบภาพ
        bottom = min(image.height - 1, int(y + h / 2))  # คำนวณพิกัดขอบล่างและจำกัดไม่ให้เกินขอบภาพ

        if right <= left or bottom <= top:  # ตรวจสอบว่ากรอบมีความกว้างและความสูงเป็นค่าบวกจริงหรือไม่
            continue  # ข้ามกรอบที่มีขนาดไม่ถูกต้องหรือมีพื้นที่เป็นศูนย์

        draw.rectangle(  # เรียกคำสั่งวาดสี่เหลี่ยมสำหรับแสดงตำแหน่งวัตถุ
            [left, top, right, bottom],  # ส่งพิกัดมุมซ้ายบนและขวาล่างของกรอบให้ Pillow
            outline=(0, 200, 90),  # กำหนดสีเส้นกรอบเป็น RGB สีเขียว
            width=thickness  # กำหนดความหนาของเส้นกรอบตามค่าที่คำนวณไว้
        )  # ปิดการเรียก draw.rectangle เพื่อจบการวาดกรอบรอบวัตถุ

        label = f"{brand.upper()} ({confidence:.2%})"  # สร้างข้อความป้ายชื่อเป็นชื่อแบรนด์ตัวพิมพ์ใหญ่พร้อมเปอร์เซ็นต์ Confidence
        box = draw.textbbox((0, 0), label, font=font)  # คำนวณขอบเขตข้อความเพื่อทราบความกว้างและความสูงที่ต้องใช้วางป้าย
        label_w = box[2] - box[0]  # คำนวณความกว้างของข้อความจากพิกัดซ้ายและขวาของ text bounding box
        label_h = box[3] - box[1]  # คำนวณความสูงของข้อความจากพิกัดบนและล่างของ text bounding box
        label_y = max(0, top - label_h - 12)  # กำหนดตำแหน่งแนวตั้งของป้ายให้อยู่เหนือกรอบ และไม่ให้เลยขอบบนของภาพ

        draw.rectangle(  # เริ่มวาดพื้นหลังสี่เหลี่ยมของป้ายชื่อแบรนด์
            [left, label_y, min(image.width - 1, left + label_w + 12), min(image.height - 1, label_y + label_h + 10)],  # กำหนดตำแหน่งและขนาดพื้นหลังให้พอดีกับข้อความ พร้อมจำกัดขอบให้อยู่ในภาพ
            fill=(23, 105, 170)  # กำหนดสีพื้นหลังป้ายเป็นสีน้ำเงิน RGB
        )  # ปิดการเรียก draw.rectangle เพื่อจบการวาดพื้นหลังของป้ายชื่อ
        draw.text(  # เริ่มวาดข้อความป้ายชื่อบนพื้นหลังที่เตรียมไว้
            (left + 6, label_y + 4),  # กำหนดตำแหน่งข้อความโดยเว้นระยะจากขอบซ้ายและขอบบนของป้าย
            label,  # ส่งข้อความแบรนด์และค่า Confidence ที่สร้างไว้ไปวาด
            fill=(255, 255, 255),  # กำหนดสีตัวอักษรเป็นสีขาว RGB เพื่อให้อ่านง่ายบนพื้นน้ำเงิน
            font=font  # ใช้ฟอนต์ที่โหลดไว้ก่อนหน้านี้
        )  # ปิดการเรียก draw.text เพื่อจบการวาดข้อความบนป้าย

    return output  # คืนภาพสำเนาที่วาดกรอบและป้ายชื่อเรียบร้อยแล้ว


# 11) ส่วนอัปโหลดภาพและวิธีใช้งาน
upload_col, guide_col = st.columns([1.55, 1], gap="large")  # แบ่งหน้าเป็นคอลัมน์อัปโหลดกับคอลัมน์คู่มือ โดยกำหนดสัดส่วนความกว้าง 1.55 ต่อ 1

uploaded_file = None  # ตั้งค่าตัวแปรไฟล์อัปโหลดเริ่มต้นเป็น None เพื่อระบุว่ายังไม่มีไฟล์
image_bytes = None  # เตรียมตัวแปรเก็บข้อมูลภาพในรูปแบบ bytes
original_image = None  # เตรียมตัวแปรเก็บภาพที่เปิดและแปลงรูปแบบแล้ว
image_hash = None  # เตรียมตัวแปรเก็บค่าแฮชของภาพเพื่อใช้ตรวจสอบว่าเป็นภาพเดิมหรือไม่

with upload_col:  # เริ่มวางองค์ประกอบในคอลัมน์อัปโหลดภาพ
    show_html('<div class="spf-title">📷 Upload Product Image</div>')  # แสดงหัวข้อ Upload Product Image ในคอลัมน์ซ้าย

    uploaded_file = st.file_uploader(  # เรียก file_uploader เพื่อให้ผู้ใช้เลือกไฟล์ภาพจากเครื่อง
        "เลือกภาพขวดน้ำที่ต้องการตรวจจับ",  # กำหนดข้อความกำกับช่องอัปโหลดเป็นภาษาไทย
        type=["jpg", "jpeg", "png"],  # จำกัดชนิดไฟล์ที่รับเป็น JPG, JPEG และ PNG
        help="รองรับ JPG, JPEG และ PNG"  # แสดงคำแนะนำชนิดไฟล์ที่รองรับเมื่อผู้ใช้ชี้หรือเปิด help
    )  # ปิดการเรียก st.file_uploader และเก็บออบเจ็กต์ไฟล์ที่ผู้ใช้เลือก

    if uploaded_file is not None:  # ตรวจสอบว่าผู้ใช้เลือกไฟล์แล้วหรือยัง
        image_bytes = uploaded_file.getvalue()  # อ่านเนื้อหาไฟล์ทั้งหมดมาเก็บในรูปแบบ bytes
        image_hash = hashlib.sha256(image_bytes).hexdigest()  # คำนวณ SHA-256 ของภาพและแปลงผลเป็นข้อความเลขฐานสิบหกเพื่อใช้ระบุภาพ

        try:  # เริ่มลองเปิดและเตรียมภาพ โดยดักจับข้อผิดพลาดที่อาจเกิดขึ้น
            original_image = Image.open(BytesIO(image_bytes))  # เปิดภาพจาก bytes ในหน่วยความจำผ่าน BytesIO
            original_image = ImageOps.exif_transpose(original_image)  # ปรับทิศทางภาพตามข้อมูล EXIF เพื่อแก้กรณีภาพจากมือถือหมุนผิดด้าน
            original_image = original_image.convert("RGB")  # แปลงภาพเป็น RGB เพื่อให้รูปแบบสีรองรับการประมวลผลและวาดกรอบ
            st.image(original_image, caption="ภาพสินค้าต้นฉบับ", use_container_width=True)  # แสดงภาพต้นฉบับบนหน้าเว็บก่อนเริ่มตรวจจับ
        except Exception as error:  # หากเปิดภาพหรือแปลงภาพเกิดข้อผิดพลาด ให้รับรายละเอียดไว้ในตัวแปร error
            st.error(f"เปิดภาพไม่สำเร็จ: {error}")  # แสดงข้อความแจ้งข้อผิดพลาดพร้อมรายละเอียดที่เกิดขึ้น
            original_image = None  # ตั้งภาพต้นฉบับกลับเป็น None เพื่อป้องกันการกดตรวจจับเมื่อภาพไม่พร้อม

    detect_button = st.button(  # สร้างปุ่มให้ผู้ใช้เริ่มกระบวนการตรวจจับแบรนด์
        "🔍 เริ่มตรวจจับแบรนด์",  # กำหนดข้อความบนปุ่มตรวจจับ
        use_container_width=True,  # ให้ปุ่มขยายเต็มความกว้างของคอลัมน์
        type="primary",  # กำหนดรูปแบบปุ่มเป็น primary เพื่อให้เด่นกว่าปุ่มทั่วไป
        disabled=(uploaded_file is None or client is None or original_image is None)  # ปิดการใช้งานปุ่มหากไม่มีไฟล์ ไม่มี Client หรือเปิดภาพไม่สำเร็จ
    )  # ปิดการสร้างปุ่มและเก็บสถานะการกดไว้ในตัวแปร detect_button

with guide_col:  # เริ่มวางคู่มือการใช้งานในคอลัมน์ขวา
    show_html('<div class="spf-title">📌 How to Use</div>')  # แสดงหัวข้อ How to Use
    show_html("""
    <div class="spf-howto"> <!-- เปิดกล่องคู่มือและกำหนดคลาส spf-howto สำหรับตกแต่งด้วย CSS -->
        <h3>วิธีใช้งานระบบ</h3> <!-- แสดงหัวข้อวิธีใช้งานระบบ -->
        <ol> <!-- เริ่มรายการขั้นตอนแบบมีหมายเลข -->
            <li>อัปโหลดภาพขวดน้ำ</li> <!-- ขั้นตอนที่ 1: ให้ผู้ใช้อัปโหลดภาพขวดน้ำ -->
            <li>กดปุ่มเริ่มตรวจจับ</li> <!-- ขั้นตอนที่ 2: ให้ผู้ใช้กดปุ่มเริ่มตรวจจับ -->
            <li>ระบบส่งภาพไปยัง Roboflow</li> <!-- ขั้นตอนที่ 3: ระบบส่งภาพไปประมวลผลบน Roboflow -->
            <li>YOLOv11 วิเคราะห์ภาพ</li> <!-- ขั้นตอนที่ 4: โมเดล YOLOv11 วิเคราะห์ภาพ -->
            <li>แสดงชื่อแบรนด์และจำนวนสินค้า</li> <!-- ขั้นตอนที่ 5: แสดงแบรนด์และจำนวนสินค้าที่ตรวจพบ -->
        </ol> <!-- ปิดรายการขั้นตอนแบบมีหมายเลข -->
        <hr> <!-- แสดงเส้นคั่นระหว่างขั้นตอนกับรายละเอียดระบบ -->
        <b>รองรับไฟล์</b> <!-- แสดงป้ายหัวข้อชนิดไฟล์ที่รองรับ -->
        <p>JPG / JPEG / PNG</p> <!-- แสดงรายการนามสกุลไฟล์ที่รองรับ -->
        <b>AI Model</b> <!-- แสดงป้ายหัวข้อ AI Model -->
        <p>YOLOv11 Nano</p> <!-- แสดงชื่อโมเดล YOLOv11 Nano -->
        <b>Detection Classes</b> <!-- แสดงป้ายหัวข้อ Detection Classes -->
        <p>5 Water Bottle Brands</p> <!-- ระบุว่าโมเดลจำแนกแบรนด์น้ำดื่มได้ 5 คลาส -->
    </div> <!-- ปิดกล่องคู่มือการใช้งาน -->
    """)  # ปิดข้อความ HTML ของคู่มือที่ส่งให้ show_html


# 12) ส่งภาพไป Roboflow เมื่อผู้ใช้กดปุ่ม
if detect_button and image_bytes is not None and image_hash is not None:  # ตรวจว่าปุ่มถูกกด และมี bytes กับ hash ของภาพครบก่อนเรียก API
    temp_path = None  # ตั้งตัวแปรเก็บตำแหน่งไฟล์ชั่วคราวเป็น None เพื่อใช้ลบไฟล์ภายหลัง

    try:  # เริ่มบล็อก try เพื่อดักจับข้อผิดพลาดจากการเตรียมภาพหรือเรียก Roboflow
        suffix = Path(uploaded_file.name).suffix.lower()  # อ่านนามสกุลไฟล์จากชื่อไฟล์ที่อัปโหลดและแปลงเป็นตัวพิมพ์เล็ก
        if suffix not in [".jpg", ".jpeg", ".png"]:  # ตรวจว่านามสกุลไฟล์อยู่ในรายการที่ระบบรองรับหรือไม่
            suffix = ".jpg"  # หากนามสกุลไม่ตรงรายการ ให้ใช้ .jpg เป็นนามสกุลสำรอง

        with st.spinner("กำลังส่งภาพไปวิเคราะห์ด้วย YOLOv11..."):  # แสดงสถานะกำลังประมวลผลบนหน้าเว็บระหว่างส่งภาพไปยัง YOLOv11
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:  # สร้างไฟล์ชั่วคราวโดยใช้นามสกุลภาพที่เลือก และกำหนด delete=False เพื่อให้ Roboflow อ่านไฟล์ได้
                temp_file.write(image_bytes)  # เขียนข้อมูลภาพ bytes ลงในไฟล์ชั่วคราว
                temp_path = temp_file.name  # บันทึกตำแหน่งไฟล์ชั่วคราวเพื่อส่ง API และลบไฟล์ใน finally

            result = client.run_workflow(  # เรียก Workflow ของ Roboflow เพื่อให้โมเดลประมวลผลภาพ
                workspace_name=WORKSPACE_NAME,  # ระบุ Workspace ที่เป็นเจ้าของ Workflow
                workflow_id=WORKFLOW_ID,  # ระบุ Workflow ID ที่ต้องการเรียกใช้
                images={"image": temp_path},  # ส่งตำแหน่งไฟล์ภาพชั่วคราวเป็นอินพุตชื่อ image ให้ Workflow
                use_cache=True  # เปิดใช้ cache เพื่อช่วยลดเวลาการประมวลผลภาพเดิมที่เคยส่งแล้ว
            )  # ปิดการเรียก run_workflow และเก็บผลลัพธ์จาก Roboflow ไว้ใน result

            predictions = extract_predictions(result)  # ดึงรายการ Predictions จากผลลัพธ์ Workflow ด้วยฟังก์ชันที่เตรียมไว้

            st.session_state["last_detection"] = {  # บันทึกผลการตรวจจับลงใน session_state เพื่อคงผลไว้เมื่อ Streamlit รีรัน
                "image_hash": image_hash,  # บันทึก hash ของภาพที่ใช้ตรวจจับ เพื่อจับคู่ผลกับภาพปัจจุบัน
                "predictions": predictions,  # บันทึกรายการวัตถุที่โมเดลตรวจพบ
                "raw_result": result  # เก็บผลลัพธ์ดิบจาก Roboflow ไว้สำหรับเปิดดู JSON ภายหลัง
            }  # ปิด dictionary ที่เก็บ hash, Predictions และ Raw Result ใน session_state

    except Exception as error:  # หากการเรียก API หรือการประมวลผลมีข้อผิดพลาด ให้รับข้อผิดพลาดไว้ใน error
        st.error(f"ตรวจจับไม่สำเร็จ: {error}")  # แสดงข้อความแจ้งว่าตรวจจับไม่สำเร็จพร้อมรายละเอียดข้อผิดพลาด

    finally:  # บล็อก finally จะทำงานเสมอไม่ว่าจะสำเร็จหรือล้มเหลว เพื่อเก็บกวาดไฟล์ชั่วคราว
        if temp_path and os.path.exists(temp_path):  # ตรวจว่ามี path ของไฟล์ชั่วคราวและไฟล์นั้นยังอยู่จริงหรือไม่
            os.remove(temp_path)  # ลบไฟล์ชั่วคราวออกจากเครื่องเพื่อไม่ให้สะสมหลังใช้งาน


# 13) แสดงผลลัพธ์ที่บันทึกไว้
saved = st.session_state.get("last_detection")  # อ่านผลล่าสุดจาก session_state; หากยังไม่มีผลให้ได้ค่า None

if saved and image_hash and saved["image_hash"] == image_hash:  # แสดงผลเฉพาะเมื่อมีผล มี hash ของภาพปัจจุบัน และ hash ตรงกับภาพที่ตรวจไว้
    predictions = saved["predictions"]  # ดึงรายการ Predictions จากผลที่บันทึกไว้
    st.markdown("---")  # แสดงเส้นคั่นก่อนส่วนผลลัพธ์
    show_html('<div class="spf-title">🎯 Detection Results</div>')  # แสดงหัวข้อ Detection Results

    if not predictions:  # ตรวจว่ารายการ Predictions ว่างหรือไม่
        st.warning("ไม่พบแบรนด์น้ำดื่มในภาพนี้")  # แจ้งผู้ใช้เมื่อโมเดลไม่พบแบรนด์น้ำดื่มในภาพ
    else:  # กรณีมี Predictions ให้ทำส่วนแสดงผลลัพธ์ต่อ
        result_image = draw_boxes(original_image, predictions)  # สร้างภาพผลลัพธ์โดยวาดกรอบและป้ายชื่อจาก Predictions บนภาพต้นฉบับ
        counts = Counter(str(p.get("class", "unknown")).lower() for p in predictions)  # นับจำนวนวัตถุแยกตามชื่อแบรนด์ โดยปรับชื่อเป็นตัวพิมพ์เล็กก่อนนับ
        total = len(predictions)  # นับจำนวน Predictions ทั้งหมดที่ตรวจพบ
        average_confidence = sum(float(p.get("confidence", 0)) for p in predictions) / total  # คำนวณค่า Confidence เฉลี่ยของวัตถุทั้งหมด โดยหารผลรวมด้วยจำนวนวัตถุ

        result1, result2, result3 = st.columns(3)  # แบ่งพื้นที่สำหรับตัวชี้วัดผลลัพธ์ 3 ช่อง

        with result1:  # เริ่มแสดงตัวชี้วัดในคอลัมน์แรก
            st.metric("Total Products", f"{total} Bottles")  # แสดงจำนวนสินค้าทั้งหมดที่ตรวจพบ
        with result2:  # เริ่มแสดงตัวชี้วัดในคอลัมน์ที่สอง
            st.metric("Detected Brands", f"{len(counts)} Brands")  # แสดงจำนวนแบรนด์ที่แตกต่างกันซึ่งพบในภาพ
        with result3:  # เริ่มแสดงตัวชี้วัดในคอลัมน์ที่สาม
            st.metric("Average Confidence", f"{average_confidence:.2%}")  # แสดงค่า Confidence เฉลี่ยในรูปเปอร์เซ็นต์สองตำแหน่งทศนิยม

        image_col, summary_col = st.columns([1.3, 1], gap="large")  # แบ่งพื้นที่แสดงภาพตรวจจับและสรุปจำนวนสินค้า โดยให้ภาพกว้างกว่าเล็กน้อย

        with image_col:  # เริ่มวางภาพผลตรวจจับในคอลัมน์ซ้าย
            show_html('<div class="spf-title">🖼️ Detection Image</div>')  # แสดงหัวข้อ Detection Image
            st.image(result_image, caption="YOLOv11 Detection Result", use_container_width=True)  # แสดงภาพที่มีกรอบตรวจจับและคำอธิบายจาก YOLOv11

        with summary_col:  # เริ่มวางสรุปจำนวนแบรนด์ในคอลัมน์ขวา
            show_html('<div class="spf-title">📦 Product Summary</div>')  # แสดงหัวข้อ Product Summary
            for brand, count in sorted(counts.items()):  # วนตามแบรนด์ที่เรียงลำดับแล้ว พร้อมจำนวนที่นับได้
                st.markdown(f"**{brand.upper()}** — {count} ขวด")  # แสดงชื่อแบรนด์ตัวพิมพ์ใหญ่และจำนวนขวดของแบรนด์นั้น
                st.progress(count / total)  # แสดงแถบความคืบหน้า โดยคำนวณสัดส่วนจำนวนแบรนด์นั้นต่อสินค้าทั้งหมด

        show_html('<div class="spf-title">📋 Detection Details</div>')  # แสดงหัวข้อ Detection Details สำหรับตารางรายละเอียดรายชิ้น
        rows = []  # สร้าง list ว่างเพื่อรวบรวมข้อมูลแต่ละ Prediction เป็นแถวในตาราง

        for number, pred in enumerate(predictions, start=1):  # วน Predictions พร้อมกำหนดหมายเลขลำดับเริ่มจาก 1
            rows.append({  # เพิ่ม dictionary หนึ่งชุดเป็นข้อมูลหนึ่งแถวในตาราง
                "No.": number,  # เก็บหมายเลขลำดับของวัตถุ
                "Brand": str(pred.get("class", "unknown")).upper(),  # เก็บชื่อแบรนด์ในรูปตัวพิมพ์ใหญ่ และใช้ unknown เมื่อไม่มีชื่อคลาส
                "Confidence": f"{float(pred.get('confidence', 0)):.2%}"  # เก็บค่า Confidence เป็นเปอร์เซ็นต์โดยแสดงทศนิยมสองตำแหน่ง
            })  # ปิด dictionary และคำสั่ง append เพื่อจบการเพิ่มข้อมูลหนึ่งแถว

        st.dataframe(rows, use_container_width=True, hide_index=True)  # แสดงข้อมูลในรูปตารางเต็มความกว้างและซ่อนคอลัมน์ index ที่ Streamlit สร้างให้อัตโนมัติ

        with st.expander("ดูข้อมูล Raw JSON"):  # สร้าง Expander ที่ผู้ใช้กดเปิดหรือปิดเพื่อดูข้อมูล JSON ดิบ
            st.json(saved["raw_result"])  # แสดงผลลัพธ์ดิบจาก Roboflow ในรูปแบบ JSON ที่อ่านและขยายดูได้


# 14) เตือนหากไม่มี API Key
if not API_KEY:  # ตรวจว่าตัวแปร API_KEY ไม่มีค่า
    st.warning("กรุณาตั้งค่า ROBOFLOW_API_KEY ใน PowerShell ก่อนใช้งาน")  # แจ้งให้ผู้ใช้ตั้งค่า ROBOFLOW_API_KEY ใน PowerShell ก่อนใช้งาน


# 15) Footer
show_html("""
<div class="spf-footer"> <!-- เปิดกล่อง Footer และกำหนดคลาสสำหรับ CSS -->
    Smart Product Finder © 2026<br> <!-- แสดงชื่อระบบและปี 2026 โดยใช้ br ขึ้นบรรทัดใหม่ -->
    Powered by YOLOv11 Nano | Roboflow | Streamlit<br> <!-- แสดงชื่อเทคโนโลยีที่ใช้ และขึ้นบรรทัดใหม่ -->
    AI Water Brand Recognition System <!-- แสดงคำอธิบายประเภทของระบบ -->
</div> <!-- ปิดกล่อง Footer -->
""")  # ปิดข้อความ HTML ของ Footer ที่ส่งให้ show_html