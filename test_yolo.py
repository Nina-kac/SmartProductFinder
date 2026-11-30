
import os  # เรียกใช้ Library os สำหรับติดต่อและจัดการข้อมูลจากระบบปฏิบัติการ

import json  # เรียกใช้ Library json สำหรับจัดการและจัดรูปแบบข้อมูล JSON

from pathlib import Path  # เรียกใช้ Path จาก pathlib สำหรับจัดการตำแหน่งไฟล์และโฟลเดอร์

from inference_sdk import (  # นำเข้าเครื่องมือจาก inference_sdk เพื่อใช้เชื่อมต่อกับ Roboflow
    InferenceHTTPClient,  # นำเข้าคลาสสำหรับสร้างตัวเชื่อมต่อ HTTP กับ Roboflow
    InferenceConfiguration  # นำเข้าคลาสสำหรับกำหนดการตั้งค่าการเชื่อมต่อ
)

# ==================================
# 1. API KEY
# ==================================

API_KEY = os.getenv("ROBOFLOW_API_KEY")  # อ่าน API Key ชื่อ ROBOFLOW_API_KEY จาก Environment Variable แล้วเก็บไว้ในตัวแปร API_KEY

if not API_KEY:  # ตรวจสอบว่ามี API Key หรือไม่ หากไม่มีจะเข้าสู่เงื่อนไขนี้
    raise ValueError("ROBOFLOW API KEY NOT FOUND!")  # แจ้งข้อผิดพลาดและหยุดโปรแกรมเมื่อไม่พบ API Key

# ==================================
# 2. IMAGE PATH
# ==================================

BASE_DIR = Path(__file__).resolve().parent  # ค้นหาตำแหน่งโฟลเดอร์ที่เก็บไฟล์ Python ปัจจุบัน และเก็บไว้ใน BASE_DIR

IMAGE_PATH = (  # สร้างเส้นทางไปยังไฟล์ภาพที่ต้องการนำไปตรวจจับ และเก็บไว้ใน IMAGE_PATH
    BASE_DIR /  # เริ่มต้นเส้นทางจากโฟลเดอร์หลักของโปรเจกต์
    "dataset" /  # ระบุโฟลเดอร์ dataset ที่ใช้จัดเก็บข้อมูลภาพ
    "raw_images" /  # ระบุโฟลเดอร์ raw_images ที่เก็บภาพต้นฉบับ
    "singha_front_001.jpg"  # ระบุชื่อไฟล์ภาพขวดน้ำ Singha ที่ต้องการนำไปทดสอบ
)

if not IMAGE_PATH.exists():  # ตรวจสอบว่าไฟล์ภาพที่ระบุไว้มีอยู่จริงหรือไม่
    raise FileNotFoundError(  # แจ้งข้อผิดพลาดและหยุดโปรแกรมหากไม่พบไฟล์ภาพ
        f"Image not found: {IMAGE_PATH}"  # แสดงข้อความแจ้งเตือนพร้อมตำแหน่งไฟล์ภาพที่โปรแกรมค้นหาไม่พบ
    )

# ==================================
# 3. CONNECT ROBOFLOW
# ==================================

print("Connecting to Roboflow...")  # แสดงข้อความใน Terminal เพื่อแจ้งว่ากำลังเชื่อมต่อกับ Roboflow

client = InferenceHTTPClient(  # สร้างตัวเชื่อมต่อชื่อ client เพื่อใช้ติดต่อกับ Roboflow API
    api_url="https://serverless.roboflow.com",  # กำหนด URL ของ Server ที่ให้บริการประมวลผลภาพของ Roboflow
    api_key=API_KEY  # ส่ง API Key ที่อ่านได้จากระบบเพื่อยืนยันตัวตนในการใช้งาน
).configure(  # เรียกใช้ configure() เพื่อกำหนดรูปแบบการตั้งค่าการเชื่อมต่อ
    InferenceConfiguration(  # สร้างการตั้งค่าการทำงานของ Inference Client
        api_key_transport="header"  # กำหนดให้ส่ง API Key ผ่าน HTTP Header
    )
)

# ==================================
# 4. RUN YOLOv11 WORKFLOW
# ==================================

print("Detecting water bottle brands...")  # แสดงข้อความแจ้งเตือนว่ากำลังเริ่มตรวจจับแบรนด์น้ำดื่ม

result = client.run_workflow(  # เรียกใช้ Workflow บน Roboflow ผ่าน client และเก็บผลลัพธ์ที่ได้รับไว้ในตัวแปร result
    workspace_name="ninas-workspace-fwkqy",  # ระบุชื่อ Workspace ที่จัดเก็บโปรเจกต์และ Workflow บน Roboflow

    workflow_id=(  # กำหนดรหัส Workflow ที่ต้องการเรียกใช้งาน
        "smart-product-finder-v2-5-yolo11n-t1-"  # ระบุส่วนแรกของชื่อ Workflow ที่ใช้กับโมเดล YOLOv11
        "vsmart-product-finder-v2-5-yolo11n-t1-logic"  # ระบุส่วนที่สองของชื่อ Workflow ซึ่งต่อกับข้อความบรรทัดก่อนหน้า
    ),

    images={  # กำหนดข้อมูลภาพที่จะส่งเข้าไปประมวลผลใน Workflow
        "image": str(IMAGE_PATH)  # ระบุชื่อช่องรับภาพของ Workflow และแปลงตำแหน่งไฟล์ภาพเป็นข้อความด้วย str()
    },

    use_cache=True  # อนุญาตให้ใช้ข้อมูลที่แคชไว้เมื่อมีการเรียกประมวลผลซ้ำ เพื่อลดการประมวลผลซ้ำในกรณีที่ใช้ผลเดิมได้
)

# ==================================
# 5. DISPLAY RESULTS
# ==================================

print("\n===== SMART PRODUCT FINDER =====")  # แสดงหัวข้อผลลัพธ์ใน Terminal โดย \n ใช้สำหรับขึ้นบรรทัดใหม่ก่อนแสดงข้อความ

print(  # ใช้แสดงผลลัพธ์ที่ได้รับจาก Roboflow ใน Terminal
    json.dumps(  # แปลงข้อมูล result ให้เป็นข้อความรูปแบบ JSON เพื่อให้อ่านและตรวจสอบได้ง่าย
        result,  # ส่งข้อมูลผลลัพธ์จาก Workflow เข้าไปจัดรูปแบบ
        indent=4,  # กำหนดระยะเยื้องของข้อมูลแต่ละระดับให้ห่างกัน 4 ช่อง เพื่อให้อ่านง่าย
        ensure_ascii=False  # ป้องกันการแปลงตัวอักษรที่ไม่ใช่ ASCII เช่น ภาษาไทย ให้กลายเป็นรหัส Unicode Escape
    )
)

print("\nDetection completed!")  # แสดงข้อความแจ้งว่ากระบวนการตรวจจับเสร็จสิ้นแล้ว โดย \n ใช้ขึ้นบรรทัดใหม่
