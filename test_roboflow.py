
import os  # เรียกใช้ Library os เพื่อจัดการข้อมูลจากระบบปฏิบัติการ

import json  # เรียกใช้ Library json สำหรับจัดการและจัดรูปแบบข้อมูล JSON

from pathlib import Path  # นำเข้า Path เพื่อจัดการเส้นทางไฟล์และโฟลเดอร์

from inference_sdk import (  # นำเข้าเครื่องมือจาก Roboflow SDK สำหรับเชื่อมต่อและประมวลผลภาพ
    InferenceHTTPClient,  # คลาสสำหรับสร้างตัวเชื่อมต่อระหว่าง Python กับ Roboflow API
    InferenceConfiguration  # คลาสสำหรับกำหนดรูปแบบการตั้งค่าการเชื่อมต่อ
)

# 1. API KEY

API_KEY = os.getenv("ROBOFLOW_API_KEY")  # อ่านค่า API Key จาก Environment Variable ที่ตั้งไว้ในระบบ แล้วเก็บไว้ในตัวแปร API_KEY

if not API_KEY:  # ตรวจสอบว่ามี API Key หรือไม่ หากไม่มีจะทำงานภายในเงื่อนไขนี้
    raise ValueError("ไม่พบ ROBOFLOW_API_KEY")  # แจ้งข้อผิดพลาดและหยุดโปรแกรมเมื่อไม่พบ API Key

# 2. IMAGE PATH

BASE_DIR = Path(__file__).resolve().parent  # ค้นหาตำแหน่งโฟลเดอร์ที่เก็บไฟล์ Python ปัจจุบัน และเก็บไว้ใน BASE_DIR

IMAGE_PATH = (  # สร้างเส้นทางไปยังไฟล์ภาพที่ต้องการนำไปตรวจจับ
    BASE_DIR / "dataset" / "raw_images"  # ระบุตำแหน่งโฟลเดอร์ dataset และ raw_images ต่อจากโฟลเดอร์หลักของโปรเจกต์
    / "aura_left_001.jpg"  # ระบุชื่อไฟล์ภาพ Aura ที่ต้องการนำไปทดสอบ
)

if not IMAGE_PATH.exists():  # ตรวจสอบว่าไฟล์ภาพที่ระบุมีอยู่จริงหรือไม่
    raise FileNotFoundError(f"ไม่พบภาพ: {IMAGE_PATH}")  # แจ้งข้อผิดพลาดพร้อมแสดงตำแหน่งไฟล์ หากไม่พบภาพ

# 3. CONNECT ROBOFLOW

client = InferenceHTTPClient(  # สร้างตัวเชื่อมต่อชื่อ client เพื่อใช้ติดต่อกับ Roboflow
    api_url="https://serverless.roboflow.com",  # กำหนด URL ของ Server ที่ให้บริการประมวลผลภาพของ Roboflow
    api_key=API_KEY  # ส่ง API Key เพื่อยืนยันตัวตนในการเข้าใช้งาน Roboflow
).configure(  # เรียกใช้ configure() เพื่อกำหนดการตั้งค่าการเชื่อมต่อ
    InferenceConfiguration(  # สร้างการตั้งค่าสำหรับ Inference Client
        api_key_transport="header"  # กำหนดให้ส่ง API Key ผ่าน HTTP Header
    )
)

# 4. RUN WORKFLOW

print("Connecting to Roboflow...")  # แสดงข้อความแจ้งว่ากำลังเชื่อมต่อกับ Roboflow ใน Terminal

print("Detecting water bottle brands...")  # แสดงข้อความแจ้งว่ากำลังเริ่มกระบวนการตรวจจับแบรนด์น้ำดื่ม

result = client.run_workflow(  # เรียกใช้งาน Workflow บน Roboflow และเก็บผลลัพธ์ที่ได้รับไว้ในตัวแปร result
    workspace_name="ninas-workspace-fwkqy",  # ระบุชื่อ Workspace ที่จัดเก็บโปรเจกต์บน Roboflow
    workflow_id=(  # ระบุรหัส Workflow ที่ต้องการเรียกใช้งาน
        "smart-product-finder-v2-3-rfdetr-small-t1-"  # ระบุส่วนแรกของชื่อ Workflow ที่ใช้กับโมเดล RF-DETR Small
        "vsmart-product-finder-v2-3-rfdetr-small-t1-logic"  # ระบุส่วนที่สองของชื่อ Workflow ซึ่งจะนำมาต่อกับข้อความบรรทัดก่อนหน้า
    ),
    images={  # กำหนดข้อมูลภาพที่จะส่งเข้าไปประมวลผลใน Workflow
        "image": str(IMAGE_PATH)  # ระบุชื่อช่องรับภาพของ Workflow และแปลงตำแหน่งไฟล์ภาพเป็นข้อความด้วย str()
    },
    use_cache=True  # อนุญาตให้ใช้ข้อมูลที่แคชไว้เมื่อมีการเรียกประมวลผลซ้ำและสามารถใช้ผลเดิมได้
)

# 5. SHOW RESULT

print("\n===== SMART PRODUCT FINDER =====")  # แสดงหัวข้อผลลัพธ์ใน Terminal โดย \n ใช้สำหรับขึ้นบรรทัดใหม่ก่อนแสดงข้อความ

print(json.dumps(  # แสดงผลลัพธ์ที่ได้รับจาก Roboflow โดยจัดให้อยู่ในรูปแบบ JSON
    result,  # นำข้อมูลผลการตรวจจับที่เก็บไว้ในตัวแปร result มาแสดง
    indent=4,  # กำหนดระยะเยื้องของข้อมูลแต่ละระดับ 4 ช่อง เพื่อให้อ่านง่าย
    ensure_ascii=False  # ป้องกันไม่ให้ตัวอักษรที่ไม่ใช่ ASCII เช่น ภาษาไทย ถูกแปลงเป็นรหัส Unicode Escape
))  # ปิดคำสั่ง json.dumps() และ print()

print("\nDetection completed!")  # แสดงข้อความแจ้งว่าการตรวจจับเสร็จสิ้นแล้ว โดย \n ใช้ขึ้นบรรทัดใหม่