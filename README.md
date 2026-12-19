# ForceFeedbackTUI

อุปกรณ์ haptic แบบจับได้ (tangible) สำหรับงานวิจัยการจำลองงานเสี่ยงสูง เริ่มจากด้ามจับ 2 แกนแบบ five-bar บนโต๊ะ พื้นที่ใช้งาน 60×60 ซม. แรงป้อนกลับ 10 N เพื่อทดสอบ force feedback และการอ่านมุม ก่อนจะดัดแปลงเป็นไม้ชักฟิวส์และเพิ่มแกนยกขึ้นลงในภายหลัง แนวคิดตั้งต้นจาก Łącki & Rossa (2020) และ Hapkit 3.0

![ภาพรวมเฟส 1](docs/img/assembly_iso.jpg)

## เฟส 1: มอเตอร์ RS-775 กับ capstan (งบไม่เกิน 5,000 บาท)
- มอเตอร์ DC 24V 3,500 rpm สองตัว ทดด้วยสายพันดรัม (capstan) 18:1 ไม่มี backlash และหมุนย้อนจากมือได้ (backdrivable)
- **โครงสร้างพิมพ์ 3D ด้วย PLA ทั้งหมด** รวมแขนและด้ามจับ ทุกจุดต่อทำขนาดตรงกับวัสดุจริง (อลูมิเนียมโปรไฟล์ 20×20, ท่อ PVC 1 นิ้ว) จุดไหนต้องการแข็งแรงขึ้นเปลี่ยนเฉพาะชิ้นนั้นได้
- อ่านมุมด้วย encoder แม่เหล็ก MT6701 ที่เพลาข้อต่อฐาน
- คุมด้วย ESP32 กับไดรเวอร์ BTS7960 (ยังไม่ได้เขียนเฟิร์มแวร์)
- ถ้าใช้ได้ดี ค่อยเปลี่ยนเป็นมอเตอร์ BLDC แบบ gimbal (GM5208) ซึ่งลื่นกว่า

## ในนี้มีอะไร
| ที่ | อะไร |
|---|---|
| [DESIGN.md](DESIGN.md) | บันทึกการออกแบบระบบ: ขนาดแขน แรงบิด เทียบมอเตอร์ งบประมาณ ความปลอดภัย |
| [cad/ASSEMBLY.md](cad/ASSEMBLY.md) | **คู่มือประกอบ** พร้อมภาพ render การตั้งค่าพิมพ์รายชิ้น รายการของที่ต้องซื้อ ตารางเปลี่ยนชิ้นพิมพ์เป็นวัสดุจริง และผลตรวจจากโมเดล |
| [cad/versions/r6](cad/versions/r6/README.md) | **ไฟล์รุ่นปัจจุบัน** STL 22 แบบ ผลตรวจ แบบรายชิ้น และไฟล์ ZIP (STL เปิดดูเป็น 3D บน GitHub ได้) |
| [cad/desk](cad/desk/README.md) | **สาย d รุ่น d14** เครื่องตั้งโต๊ะแนวตั้ง 3 แกน กลไกอยู่ในกล่อง หมุนทั้งเสาด้วยมอเตอร์ตัวที่สาม มือจับบนข้อต่อหมุน 3 แกนที่มี encoder ใช้เป็นเมาส์ 3 มิติที่อ่านทิศได้ (ยังไม่ได้พิมพ์) |
| [cad/versions](cad/versions/README.md) | ตารางรุ่นและสิ่งที่เปลี่ยนในแต่ละรุ่น |
| [cad/DESIGN_LOG.md](cad/DESIGN_LOG.md) | เหตุผลของการเปลี่ยนแบบแต่ละรุ่น |
| [cad/base_plate_drill.svg](cad/base_plate_drill.svg) | แบบเจาะแผ่นฐาน 1:1 |
| [cad/parts.py](cad/parts.py) [cad/build.py](cad/build.py) [cad/checks.py](cad/checks.py) | สคริปต์สร้างชิ้นส่วนจากพารามิเตอร์ และตรวจการชน การพิมพ์ และความเค้น |
| [cad/render_blender.py](cad/render_blender.py) | สคริปต์ render ด้วย Blender |
| [sim/](sim/) | จำลองจลนศาสตร์ five-bar หาขนาดแขน คำนวณ capstan |
| [docs/sim](docs/sim/README.md) | หน้าเว็บทุกหน้าที่ทำระหว่างออกแบบ เช่นหน้าลองจับ gimbal และภาพทางเดินสาย capstan เก็บทุกรุ่น |

## รัน
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
```bash
cd cad && ../.venv/bin/python build.py
```
```bash
/Applications/Blender.app/Contents/MacOS/Blender -b -P cad/render_blender.py
```

> ทุกผลตรวจมาจากโมเดล แบบยังไม่ได้ slice พิมพ์ หรือประกอบจริง ขนาดของมอเตอร์ บอร์ด encoder และลูกบอลรองใต้ด้ามมาจากหน้าร้าน ต้องวัดของจริงก่อน ดู [cad/ASSEMBLY.md](cad/ASSEMBLY.md)
