# d6 (เปลือกและฐานใหม่ วัสดุ PLA)

สถานะ: ตรวจจากโมเดลแล้ว ยังไม่ได้ slice ยังไม่ได้พิมพ์ และยังไม่ได้สั่งตัดเหล็ก คำอธิบาย ผลตรวจ และลำดับประกอบอยู่ใน [README ของสาย d](../../README.md) เหตุผลของการเปลี่ยนอยู่ใน [DESIGN_LOG](../../../DESIGN_LOG.md)

เทียบกับ d5: กลไกเหมือนเดิม เปลี่ยน STL 5 ไฟล์ (`chassis_front`, `tower_cover`, `pedestal`, `base_tray`, `base_lid`) เพิ่ม 2 ไฟล์ (`base_skirt`, `estop_cup`) อีก 25 ไฟล์เหมือน d5 ทุกไบต์ แผ่นเหล็กเล็กลงและรูย้าย ใช้แผ่นของ d5 ไม่ได้

| ไฟล์ | คืออะไร |
|---|---|
| [stl](stl/) | STL 32 แบบ วางในท่าพิมพ์แล้ว |
| [ballast_plate.svg](ballast_plate.svg) | แบบตัดแผ่นเหล็ก 1:1 หน่วยมิลลิเมตร สำหรับร้านตัดเลเซอร์ |
| [ballast_plate_steel.stl](ballast_plate_steel.stl) | โมเดลแผ่นเหล็กพร้อมรูผาย |
| [checks.json](checks.json) | ผลตรวจทุกรายการ |
| [img](img/) | ภาพ render จากโมเดลรุ่นนี้ |
| [src](src/) | สคริปต์ที่สร้างไฟล์รุ่นนี้ |

![ภาพรวม d6](img/desk_assembly.jpg)

![ด้านหลัง](img/desk_rear.jpg)
