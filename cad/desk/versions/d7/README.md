# d7 (gimbal กลับด้าน วัสดุ PLA)

สถานะ: ตรวจจากโมเดลแล้ว ยังไม่ได้ slice ยังไม่ได้พิมพ์ และยังไม่ได้สั่งตัดเหล็ก คำอธิบาย ผลตรวจ และลำดับประกอบอยู่ใน [README ของสาย d](../../README.md) เหตุผลของการเปลี่ยนอยู่ใน [DESIGN_LOG](../../../DESIGN_LOG.md)

เทียบกับ d6: gimbal ย้ายไปหลังระนาบแขน แขนยาวขึ้นเป็น 200 และ 280 มม. เสาตั้งเฉียง 26° บนฐานและหมุน ±30° เปลี่ยน STL 11 ไฟล์ (`a_yoke`, `base_lid`, `chassis_front`, `chassis_rear`, `distal_lower`, `distal_upper`, `pedestal`, `proximal`, `sector_lower`, `sector_upper`, `yaw_sector`) อีก 21 ไฟล์เหมือน d6 ทุกไบต์ แผ่นเหล็กเหมือน d6

| ไฟล์ | คืออะไร |
|---|---|
| [stl](stl/) | STL 32 แบบ วางในท่าพิมพ์แล้ว |
| [ballast_plate.svg](ballast_plate.svg) | แบบตัดแผ่นเหล็ก 1:1 หน่วยมิลลิเมตร สำหรับร้านตัดเลเซอร์ |
| [ballast_plate_steel.stl](ballast_plate_steel.stl) | โมเดลแผ่นเหล็กพร้อมรูผาย |
| [checks.json](checks.json) | ผลตรวจทุกรายการ |
| [img](img/) | ภาพ render จากโมเดลรุ่นนี้ |
| [src](src/) | สคริปต์ที่สร้างไฟล์รุ่นนี้ |

![มองจากฝั่งผู้ใช้](img/desk_side.jpg)

![มองจากด้านบน](img/desk_top.jpg)
