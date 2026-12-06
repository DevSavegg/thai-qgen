# ภาคผนวก ง prompt ของระบบ

ภาคผนวกนี้แสดง prompt หลักที่ระบบส่งให้ model สคริปต์สร้างเอกสารดึงข้อความของ prompt มาจากค่าคงที่ใน package `qgen` ทุกครั้งที่สร้างเอกสาร ข้อความในภาคผนวกจึงตรงกับโค้ดฉบับที่อยู่ใน repository ชื่อเหนือ prompt แต่ละรายการคือชื่อ module และชื่อค่าคงที่ในโค้ด

prompt ทุกรายการเขียนเป็นภาษาอังกฤษ ส่วนข้อความบทเรียนและคำถามที่ส่งไปพร้อม prompt เป็นภาษาไทยหรือภาษาอังกฤษตามบทเรียน prompt ที่สั่งให้ model ตอบเป็น JSON ใช้คู่กับ JSON schema ที่ส่งไปในคำขอเดียวกัน ชื่อฟิลด์ในวงเล็บแบบ `reasoning` จึงตรงกับชื่อฟิลด์ใน schema

## ง.1 prompt ของ generator

`qgen.prompts.FULL_SYSTEM_PROMPT` คือ system prompt ของ prompt เต็มสำหรับคำถามแบบคำตอบเดียวที่มี 4 ตัวเลือก ระบบใช้ prompt นี้กับ generator ค่าเริ่มต้นและ baseline ข้อความของ prompt คงที่ทุกครั้งที่เรียก Ollama จึงใช้ผลการประมวลผลส่วนต้นที่เหมือนกันซ้ำได้ ส่วนข้อความของผู้ใช้ที่ตามมาเรียงชื่อบทเรียน หัวข้อ และข้อความจาก chunk ไว้ก่อน แล้วจึงต่อด้วยคำขอว่าต้องการคำถามกี่ข้อและแต่ละข้ออยู่ระดับใด

<!-- prompt: qgen.prompts.FULL_SYSTEM_PROMPT -->

`qgen.prompts.SHORT_SYSTEM_PROMPT` คือ system prompt ของ prompt สั้นที่ใช้กับ model ที่ fine-tune แล้ว prompt นี้ระบุเพียงงานและฟิลด์ของคำตอบ เพราะ model เรียนกฎการเขียนคำถามจากข้อมูลฝึกตามบทที่ 8

<!-- prompt: qgen.prompts.SHORT_SYSTEM_PROMPT -->

คำถามแบบเลือกได้หลายคำตอบ คำถามแบบถูกหรือผิด และชุดคำถามแบบสถานการณ์ใช้ template แยกของแต่ละประเภทใน module เดียวกัน ได้แก่ `MULTI_SYSTEM_TEMPLATE`, `TRUE_FALSE_SYSTEM_TEMPLATE`, `SCENARIO_SYSTEM_TEMPLATE` และ `SCENARIO_QUESTION_TEMPLATE` template เหล่านี้กำหนดกฎเฉพาะของแต่ละประเภท ภาคผนวกนี้แสดงเฉพาะ prompt ของคำถามแบบคำตอบเดียวเพื่อไม่ให้ยาวเกินไป ข้อความเต็มของ template อื่นอยู่ใน module เดียวกัน

## ง.2 prompt ของ checker

`qgen.checks.VERIFIER_SYSTEM_PROMPT` ใช้กับการตรวจแบบเห็น chunk ของคำถามแบบคำตอบเดียว checker ตัดสินตัวเลือกทีละตัวว่าบทเรียนรองรับหรือไม่ แล้วเลือกตัวเลือกที่บทเรียนรองรับมากที่สุด ระบบนำผลนี้ไปตัดสินการตรวจ `answerable` และ `single_answer`

<!-- prompt: qgen.checks.VERIFIER_SYSTEM_PROMPT -->

`qgen.checks.TRUE_FALSE_VERIFIER_PROMPT` ใช้กับการตรวจแบบเห็น chunk ของคำถามแบบถูกหรือผิด checker ตัดสินข้อความเป็น 4 ค่า ได้แก่ true, false, partly_true และ not_in_excerpt

<!-- prompt: qgen.checks.TRUE_FALSE_VERIFIER_PROMPT -->

prompt 3 รายการถัดไปใช้กับการตรวจแบบไม่เห็น chunk ของคำถามแต่ละประเภท checker ตอบคำถามจากความรู้ทั่วไปพร้อมระดับความมั่นใจ และบอกว่าผู้เรียนที่ไม่มีบทเรียนอยู่ตรงหน้าเข้าใจคำถามได้หรือไม่ ระบบนำผลนี้ไปตัดสินการตรวจ `needs_lesson` และ `standalone`

`qgen.checks.CLOSED_BOOK_SYSTEM_PROMPT`

<!-- prompt: qgen.checks.CLOSED_BOOK_SYSTEM_PROMPT -->

`qgen.checks.MULTI_CLOSED_BOOK_PROMPT`

<!-- prompt: qgen.checks.MULTI_CLOSED_BOOK_PROMPT -->

`qgen.checks.TRUE_FALSE_CLOSED_BOOK_PROMPT`

<!-- prompt: qgen.checks.TRUE_FALSE_CLOSED_BOOK_PROMPT -->

## ง.3 prompt ของการตรวจชุดคำถามแบบสถานการณ์

ระบบตรวจชุดคำถามแบบสถานการณ์เพิ่มอีก 3 รายการที่ใช้ checker ได้แก่ `GROUNDED_PROMPT` ซึ่งตรวจว่าสิ่งที่สถานการณ์อธิบายตรงกับบทเรียน โดยยอมให้สถานการณ์สมมติชื่อคน สถานที่ และตัวเลขขึ้นเอง `USES_SCENARIO_PROMPT` ให้ checker ตอบคำถามจากบทเรียนโดยไม่เห็นสถานการณ์ เพื่อตรวจว่าคำถามต้องใช้สถานการณ์ในการตอบ และ `LEAK_PROMPT` ตรวจว่าสถานการณ์ไม่ได้บอกคำตอบของคำถามไว้ตรง ๆ

<!-- prompt: qgen.scenario_checks.GROUNDED_PROMPT -->

<!-- prompt: qgen.scenario_checks.USES_SCENARIO_PROMPT -->

<!-- prompt: qgen.scenario_checks.LEAK_PROMPT -->

## ง.4 prompt ของ OCR

`qgen.ocr.TYPHOON_OCR_PROMPT` คือ prompt ที่ส่งไปพร้อมภาพของหน้า PDF แต่ละหน้าเมื่อใช้ Typhoon OCR ส่วน model ประมวลผลภาพทั่วไปได้รับ `PLAIN_OCR_PROMPT` ซึ่งสั้นกว่า หลังได้คำตอบ ระบบตัดคำบรรยายภาพและเลขหน้าออก แล้วแปลงตาราง HTML เป็นแถวข้อความ

<!-- prompt: qgen.ocr.TYPHOON_OCR_PROMPT -->
