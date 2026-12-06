# ภาคผนวก ง prompt ของระบบ

ภาคผนวกนี้แสดง prompt หลักที่ระบบส่งให้ model ข้อความของ prompt มาจากค่าคงที่ใน package `qgen` ซึ่งเป็นโค้ด Python ของ pipeline โดยสคริปต์สร้างเอกสารดึงข้อความเหล่านี้ใหม่ทุกครั้งที่สร้างเอกสาร ข้อความในภาคผนวกจึงตรงกับโค้ดฉบับที่อยู่ใน repository ซอร์สโค้ดของระบบเสมอ ชื่อที่อยู่เหนือ prompt แต่ละรายการคือชื่อ module และชื่อค่าคงที่ในโค้ด คำศัพท์เฉพาะ เช่น generator, checker, chunk และ baseline มีความหมายตามอภิธานศัพท์ในภาคผนวก ก

prompt ทุกรายการเขียนเป็นภาษาอังกฤษ ส่วนข้อความบทเรียนและคำถามที่ส่งไปพร้อม prompt เป็นภาษาไทยหรือภาษาอังกฤษตามภาษาของบทเรียน prompt ที่กำหนดให้ model ตอบเป็น JSON ใช้คู่กับ JSON schema ที่ส่งไปในคำขอเดียวกัน ชื่อฟิลด์ที่ prompt อ้างถึง เช่น `reasoning` จึงตรงกับชื่อฟิลด์ใน schema

## ง.1 prompt ของ generator

`qgen.prompts.FULL_SYSTEM_PROMPT` คือ system prompt ของ prompt เต็มสำหรับคำถามแบบคำตอบเดียวที่มี 4 ตัวเลือก ระบบใช้ prompt นี้กับ generator ค่าเริ่มต้นและกับ baseline ข้อความของ prompt นี้คงที่ทุกครั้งที่เรียก Ollama ดังนั้น Ollama จึงนำผลการประมวลผลส่วนต้นของคำขอที่เหมือนกันกลับมาใช้ซ้ำได้ ข้อความในบทบาทผู้ใช้ (user message) ที่ส่งตามมาเรียงชื่อบทเรียน หัวข้อ และข้อความจาก chunk ไว้ก่อน แล้วจึงต่อด้วยคำขอที่ระบุจำนวนคำถาม รวมทั้งระดับ Bloom และระดับความยากของแต่ละข้อ

<!-- prompt: qgen.prompts.FULL_SYSTEM_PROMPT -->

`qgen.prompts.SHORT_SYSTEM_PROMPT` คือ system prompt ของ prompt สั้นที่ใช้กับ model ที่ fine-tune แล้ว prompt นี้ระบุเพียงงานที่ต้องทำและฟิลด์ของคำตอบ เนื่องจาก model ได้เรียนรู้กฎการเขียนคำถามจากข้อมูลฝึกตามบทที่ 8 แล้ว

<!-- prompt: qgen.prompts.SHORT_SYSTEM_PROMPT -->

คำถามแบบเลือกได้หลายคำตอบ คำถามแบบถูกหรือผิด และชุดคำถามแบบสถานการณ์ใช้ template แยกตามประเภทซึ่งอยู่ใน module เดียวกัน ได้แก่ `MULTI_SYSTEM_TEMPLATE`, `TRUE_FALSE_SYSTEM_TEMPLATE`, `SCENARIO_SYSTEM_TEMPLATE` และ `SCENARIO_QUESTION_TEMPLATE` template เหล่านี้กำหนดกฎเฉพาะของแต่ละประเภท ภาคผนวกนี้แสดงเฉพาะ prompt ของคำถามแบบคำตอบเดียวเพื่อจำกัดความยาวของเอกสาร ข้อความเต็มของ template อื่นอยู่ใน module เดียวกัน

## ง.2 prompt ของ checker

`qgen.checks.VERIFIER_SYSTEM_PROMPT` ใช้กับการตรวจแบบเห็น chunk ของคำถามแบบคำตอบเดียว checker ตัดสินตัวเลือกทีละตัวว่าบทเรียนรองรับหรือไม่ แล้วเลือกตัวเลือกที่บทเรียนรองรับมากที่สุด ระบบนำผลนี้ไปตัดสินการตรวจ `answerable` และ `single_answer`

<!-- prompt: qgen.checks.VERIFIER_SYSTEM_PROMPT -->

`qgen.checks.TRUE_FALSE_VERIFIER_PROMPT` ใช้กับการตรวจแบบเห็น chunk ของคำถามแบบถูกหรือผิด checker ตัดสินข้อความเป็นค่าใดค่าหนึ่งจาก 4 ค่า ได้แก่ true, false, partly_true และ not_in_excerpt

<!-- prompt: qgen.checks.TRUE_FALSE_VERIFIER_PROMPT -->

prompt 3 รายการถัดไปใช้กับการตรวจแบบไม่เห็น chunk ของคำถามแต่ละประเภท checker ตอบคำถามจากความรู้ทั่วไปพร้อมระบุระดับความมั่นใจ และระบุว่าผู้เรียนที่ไม่มีบทเรียนอยู่ตรงหน้าสามารถเข้าใจคำถามได้หรือไม่ ระบบนำผลนี้ไปตัดสินการตรวจ `needs_lesson` และ `standalone`

`qgen.checks.CLOSED_BOOK_SYSTEM_PROMPT`

<!-- prompt: qgen.checks.CLOSED_BOOK_SYSTEM_PROMPT -->

`qgen.checks.MULTI_CLOSED_BOOK_PROMPT`

<!-- prompt: qgen.checks.MULTI_CLOSED_BOOK_PROMPT -->

`qgen.checks.TRUE_FALSE_CLOSED_BOOK_PROMPT`

<!-- prompt: qgen.checks.TRUE_FALSE_CLOSED_BOOK_PROMPT -->

## ง.3 prompt ของการตรวจชุดคำถามแบบสถานการณ์

ชุดคำถามแบบสถานการณ์มีการตรวจเพิ่มเติมอีก 3 รายการซึ่งใช้ checker ได้แก่ `GROUNDED_PROMPT` ซึ่งตรวจว่าสิ่งที่สถานการณ์บรรยายสอดคล้องกับบทเรียน โดยอนุญาตให้สถานการณ์สมมติชื่อบุคคล สถานที่ และตัวเลขขึ้นเองได้ `USES_SCENARIO_PROMPT` ซึ่งให้ checker ตอบคำถามจากบทเรียนโดยไม่เห็นสถานการณ์ เพื่อตรวจว่าคำถามต้องอาศัยสถานการณ์ในการตอบ และ `LEAK_PROMPT` ซึ่งตรวจว่าสถานการณ์ไม่ได้เปิดเผยคำตอบของคำถามไว้โดยตรง

`qgen.scenario_checks.GROUNDED_PROMPT`

<!-- prompt: qgen.scenario_checks.GROUNDED_PROMPT -->

`qgen.scenario_checks.USES_SCENARIO_PROMPT`

<!-- prompt: qgen.scenario_checks.USES_SCENARIO_PROMPT -->

`qgen.scenario_checks.LEAK_PROMPT`

<!-- prompt: qgen.scenario_checks.LEAK_PROMPT -->

## ง.4 prompt ของ OCR

`qgen.ocr.TYPHOON_OCR_PROMPT` คือ prompt ที่ระบบส่งไปพร้อมภาพของหน้า PDF แต่ละหน้าเมื่อใช้ Typhoon OCR ซึ่งเป็น model สำหรับ OCR (การอ่านข้อความจากภาพ) ส่วน model ประมวลผลภาพทั่วไปได้รับ `PLAIN_OCR_PROMPT` ซึ่งสั้นกว่า หลังได้รับคำตอบ ระบบตัดคำบรรยายภาพและเลขหน้าออก แล้วแปลงตาราง HTML เป็นแถวข้อความ

<!-- prompt: qgen.ocr.TYPHOON_OCR_PROMPT -->
