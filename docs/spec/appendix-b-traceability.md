# ภาคผนวก ข การสืบย้อนความต้องการ

ภาคผนวกนี้จับคู่ความต้องการทุกข้อในบทที่ 3 กับองค์ประกอบของระบบที่รับผิดชอบ หลักฐานที่ใช้ยืนยัน และสถานะของหลักฐาน ณ วันที่จัดทำเอกสาร ตารางที่ ข.1 ครอบคลุมความต้องการเชิงหน้าที่ ตารางที่ ข.2 ครอบคลุมความต้องการด้านส่วนต่อประสานภายนอก ตารางที่ ข.3 ครอบคลุมความต้องการที่ไม่ใช่เชิงหน้าที่ และตารางที่ ข.4 ครอบคลุมความต้องการด้านข้อมูล

path ของไฟล์ในภาคผนวกนี้เป็น path สัมพัทธ์จากรากของ repository ซอร์สโค้ดของระบบ ไฟล์ทดสอบที่ชื่อขึ้นต้นด้วย `test_` เป็นชุดทดสอบของ backend และอยู่ใน `backend/tests/` ไฟล์ทดสอบที่ชื่อลงท้ายด้วย `.test.ts` หรือ `.test.tsx` เป็นชุดทดสอบของ frontend และอยู่ใต้ `frontend/src/` ส่วนไฟล์ที่ชื่อลงท้ายด้วย `.md` เป็นรายงานผลการวัดและอยู่ใน `evaluation/reports/` module ของ pipeline อยู่ใน package `qgen` และ module ของ API server อยู่ใน package `qgen_api` ตามตารางที่ 5.1 ส่วนโฟลเดอร์ของ web app เช่น `theme`, `i18n` และ `shell` อยู่ใต้ `frontend/src/` ตามหัวข้อ 5.2 คำว่า router ในคอลัมน์องค์ประกอบหมายถึงกลุ่ม endpoint ของ API server เช่น router lessons คือกลุ่ม endpoint สำหรับจัดการบทเรียน สถานะในคอลัมน์สุดท้ายมี 4 ค่า ดังนี้

- **ทดสอบ** หมายถึงมีชุดทดสอบอัตโนมัติที่ตรวจพฤติกรรมตามความต้องการนั้น
- **รายงานผล** หมายถึงยืนยันด้วยตัวเลขจากรายงานผลการวัดในบทที่ 9
- **สาธิต** หมายถึงยืนยันด้วยการใช้งานระบบที่ติดตั้งตามบทที่ 10
- **ตรวจพินิจ** หมายถึงยืนยันด้วยการอ่านโค้ดหรือไฟล์ตั้งค่า เนื่องจากพฤติกรรมนั้นทดสอบอัตโนมัติได้ยากหรือยังไม่มีชุดทดสอบ

*ตารางที่ ข.1 การสืบย้อนความต้องการเชิงหน้าที่*

| รหัส | องค์ประกอบ | หลักฐาน | สถานะ |
|---|---|---|---|
| FR-LES-01 | `extract.py`, router lessons | `test_extract.py`, `test_api.py` | ทดสอบ |
| FR-LES-02 | `extract.py`, `text.py` | `test_extract.py`, `test_pdf_pages.py` | ทดสอบ |
| FR-LES-03 | `extract.py`, `ocr.py` | `test_pdf_pages.py` | ทดสอบ |
| FR-LES-04 | `extract.py` | `test_pdf_pages.py`, `test_api.py` | ทดสอบ |
| FR-LES-05 | `worker.py` task `extract`, หน้าคลังบทเรียน | `test_api.py`, `test_pdf_pages.py`, `LessonsPage.test.tsx`, `ComposerPage.test.tsx` | ทดสอบ |
| FR-LES-06 | `extract.py` | `test_extract.py` | ทดสอบ |
| FR-LES-07 | `limits.py` | `test_accounts.py` | ทดสอบ |
| FR-LES-08 | `text.py` | `test_text.py` | ทดสอบ |
| FR-LES-09 | `library.py` | `test_library.py`, `test_api.py` | ทดสอบ |
| FR-LES-10 | router lessons, หน้าคลังบทเรียน | `test_api.py`, `LessonsPage.test.tsx` | ทดสอบ |
| FR-LIB-01 | `text.py` | `test_text.py` | ทดสอบ |
| FR-LIB-02 | `text.py`, `library.py` | `test_text.py`, `test_library.py` | ทดสอบ |
| FR-LIB-03 | `library.py`, `retrieve.py` | `test_library.py`, `test_retrieve.py` | ทดสอบ |
| FR-LIB-04 | `retrieve.py` | `test_retrieve.py`, `retrieval.md` | ทดสอบ |
| FR-LIB-05 | `retrieve.py`, `rag.py` | `test_retrieve.py`, `test_rag.py` | ทดสอบ |
| FR-LIB-06 | `retrieve.py`, `rag.py`, `pipeline.py` | `test_retrieve.py`, `test_rag.py`, `test_pipeline.py` | ทดสอบ |
| FR-LIB-07 | router lessons, หน้าบทเรียน | `test_api.py`, `LessonPage.test.tsx`, `frontend/e2e/library.spec.ts` | ทดสอบ |
| FR-LIB-08 | `retrieve.py`, `library.py` | `test_retrieve.py`, `test_api.py` | ทดสอบ |
| FR-GEN-01 | `planner.py`, `rag.py` | `test_planner.py`, `test_rag.py` | ทดสอบ |
| FR-GEN-02 | `rag.py`, `pipeline.py` | `test_rag.py`, `test_pipeline.py` | ทดสอบ |
| FR-GEN-03 | `pipeline.py`, `presets.py` | `test_pipeline.py`, `test_api.py` | ทดสอบ |
| FR-GEN-04 | `schema.py`, `planner.py` | `test_question_types.py`, `test_pipeline_types.py` | ทดสอบ |
| FR-GEN-05 | `schema.py` | `test_question_types.py`, `test_schema.py` | ทดสอบ |
| FR-GEN-06 | `planner.py` | `test_planner.py` | ทดสอบ |
| FR-GEN-07 | `planner.py`, `schema.py` | `test_planner.py`, `test_schema.py` | ทดสอบ |
| FR-GEN-08 | `generate.py`, `schema.py` | `test_generate.py`, `test_schema.py` | ทดสอบ |
| FR-GEN-09 | `prompts.py` | `test_question_lang.py` | ทดสอบ |
| FR-GEN-10 | `prompts.py`, `checks.py` | `test_question_lang.py` | ทดสอบ |
| FR-GEN-11 | `scenarios.py`, `scenario_checks.py` | `test_scenarios.py`, `test_api_scenarios.py` | ทดสอบ |
| FR-GEN-12 | `forms.py` | `test_forms.py` | ทดสอบ |
| FR-GEN-13 | `pipeline.py`, `checks.py`, `presets.py` | `test_teacher.py` | ทดสอบ |
| FR-GEN-14 | `worker.py`, `library.py` | `test_api.py`, `test_accounts.py`, `test_library.py` | ทดสอบ |
| FR-GEN-15 | `events.py`, `lib/useJobStream.ts` | `test_teacher.py`, `useJobStream.test.tsx` | ทดสอบ |
| FR-GEN-16 | `presets.py`, หน้าสร้างชุดคำถาม | `ComposerPage.test.tsx` | ทดสอบ |
| FR-CHK-01 | `checks.py`, `ground.py` | `test_checks.py`, `test_ground.py` | ทดสอบ |
| FR-CHK-02 | `checks.py` | `test_checks.py`, `test_checks_types.py` | ทดสอบ |
| FR-CHK-03 | `checks.py` | `test_checks.py` | ทดสอบ |
| FR-CHK-04 | `checks.py` | `test_checks.py`, `test_checks_types.py` | ทดสอบ |
| FR-CHK-05 | `checks.py`, `embed.py` | `test_checks.py` | ทดสอบ |
| FR-CHK-06 | `pipeline.py` | `test_pipeline.py` | ทดสอบ |
| FR-CHK-07 | `pipeline.py` | `test_pipeline.py` | ทดสอบ |
| FR-CHK-08 | `pipeline.py` | `test_pipeline.py` | ทดสอบ |
| FR-CHK-09 | `ground.py` | `test_ground.py` | ทดสอบ |
| FR-CHK-10 | `checks.py`, `jobview.py` | `test_checks.py`, `test_api.py` | ทดสอบ |
| FR-CHK-11 | `pipeline.py` | `test_pipeline.py` | ทดสอบ |
| FR-REV-01 | `jobview.py`, หน้าชุดคำถาม | `test_api.py`, `SetPage.test.tsx`, `frontend/e2e/sets.spec.ts` | ทดสอบ |
| FR-REV-02 | `jobview.py`, หน้าชุดคำถาม | `SetPage.test.tsx`, `frontend/e2e/sets.spec.ts` | ทดสอบ |
| FR-REV-03 | `library.py`, `regenerate.py` | `test_api.py`, `test_library.py`, `test_regenerate.py` | ทดสอบ |
| FR-REV-04 | `library.py` | `test_api.py` | ทดสอบ |
| FR-REV-05 | `regenerate.py` | `test_regenerate.py`, `test_api.py` | ทดสอบ |
| FR-REV-06 | router items, `library.py` | `test_keep_reroll.py` | ทดสอบ |
| FR-REV-07 | `library.py` | `test_library.py`, `test_api.py` | ทดสอบ |
| FR-REV-08 | `worker.py` | `test_keep_reroll.py` | ทดสอบ |
| FR-REV-09 | `scenario_edits.py` | `test_api_scenarios.py` | ทดสอบ |
| FR-REV-10 | `inspector.py`, หน้ารายละเอียดการทำงาน | `test_api.py`, `InspectorPage.test.tsx` | ทดสอบ |
| FR-EXP-01 | `exports.py`, `quizexports.py`, `xlsx.py` | `test_api.py`, `test_teacher.py` | ทดสอบ |
| FR-EXP-02 | `exports.py` | `test_api.py` | ทดสอบ |
| FR-EXP-03 | `exports.py` | `test_api.py` | ทดสอบ |
| FR-EXP-04 | `exports.py` | `test_api.py` | ทดสอบ |
| FR-EXP-05 | `quizexports.py` | `test_api.py`, `test_teacher.py` | ทดสอบ |
| FR-PRA-01 | `practice.py` | `test_teacher.py` | ทดสอบ |
| FR-PRA-02 | `practice.py` | `test_teacher.py` | ทดสอบ |
| FR-PRA-03 | หน้าฝึกทำ | `PracticePage.test.tsx` | ทดสอบ |
| FR-PRA-04 | `practice.py` | `test_teacher.py` | ทดสอบ |
| FR-PRA-05 | `practice.py` | `test_teacher.py` | ทดสอบ |
| FR-PRA-06 | `practice.py`, หน้าฝึกทำ | `test_teacher.py`, `PracticePage.test.tsx` | ทดสอบ |
| FR-ACC-01 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-02 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-03 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-04 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-05 | `accounts.py` | การอ่านโค้ด | ตรวจพินิจ |
| FR-ACC-06 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-07 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-08 | `accounts.py`, `pages/AdminPage.tsx` | `test_accounts.py`, `AdminPage.test.tsx` | ทดสอบ |
| FR-ACC-09 | `limits.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-10 | `spaces.py`, `access.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-11 | `access.py` | `test_accounts.py` | ทดสอบ |
| FR-ACC-12 | `accounts.py`, `pages/AccountPage.tsx` | `test_accounts.py`, `AccountPage.test.tsx` | ทดสอบ |

ตามตารางที่ ข.1 ความต้องการเชิงหน้าที่ 77 ข้อจาก 78 ข้อมีชุดทดสอบอัตโนมัติแล้ว และอีก 1 ข้อยืนยันด้วยการตรวจพินิจ สำหรับความต้องการที่บทที่ 3 กำหนดวิธีทวนสอบเป็นการสาธิต เช่น การแสดงผลบนหน้าจอ เอกสารนี้ใช้ชุดทดสอบของหน้าจอและการทดสอบแบบ end-to-end (การทดสอบที่ควบคุม browser ให้ใช้งานระบบตั้งแต่ต้นจนจบ) เป็นหลักฐาน และภาพหน้าจอในหัวข้อ 7.5 แสดงผลของการใช้งานจริง

*ตารางที่ ข.2 การสืบย้อนความต้องการด้านส่วนต่อประสานภายนอก*

| รหัส | องค์ประกอบ | หลักฐาน | สถานะ |
|---|---|---|---|
| IR-01 | `spa.py`, web app | `test_spa.py`, `frontend/e2e/smoke.spec.ts`, `frontend/e2e/integration.spec.ts` ซึ่งรันบน Microsoft Edge ส่วน Google Chrome และ Mozilla Firefox ยังไม่มีการทดสอบอัตโนมัติ | ทดสอบ |
| IR-02 | `i18n`, `theme` | `theme/tokens.test.ts` และการอ่านโค้ด | ตรวจพินิจ |
| IR-03 | router ทั้ง 11 กลุ่ม, `schemas.py` | `test_contract.py` | ทดสอบ |
| IR-04 | `problems.py` | `test_contract.py`, `test_api.py` | ทดสอบ |
| IR-05 | `events.py`, `lib/useJobStream.ts` | `test_teacher.py`, `useJobStream.test.tsx` | ทดสอบ |
| IR-06 | middleware ใน `server.py` | `test_contract.py`, `test_api.py` | ทดสอบ |
| IR-07 | `llm.py`, `embed.py`, `ocr.py` | `test_llm.py`, `test_embed.py`, `test_ocr.py` | ทดสอบ |
| IR-08 | `quizexports.py`, `xlsx.py` | `test_api.py`, `test_teacher.py` | ทดสอบ |
| IR-09 | `loading.py` | `test_cli.py`, `test_text.py` | ทดสอบ |
| IR-10 | `remote.py`, `llm.py`, `embed.py`, `ocr.py` | `test_remote.py` | ทดสอบ |
| IR-11 | `remote.py`, `deploy/runpod` | `test_remote.py`, `test_deploy_runpod.py` | ทดสอบ |
| IR-12 | `remote.py` | `test_remote.py`, `test_health.py` | ทดสอบ |

*ตารางที่ ข.3 การสืบย้อนความต้องการที่ไม่ใช่เชิงหน้าที่*

| รหัส | องค์ประกอบ | หลักฐาน | สถานะ |
|---|---|---|---|
| NFR-01 | ทั้งระบบ | `checker_comparison.md`, `retrieval.md` | รายงานผล |
| NFR-02 | `pipeline.py`, `worker.py` | `speed_table.md` (บน RTX A6000 ใช้ 29.8 วินาทีต่อ job ผ่านเกณฑ์), `scorecard_quick.md` (บน RTX 4060 ใช้ 100 วินาทีต่อ job ไม่ผ่านเกณฑ์) | รายงานผล |
| NFR-03 | `retrieve.py` | `retrieval.md` | รายงานผล |
| NFR-04 | `retrieve.py` | `retrieval.md` | รายงานผล |
| NFR-05 | `worker.py` | `test_api.py` และการอ่านโค้ด | ตรวจพินิจ |
| NFR-06 | `text.py`, `prompts.py`, `checks.py` | `test_text.py`, `test_question_lang.py` | ทดสอบ |
| NFR-07 | `problems.py`, ข้อความบนหน้าจอ | การอ่านข้อความแสดงข้อผิดพลาดทุกรายการ | ตรวจพินิจ |
| NFR-08 | `glyph`, `theme`, `shell` | `MotionSwitch.test.tsx`, `shell.test.tsx`, `frontend/e2e/integration.spec.ts`, `frontend/e2e/smoke.spec.ts` | ทดสอบ |
| NFR-09 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| NFR-10 | `server.py` | `test_api.py` | ทดสอบ |
| NFR-11 | `server.py` | `test_accounts.py` | ทดสอบ |
| NFR-12 | ทั้งระบบ | การอ่านโค้ดและการตั้งค่า | ตรวจพินิจ |
| NFR-13 | `worker.py`, `library.py` | `test_api.py`, `test_accounts.py` | ทดสอบ |
| NFR-14 | `pipeline.py` | `test_pipeline.py` | ทดสอบ |
| NFR-15 | ชุดทดสอบทั้งหมด | `backend/tests`, `evaluation/tests`, `training/tests`, ชุดทดสอบของ frontend | ทดสอบ |
| NFR-16 | ทุก module ที่เขียนด้วยภาษา Python | การอ่านโค้ด | ตรวจพินิจ |
| NFR-17 | `pyproject.toml`, `frontend/package.json` | ขั้นตอนในบทที่ 10 และการสาธิต | สาธิต |
| NFR-18 | `.gitignore`, `.env.example` | การอ่านไฟล์ตั้งค่า | ตรวจพินิจ |

*ตารางที่ ข.4 การสืบย้อนความต้องการด้านข้อมูล*

| รหัส | องค์ประกอบ | หลักฐาน | สถานะ |
|---|---|---|---|
| FR-DAT-01 | `library.py` | `test_library.py` | ทดสอบ |
| FR-DAT-02 | `library.py` | `test_library.py` | ทดสอบ |
| FR-DAT-03 | `library.py` | `test_library.py` | ทดสอบ |
| FR-DAT-04 | `library.py` | `test_library.py`, `test_cli.py` | ทดสอบ |
| FR-DAT-05 | `accounts.py` | การอ่านโค้ด | ตรวจพินิจ |
| FR-DAT-06 | `accounts.py` | `test_accounts.py` | ทดสอบ |
| FR-DAT-07 | `spaces.py` | `test_accounts.py` | ทดสอบ |
| FR-DAT-08 | router lessons | การอ่านโค้ด | ตรวจพินิจ |

ความต้องการ FR-DAT-05 กำหนดวิธีทวนสอบเป็นการทดสอบ แต่ยังไม่มีชุดทดสอบที่ตรวจการลบบันทึกการเข้าสู่ระบบที่เก่ากว่า 30 วัน คณะผู้จัดทำจึงยืนยันข้อนี้ด้วยการอ่านโค้ด และกำหนดให้การเพิ่มชุดทดสอบสำหรับข้อนี้เป็นงานที่ต้องดำเนินการต่อ
