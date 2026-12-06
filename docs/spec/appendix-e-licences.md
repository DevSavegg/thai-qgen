# ภาคผนวก จ สัญญาอนุญาต

ซอร์สโค้ดของระบบเผยแพร่ภายใต้สัญญาอนุญาต MIT ตามไฟล์ `LICENSE` ที่รากของ repository ซอร์สโค้ดของระบบ โดยระบุผู้ถือลิขสิทธิ์เป็น Thai-QGen contributors ตำแหน่งไฟล์และโฟลเดอร์ทั้งหมดในภาคผนวกนี้อ้างอิงจากรากของ repository ดังกล่าว สัญญาอนุญาต MIT ครอบคลุมเฉพาะโค้ด ส่วนข้อมูล model และฟอนต์ที่ระบบใช้ยังคงอยู่ภายใต้สัญญาอนุญาตของเจ้าของแต่ละราย ตามตารางที่ จ.1 ถึงตารางที่ จ.5 ข้อมูลสัญญาอนุญาตของชุดข้อมูลและ model ตรวจสอบจาก dataset card และ model card บน Hugging Face ส่วนสัญญาอนุญาตของไลบรารีตรวจสอบจาก metadata ของ package ที่ติดตั้งในสภาพแวดล้อมของระบบ คำศัพท์เฉพาะในภาคผนวกนี้ เช่น generator, checker, teacher model และ embedding มีความหมายตามอภิธานศัพท์ในภาคผนวก ก

*ตารางที่ จ.1 สัญญาอนุญาตของชุดข้อมูล*

| ชุดข้อมูล | ส่วนที่ระบบใช้ | สัญญาอนุญาต | การเผยแพร่ใน repository |
|---|---|---|---|
| บทความ Wikipedia ภาษาไทยและภาษาอังกฤษ | บทเรียนทดสอบ 40 บทเรียน และย่อหน้าที่ใช้สร้างข้อมูล fine-tune | CC BY-SA 4.0 | บทเรียนทดสอบอยู่ใน repository และไฟล์บทเรียนแต่ละไฟล์ระบุ URL ต้นทางและสัญญาอนุญาต |
| SciQ (`allenai/sciq`) | train split สำหรับข้อมูล fine-tune และ test split สำหรับวัดความทับซ้อนกับคำถามอ้างอิง | CC BY-NC 3.0 | repository มีข้อความสั้นบางส่วนจาก SciQ ในชุดทดสอบของโค้ดและใน data card (เอกสารอธิบายชุดข้อมูลฝึก) โดยระบุแหล่งที่มาไว้ |
| iapp_wiki_qa_squad (`iapp/iapp_wiki_qa_squad`) | validation split สำหรับวัดการค้นคืนภาษาไทย | MIT | ไม่มี สคริปต์วัดผลดาวน์โหลดจาก Hugging Face เมื่อรัน |
| SQuAD 1.1 (`rajpurkar/squad`) | validation split สำหรับวัดการค้นคืนภาษาอังกฤษ | CC BY-SA 4.0 | ไม่มี สคริปต์วัดผลดาวน์โหลดจาก Hugging Face เมื่อรัน |
| คำถามที่ teacher model เขียน | แถวของชุดข้อมูล fine-tune รุ่นที่ 2 (หัวข้อ 8.2) | ตามเงื่อนไขการใช้บริการ DeepSeek Open Platform ซึ่งอนุญาตให้นำผลลัพธ์ไปฝึก model อื่น และตามสัญญาอนุญาตของย่อหน้าต้นทาง | ไม่มี |

SciQ อนุญาตเฉพาะการใช้งานที่ไม่ใช่เชิงพาณิชย์ ข้อมูล fine-tune และน้ำหนักของ model ที่ fine-tune แล้วทั้ง 2 รุ่นจึงใช้ได้เฉพาะงานที่ไม่ใช่เชิงพาณิชย์ คณะผู้จัดทำไม่เผยแพร่ทั้งข้อมูลฝึกและไฟล์ GGUF ของ model ที่ fine-tune แล้ว ผู้ที่ต้องการใช้ต้องสร้างขึ้นใหม่ตามขั้นตอนในบทที่ 8 นอกจากนี้ ย่อหน้าบางส่วนของ SciQ มาจากหนังสือของ OpenStax ซึ่งไม่อนุญาตให้นำไปใช้ฝึก LLM (large language model) สคริปต์สร้างข้อมูลจึงตัดย่อหน้าที่มีลักษณะของหน้าหนังสือ OpenStax ออก อย่างไรก็ตาม วิธีนี้ตัดได้ไม่ครบทุกย่อหน้า การตัด SciQ ออกทั้งชุดจึงเป็นทางเลือกที่เข้มงวดกว่า

ตารางที่ จ.2 แสดง model ทุก model ที่ระบบเรียกใช้หรือที่ใช้ในการประเมินผล

*ตารางที่ จ.2 สัญญาอนุญาตของ model*

| model | หน้าที่ในระบบ | สัญญาอนุญาต |
|---|---|---|
| Typhoon 2.5 Qwen3 4B (`typhoon-ai/typhoon2.5-qwen3-4b`) | generator และ checker ค่าเริ่มต้น และ model ฐานของการ fine-tune | Apache-2.0 ร่วมกับเงื่อนไขการใช้งานของ OpenTyphoon |
| Qwen3 4B Instruct 2507 (`Qwen/Qwen3-4B-Instruct-2507`) | baseline สำหรับเปรียบเทียบผลในบทที่ 9 | Apache-2.0 |
| Gemma 3 4B (`google/gemma-3-4b-it`) | checker ของข้อมูลฝึก checker ที่ใช้ใน scorecard ของบทที่ 9 (รายงานอัตราการผ่านจากการรันระบบกับบทเรียนทดสอบ) และ model OCR ที่ใช้เปรียบเทียบในตารางที่ 9.8 | Gemma Terms of Use |
| BGE-M3 (`BAAI/bge-m3`) | model embedding สำหรับการค้นคืนและการตรวจคำถามซ้ำ | MIT |
| Qwen3-Embedding 0.6B (`Qwen/Qwen3-Embedding-0.6B`) | model embedding ที่ใช้เปรียบเทียบในการวัด retrieval | Apache-2.0 |
| Typhoon OCR 1.5 3B | OCR ค่าเริ่มต้น | Apache-2.0 ตาม model card ของ Typhoon OCR 1.5 |
| GLM-OCR (`zai-org/GLM-OCR`) | model OCR ที่ใช้เปรียบเทียบในตารางที่ 9.8 | MIT |
| RoBERTa large (`FacebookAI/roberta-large`) | คำนวณ BERTScore ในการประเมินผลเท่านั้น | MIT |
| DeepSeek V4 Pro (ผ่าน API) | teacher model ที่เขียนข้อมูล fine-tune และให้คำตัดสินอ้างอิงในการวัด checker | ไม่มีน้ำหนักของ model ในระบบ ใช้ผ่าน API ตามเงื่อนไขการใช้บริการ DeepSeek Open Platform ในตารางที่ จ.1 |
| model ที่ fine-tune แล้ว รุ่นที่ 1 และรุ่นที่ 2 ของบทที่ 8 | generator ทางเลือก | ไม่เผยแพร่ ใช้ได้เฉพาะงานที่ไม่ใช่เชิงพาณิชย์ตามเงื่อนไขของ SciQ |

ระบบไม่ได้แจกจ่ายน้ำหนักของ model ใดไว้ใน repository ผู้ติดตั้งต้องดาวน์โหลด model ผ่าน Ollama ตามบทที่ 10 และต้องยอมรับเงื่อนไขการใช้งานของแต่ละ model ด้วยตนเอง

ฟอนต์ 4 ตระกูลแรกในตารางที่ จ.3 ใช้สัญญาอนุญาต SIL Open Font License 1.1 ส่วน 2 ตระกูลสุดท้ายเป็นฟอนต์ของ Microsoft ที่ติดตั้งมาพร้อมกับ Windows ทั้งนี้ เนื้อความและรูปของเอกสารฉบับนี้ใช้ฟอนต์ TH Sarabun PSK ซึ่งสคริปต์สร้างเอกสารอ่านจากฟอนต์ที่ติดตั้งไว้บนเครื่องที่สร้างเอกสาร repository จึงไม่ได้แจกจ่ายไฟล์ฟอนต์ดังกล่าว

*ตารางที่ จ.3 สัญญาอนุญาตของฟอนต์*

| ฟอนต์ | ใช้ที่ | สัญญาอนุญาต |
|---|---|---|
| IBM Plex Sans Thai | ข้อความทั่วไปของ web app และฟอนต์เริ่มต้นของสคริปต์สร้างเอกสาร ซึ่งเอกสารฉบับนี้แทนด้วย TH Sarabun PSK | SIL Open Font License 1.1 |
| IBM Plex Mono | ข้อความแบบความกว้างคงที่ เช่น โค้ดและรหัส ใน web app และเอกสารนี้ | SIL Open Font License 1.1 |
| Source Serif 4 | หัวเรื่องของ web app | SIL Open Font License 1.1 |
| Noto Serif Thai | ตัวอักษรไทยในหัวเรื่องของ web app | SIL Open Font License 1.1 |
| Leelawadee UI | ฟอนต์ที่ระบุไว้ในไฟล์ DOCX ที่ระบบส่งออก โดยไฟล์ระบุเพียงชื่อฟอนต์และไม่ได้ฝังไฟล์ฟอนต์ | สัญญาอนุญาตของ Windows ระบบไม่แจกจ่ายไฟล์ฟอนต์ เครื่องที่ไม่มีฟอนต์นี้จะแสดงด้วยฟอนต์อื่น |
| Segoe UI Symbol | อักษรกรีก เครื่องหมายทางคณิตศาสตร์ ตัวห้อย และช่องทำเครื่องหมายใน prompt ของ OCR ในเอกสารนี้ ซึ่งฟอนต์ของเนื้อความไม่มี | สัญญาอนุญาตของ Windows ไฟล์ฟอนต์กำหนดสิทธิ์การฝัง (fsType) เป็น editable embedding PDF จึงฝังเฉพาะอักขระที่ใช้ได้ และระบบไม่แจกจ่ายไฟล์ฟอนต์ |

ไฟล์ฟอนต์ 4 ตระกูลแรกอยู่ในโฟลเดอร์ `frontend/public/fonts/` ซึ่งเก็บไฟล์ฟอนต์ที่ web app ใช้ พร้อมไฟล์สัญญาอนุญาตของแต่ละตระกูลฟอนต์

ตารางที่ จ.4 แสดงไลบรารี Python ที่ระบบใช้ขณะทำงาน ตามด้วยไลบรารีที่ใช้เฉพาะในการประเมินผล การสร้างเอกสาร และการทดสอบ

*ตารางที่ จ.4 สัญญาอนุญาตของไลบรารี Python*

| ไลบรารี | หน้าที่ | สัญญาอนุญาต |
|---|---|---|
| FastAPI | web framework ของ API server | MIT |
| Uvicorn | ASGI server | BSD-3-Clause |
| Pydantic | ตรวจรูปแบบข้อมูลและสร้าง JSON schema | MIT |
| python-multipart | อ่านไฟล์ที่อัปโหลด | Apache-2.0 |
| argon2-cffi | hash รหัสผ่านด้วย argon2id | MIT |
| HTTPX | เรียก HTTP API ของ Ollama | BSD-3-Clause |
| qdrant-client | จัดการ vector index ที่เก็บเป็นไฟล์บนเครื่องของผู้ใช้ (Qdrant local mode) | Apache-2.0 |
| NumPy | คำนวณเวกเตอร์และ cosine similarity | BSD-3-Clause และสัญญาอนุญาตของส่วนประกอบย่อย |
| RapidFuzz | เทียบข้อความแบบประมาณในการหาประโยคอ้างอิง | MIT |
| PyThaiNLP | ตัดคำและตัดประโยคภาษาไทย | Apache-2.0 โดยรายการคำ `words_th.txt` และความถี่คำ `tnc_freq.txt` ใช้ CC0-1.0 และ model ตัดประโยค `crfcut` ใช้ CC BY 4.0 |
| python-crfsuite | รัน model ตัดประโยคของ PyThaiNLP | MIT |
| pypdf | อ่านชั้นข้อความของ PDF | BSD-3-Clause |
| pypdfium2 | แปลงหน้า PDF เป็นภาพสำหรับ OCR | BSD-3-Clause และ Apache-2.0 |
| Pillow | จัดการภาพของหน้า PDF | MIT-CMU |
| python-docx | อ่านและเขียนไฟล์ DOCX | MIT |
| Beautiful Soup | อ่านไฟล์ HTML | MIT |
| Transformers | tokenizer สำหรับนับ token ในการประเมินผลและการเตรียมข้อมูลฝึก | Apache-2.0 |
| sacreBLEU | คำนวณ BLEU | Apache-2.0 |
| rouge-score | คำนวณ ROUGE | Apache-2.0 |
| bert-score และ PyTorch | คำนวณ BERTScore ในการประเมินผลเท่านั้น | MIT (bert-score) และ BSD-3-Clause พร้อมสัญญาอนุญาตของส่วนประกอบย่อย (PyTorch) |
| Python-Markdown | แปลงเอกสารนี้จาก Markdown เป็น HTML | BSD-3-Clause |
| pytest | รันชุดทดสอบ | MIT |

ตารางที่ จ.5 แสดงไลบรารีของ web app เครื่องมือสำหรับ build และทดสอบ และ Ollama ซึ่งติดตั้งแยกจากระบบ

*ตารางที่ จ.5 สัญญาอนุญาตของไลบรารี frontend และซอฟต์แวร์ภายนอก*

| ซอฟต์แวร์ | หน้าที่ | สัญญาอนุญาต |
|---|---|---|
| React และ React DOM | สร้างหน้าจอของ web app | MIT |
| React Router | จัดการเส้นทางของหน้าจอ | MIT |
| MUI และ Emotion | component พื้นฐานและการจัดรูปแบบ | MIT |
| TanStack Query | เก็บและโหลดข้อมูลจาก API | MIT |
| openapi-fetch และ openapi-typescript | client และชนิดข้อมูลที่สร้างจากข้อกำหนด OpenAPI | MIT |
| Vite และ Tailwind CSS | build web app และสร้าง CSS | MIT |
| TypeScript | ตรวจชนิดข้อมูล | Apache-2.0 |
| Vitest, Testing Library, jsdom และ MSW | ชุดทดสอบของ frontend | MIT |
| Playwright | ทดสอบแบบ end-to-end บน browser | Apache-2.0 |
| ESLint | ตรวจรูปแบบโค้ด | MIT |
| Ollama | รัน model บนเครื่องและให้บริการผ่าน HTTP API | MIT |
