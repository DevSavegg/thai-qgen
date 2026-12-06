# บทที่ 8 ข้อจำกัดของผลการวัด

บทนี้สรุปว่าผลการวัดในบทที่ 2 ถึงบทที่ 7 ยืนยันอะไรได้ ข้อจำกัดที่ต้องคำนึงเมื่ออ่านตัวเลข และสิ่งที่คณะผู้จัดทำยังไม่ได้วัด

## 8.1 สิ่งที่ตัวเลขยืนยันได้

ตารางที่ 2.2 แสดงว่า Typhoon OCR 1.5 3B อ่านหน้าภาษาไทยได้ใกล้กับชั้นข้อความของ PDF มากที่สุด การซ่อมตัวอักษรไทย 3 แบบทำงานกับไฟล์สไลด์ส่วนตัวรวม 560 ครั้ง (394 + 82 + 84 ตามตารางที่ 2.1) แต่ยังไม่ได้วัดว่าการซ่อมแต่ละครั้งถูกต้องหรือไม่ ตารางที่ 3.3 แสดงว่าไม่มี chunk ใดของบทเรียนทดสอบเกินขีดจำกัด 1,200 token และตารางที่ 4.2 แสดงว่าการค้นคืนแบบ hybrid ได้ MRR@10 สูงสุดในทั้ง 3 ชุดข้อมูล แม้ในภาษาไทย hybrid จะนำ BM25 เพียง 0.004 และ 0.006

ในขั้นสร้างคำถาม ตารางที่ 7.1 ยืนยันว่า model ที่ fine-tune แล้ว รุ่นที่ 1 ผ่านการตรวจมากกว่า model ฐานที่ใช้ prompt สั้นแบบเดียวกันเกินช่วงความคลาดเคลื่อนโดยประมาณ เมื่อวัดด้วย checker Gemma 3 4B ส่วนผลต่างระหว่างรุ่นที่ 1 รุ่นที่ 2 และ Qwen3 4B ยังแยกจากความคลาดเคลื่อนไม่ได้ ตารางที่ 7.2 และ 7.3 แสดงว่า เมื่อเทียบกับคำตัดสินอ้างอิง Typhoon 2.5 Qwen3 4B ปฏิเสธผิดน้อยกว่า Gemma 3 4B มากในทั้ง 2 ภาษา และอัตราการยอมรับผิดใกล้เคียงเดิม FR ภาษาอังกฤษของ Typhoon 2.5 Qwen3 4B มาจากคำถามที่ถูกปฏิเสธเพียง 23 ข้อ จึงคลาดเคลื่อนได้มากกว่าภาษาไทย ส่วนตารางที่ 6.2 และหัวข้อ 7.4 ยืนยันว่ารุ่นที่ 1 เรียนรูปแบบของคำตอบได้และใช้คำซ้ำกับคำถามอ้างอิงของ SciQ มากขึ้น แต่ไม่ได้ยืนยันว่าความหมายของคำถามใกล้คำถามอ้างอิงมากขึ้น

## 8.2 ข้อจำกัดของการวัด

ตารางที่ 8.1 รวบรวมข้อจำกัดที่มีผลต่อการอ่านตัวเลขในรายงานนี้ พร้อมหัวข้อที่ได้รับผลกระทบ

*ตารางที่ 8.1 ข้อจำกัดของการวัด*

| ข้อจำกัด | ผลต่อการอ่านตัวเลข | หัวข้อ |
|---|---|---|
| scorecard ทุกฉบับและตารางความเร็ววัดด้วย checker Gemma 3 4B และยังไม่ได้วัดซ้ำด้วย checker ปัจจุบัน | อัตราการผ่านภาษาไทยน่าจะต่ำกว่าคุณภาพจริง และยังไม่สะท้อนระบบที่ใช้ checker Typhoon 2.5 Qwen3 4B | 7.2, 7.5 |
| แต่ละการตั้งค่าวัดด้วย seed เดียว และรายงาน scorecard ไม่มีช่วงความเชื่อมั่นของอัตราการผ่าน มีเพียงค่าประมาณในหัวข้อ 7.1 | ผลต่างระหว่าง 2 การตั้งค่าที่น้อยกว่าประมาณ 12 จุดอาจเกิดจากความแปรปรวนของการสุ่ม | 7.1, 7.2 |
| คำตัดสินอ้างอิงมาจาก model ที่อ่าน prompt เดียวกับ checker และยังไม่มีคนตัดสินคำถามตามเกณฑ์ให้คะแนนเพื่อเทียบ | FR และ FA บอกความสอดคล้องกับ model ที่ใหญ่กว่า ยังไม่ได้เทียบกับการตัดสินของคน | 7.3 |
| checker ปัจจุบันเป็น model ฐานตัวเดียวกับ generator | checker อาจยอมรับข้อผิดพลาดแบบเดียวกับที่ generator เขียน จึงควรวัดซ้ำเมื่อเปลี่ยน prompt หรือ model | 7.3 |
| การวัดการค้นคืนใช้คู่คำถามกับย่อหน้าของ Wikipedia ขณะที่ระบบค้น chunk ของบทเรียนด้วยวลีหัวข้อสั้น ๆ และไม่มีการวัดคำค้นกับเอกสารต่างภาษา | MRR@10 บอกแนวโน้มของวิธีค้น แต่ยังไม่มีผลที่วัดกับ chunk ของบทเรียนจริง | 4.4, 4.5 |
| ตัวอย่างหน้าของการวัด OCR มีจำนวนน้อย ข้อความอ้างอิงคือชั้นข้อความของ PDF และ GPU ใช้ร่วมกับงานอื่น | CER ของแต่ละ model คลาดเคลื่อนได้มาก และเวลาต่อหน้าเทียบกันได้เฉพาะค่ามัธยฐาน | 2.4 |
| อัตราส่วนตัวอักษรต่อ token กำหนดจากบทเรียนทดสอบ 40 บทเรียนและตรวจกับบทเรียนชุดเดียวกัน | ผลที่ไม่มี chunk ใดเกินขีดจำกัดเป็นผลภายในตัวอย่าง บทเรียนใหม่อาจต่างออกไป | 3.3 |
| ความทับซ้อนกับคำถามอ้างอิงวัดเฉพาะภาษาอังกฤษ SciQ เอื้อต่อ model ที่ฝึกด้วย SciQ และวัดเฉพาะรุ่นที่ 1 | ผลไม่บอกคุณภาพของคำถามภาษาไทยและของรุ่นที่ 2 | 7.4 |
| ไม่มีบันทึก loss ระหว่างการฝึกรุ่นที่ 2 | ตรวจไม่ได้ว่ารุ่นที่ 2 มีสัญญาณของ overfitting หรือไม่ | 6.5 |
| รายงาน scorecard ไม่ได้บันทึกรุ่นของ GPU | เวลาในรายงาน scorecard เทียบกับตารางที่ 7.4 โดยตรงไม่ได้ | 7.5 |

ที่มา: หัวข้อ 11.2 ของ `docs/spec/11-limitations.md` และบรรทัดที่มาในหัวข้อตามคอลัมน์สุดท้าย

## 8.3 สิ่งที่ยังไม่ได้วัด

ค่าบางค่าในรายงานนี้เลือกจากเหตุผลด้านการออกแบบโดยยังไม่มีการทดลองรองรับ และบางขั้นยังไม่มีการวัดความถูกต้องของตัวเอง รายการต่อไปนี้ยังไม่มีผลการวัดใน repository

- ขนาดของ chunk ที่ต่างจาก 1,200 token และการให้ chunk ทับซ้อนกัน ซึ่งปัจจุบันเลือกจากขนาด context ของ generator และ checker เท่านั้น
- ความถูกต้องของการตัดคำด้วย newmm และการตัดประโยคด้วย crfcut บนบทเรียนจริง
- จำนวน token ของ tokenizer ใน BGE-M3 ต่อข้อความภาษาไทยและภาษาอังกฤษ
- ความถูกต้องของการซ่อมตัวอักษรไทยทุกแบบ โดยเฉพาะการซ่อมด้วย unigram language model ซึ่งไม่ทำงานเลยกับไฟล์สไลด์ส่วนตัวที่ใช้วัด
- BM25 ที่ใช้ token แบบ BPE หรือการแบ่งตามช่องว่างแทนคำจาก newmm
- การเรียงอันดับซ้ำด้วย reranker หลังการค้นคืนแบบ hybrid
- ชุดคำถามอ้างอิงภาษาไทยสำหรับวัดความทับซ้อนในภาษาหลักของระบบ

# เอกสารอ้างอิง

1. P. Lewis และคณะ, "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS, 2020
2. W. Phatthiyaphaibun และคณะ, "PyThaiNLP: Thai Natural Language Processing in Python," NLP-OSS Workshop, 2023
3. SCB 10X, model card ของ Typhoon 2.5 Qwen3 4B และ Typhoon OCR 1.5 3B บน Hugging Face
4. Qwen Team, "Qwen3 Technical Report," arXiv:2505.09388, 2025
5. J. Chen และคณะ, "BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation," arXiv:2402.03216, 2024
6. S. Robertson และ H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond," Foundations and Trends in Information Retrieval, 2009
7. G. V. Cormack, C. L. A. Clarke และ S. Büttcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods," SIGIR, 2009
8. K. Järvelin และ J. Kekäläinen, "Cumulated Gain-Based Evaluation of IR Techniques," ACM Transactions on Information Systems, 2002
9. iApp Technology, ชุดข้อมูล iapp_wiki_qa_squad บน Hugging Face
10. P. Rajpurkar และคณะ, "SQuAD: 100,000+ Questions for Machine Comprehension of Text," EMNLP, 2016
11. J. Welbl, N. F. Liu และ M. Gardner, "Crowdsourcing Multiple Choice Science Questions," W-NUT Workshop, 2017 (ชุดข้อมูล SciQ)
12. E. J. Hu และคณะ, "LoRA: Low-Rank Adaptation of Large Language Models," ICLR, 2022
13. K. Papineni และคณะ, "BLEU: a Method for Automatic Evaluation of Machine Translation," ACL, 2002
14. M. Post, "A Call for Clarity in Reporting BLEU Scores," WMT, 2018
15. C.-Y. Lin, "ROUGE: A Package for Automatic Evaluation of Summaries," Text Summarization Branches Out Workshop, ACL, 2004
16. T. Zhang และคณะ, "BERTScore: Evaluating Text Generation with BERT," ICLR, 2020
17. J. Cohen, "A Coefficient of Agreement for Nominal Scales," Educational and Psychological Measurement, 1960
18. L. W. Anderson และ D. R. Krathwohl (บรรณาธิการ), A Taxonomy for Learning, Teaching, and Assessing, 2001
19. T. M. Haladyna, S. M. Downing และ M. C. Rodriguez, "A Review of Multiple-Choice Item-Writing Guidelines for Classroom Assessment," Applied Measurement in Education, 2002
