# إعداد n8n (RAG + وكيل توليد الصور)

## شكل الطلب اللي ترسله الواجهة (الموقع والتطبيق)

```json
{
  "mode": "rag | image | ping",
  "question": "...",
  "sessionId": "...",
  "aspectRatio": "1:1",
  "image": { "mime": "image/jpeg", "base64": "..." }
}
```

- `aspectRatio` يوصل بس بوضع الصور.
- `image` يوصل بس إذا المستخدم أرفق صورة حتى يعدّل عليها.
- `ping` يرسله زر «اختبار الاتصال» بإعدادات التطبيق.
- داخل الـ workflow: `{{ $json.body.mode }}` و `{{ $json.body.question }}` و `{{ $json.body.sessionId }}`.

## الهيكل

```
Webhook ─► توجيه حسب الوضع (Switch)
              ├─ 0 image ─► تجهيز الطلب ─► وكيل تحسين الوصف ─► بناء طلب نانو بنانا ─► Nano Banana ─► استخراج الصورة ─► Respond
              ├─ 1 ping  ─► Respond {"answer":"pong"}
              └─ 2 rag   ─► سلسلة الـ RAG القديمة ─► Respond
```

## الرد

وضع RAG (نفس السابق):

```json
{ "answer": "نص الجواب", "sources": ["contract.pdf - ص3"],
  "files": [{ "name": "contract.pdf", "url": "https://.../contract.pdf" }] }
```

وضع الصور:

```json
{ "answer": "تفضل، هذه الصورة حسب وصفك ✨",
  "images": [{ "mime": "image/png", "base64": "iVBORw0..." }] }
```

`images` يقبل كذلك `{ "url": "https://..." }`. وإذا رجّعت الصورة مباشرة (Respond With = Binary File) الواجهة تعرضها تلقائياً.

## ملاحظات

1. استعمل Production URL (مو Test URL) وفعّل الـ workflow (Active).
2. مفتاح Gemini يبقى داخل n8n فقط (Credential من نوع Header Auth، الاسم `x-goog-api-key`). لا تحطه بالتطبيق.
3. تغيير النموذج يصير من أول عقدة Code (`تجهيز الطلب`):
   - `gemini-3.1-flash-image` (Nano Banana 2): سريع ورخيص، وهو الافتراضي.
   - `gemini-nano-banana-2.1`: الأحدث، وجودته وكتابته للنصوص أحسن.
   - `gemini-3-pro-image` (Nano Banana Pro): أعلى جودة، أبطأ وأغلى.
